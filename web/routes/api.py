"""Worker API routes."""

import json
import math
import logging
import os
from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..app import get_db
from ..auth import verify_worker_api_key
from ..models import Episode, EpisodeStatus, EpisodeTranscript
from ..transcript_migration import ready as transcripts_ready

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["worker"])

MAX_RETRIES = 2

# Episodes stuck in 'processing' longer than this are assumed to be from a
# worker that died mid-job (e.g. watchdog restart) and are recovered on claim.
DEFAULT_STUCK_TIMEOUT_SECONDS = 7200  # 2 hours
# Upper bound so a misconfigured env value cannot overflow timedelta or
# effectively disable recovery (30 days).
MAX_STUCK_TIMEOUT_SECONDS = 30 * 24 * 3600


def _stuck_timeout_seconds() -> int:
    """Read the stuck-job timeout from the environment, falling back to default.

    Invalid, non-positive, or out-of-range values are rejected (with a warning)
    in favour of the default so a misconfiguration cannot break claim handling.
    """
    raw = os.getenv("WORKER_STUCK_TIMEOUT_SECONDS")
    if not raw:
        return DEFAULT_STUCK_TIMEOUT_SECONDS
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "Invalid WORKER_STUCK_TIMEOUT_SECONDS=%r, using default %ds",
            raw,
            DEFAULT_STUCK_TIMEOUT_SECONDS,
        )
        return DEFAULT_STUCK_TIMEOUT_SECONDS
    if value <= 0 or value > MAX_STUCK_TIMEOUT_SECONDS:
        logger.warning(
            "WORKER_STUCK_TIMEOUT_SECONDS=%d out of range (1..%d), using default %ds",
            value,
            MAX_STUCK_TIMEOUT_SECONDS,
            DEFAULT_STUCK_TIMEOUT_SECONDS,
        )
        return DEFAULT_STUCK_TIMEOUT_SECONDS
    return value


def requeue_stuck_episodes(db: Session) -> int:
    """Recover episodes stuck in 'processing' so the queue is not blocked.

    An episode is considered stuck when it has been in 'processing' with a
    ``claimed_at`` older than the configured timeout. ``claimed_at`` is renewed
    on every progress update, so a stale value means the worker that claimed it
    died before completing or failing the job.

    Recovery consumes the retry budget like an explicit failure: each stuck
    episode has its ``retry_count`` incremented and is returned to 'pending'
    while under ``MAX_RETRIES``, or marked permanently 'failed' once exhausted.
    This prevents a poison episode that repeatedly crashes the worker from
    being requeued forever.

    Returns the number of episodes that were recovered.
    """
    cutoff = datetime.utcnow() - timedelta(seconds=_stuck_timeout_seconds())
    stuck = (
        db.query(Episode)
        .filter(
            Episode.status == EpisodeStatus.PROCESSING.value,
            Episode.claimed_at.isnot(None),
            Episode.claimed_at < cutoff,
        )
        .all()
    )

    for episode in stuck:
        episode.claimed_at = None
        episode.progress_step = None
        episode.progress_percent = None
        episode.error_message = "Reclaimed: worker stopped responding while processing"
        if episode.retry_count < MAX_RETRIES:
            episode.retry_count += 1
            episode.status = EpisodeStatus.PENDING.value
        else:
            episode.status = EpisodeStatus.FAILED.value

    if stuck:
        db.commit()

    return len(stuck)


def get_worker_auth(x_worker_api_key: str = Header(...)):
    """Dependency to verify worker API key."""
    verify_worker_api_key(x_worker_api_key)


class CompleteRequest(BaseModel):
    """Request body for completing an episode."""

    processed_audio_key: str
    processed_duration: float
    ads_removed_seconds: float
    detection_result_path: Optional[str] = None

    # LLM tracking fields
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    llm_input_tokens: Optional[int] = None
    llm_output_tokens: Optional[int] = None
    llm_total_tokens: Optional[int] = None
    llm_cost_usd: Optional[float] = None
    detection_source: Optional[str] = None
    processed_description: Optional[str] = Field(default=None, max_length=200_000)
    # Spans of the original audio kept by splicing, as [[start, end], ...] seconds.
    keep_segments: Optional[list[tuple[float, float]]] = Field(default=None, max_length=10_000)
    processed_audio_size: Optional[int] = Field(default=None, ge=0)


class FailRequest(BaseModel):
    """Request body for failing an episode."""

    error: str


class ProgressRequest(BaseModel):
    """Request body for updating progress."""

    step: str
    percent: Optional[int] = None


@router.post("/queue/claim")
async def claim_episode(
    db: Session = Depends(get_db),
    _: None = Depends(get_worker_auth),
) -> Optional[dict]:
    """Atomically claim the next pending episode.

    Returns the episode data if one was claimed, or None if queue is empty.
    """
    # Recover jobs orphaned by a worker that died mid-processing so they
    # become claimable again instead of blocking the queue indefinitely.
    requeue_stuck_episodes(db)

    # Atomic update: find and claim in one query
    episode = (
        db.query(Episode)
        .filter(Episode.status == EpisodeStatus.PENDING.value)
        .order_by(Episode.created_at.asc())
        .with_for_update(skip_locked=True)
        .first()
    )

    if not episode:
        return None

    episode.status = EpisodeStatus.PROCESSING.value
    episode.claimed_at = datetime.utcnow()
    db.commit()

    return {
        "id": episode.id,
        "podcast_id": episode.podcast_id,
        "podcast_title": episode.podcast.title if episode.podcast else None,
        "guid": episode.guid,
        "title": episode.title,
        "original_audio_url": episode.original_audio_url,
        "description": episode.description,
        "source_url": episode.source_url,
        "status": episode.status,
    }


@router.post("/queue/{episode_id}/complete")
async def complete_episode(
    episode_id: str,
    request: CompleteRequest,
    db: Session = Depends(get_db),
    _: None = Depends(get_worker_auth),
):
    """Mark an episode as successfully processed."""
    episode = db.query(Episode).filter_by(id=episode_id).first()
    if not episode:
        raise HTTPException(status_code=404, detail="Episode not found")

    # Idempotent: ignore if already complete
    if episode.status == EpisodeStatus.COMPLETE.value:
        return {"status": "already_complete"}

    episode.status = EpisodeStatus.COMPLETE.value
    episode.processed_audio_key = request.processed_audio_key
    episode.processed_duration = request.processed_duration
    episode.ads_removed_seconds = request.ads_removed_seconds
    episode.detection_result_path = request.detection_result_path
    episode.claimed_at = None
    episode.progress_step = None
    episode.progress_percent = None
    episode.error_message = None  # Clear any previous error on success

    # LLM tracking fields
    episode.llm_provider = request.llm_provider
    episode.llm_model = request.llm_model
    episode.llm_input_tokens = request.llm_input_tokens
    episode.llm_output_tokens = request.llm_output_tokens
    episode.llm_total_tokens = request.llm_total_tokens
    episode.llm_cost_usd = request.llm_cost_usd
    episode.detection_source = request.detection_source
    episode.processed_description = request.processed_description
    if request.keep_segments is not None:
        segments = [
            [float(start), float(end)]
            for start, end in request.keep_segments
            if math.isfinite(start) and math.isfinite(end) and 0 <= start <= end
        ]
        episode.keep_segments_json = json.dumps(segments)
    if request.processed_audio_size is not None:
        episode.processed_audio_size = request.processed_audio_size
    transcript = db.get(EpisodeTranscript, episode_id) if transcripts_ready(db.get_bind()) else None
    if transcript and transcript.state == "processing" and not transcript.active_checksum:
        transcript.state, transcript.last_error = "failed", "persistence_pending"

    db.commit()

    return {"status": "complete"}


@router.post("/queue/{episode_id}/fail")
async def fail_episode(
    episode_id: str,
    request: FailRequest,
    db: Session = Depends(get_db),
    _: None = Depends(get_worker_auth),
):
    """Mark an episode as failed. Will retry if under max retries."""
    episode = db.query(Episode).filter_by(id=episode_id).first()
    if not episode:
        raise HTTPException(status_code=404, detail="Episode not found")

    # Idempotent: ignore if already failed
    if episode.status == EpisodeStatus.FAILED.value:
        return {"status": "already_failed"}

    transcript = db.get(EpisodeTranscript, episode_id) if transcripts_ready(db.get_bind()) else None
    if transcript and transcript.state == "processing" and not transcript.active_checksum:
        transcript.state, transcript.last_error = "failed", "audio_job_failed"
    episode.error_message = request.error
    episode.claimed_at = None
    episode.progress_step = None
    episode.progress_percent = None

    if episode.retry_count < MAX_RETRIES:
        # Retry: back to pending
        episode.retry_count += 1
        episode.status = EpisodeStatus.PENDING.value
        db.commit()
        return {"status": "retrying", "retry_count": episode.retry_count}
    else:
        # Max retries reached: permanent failure
        episode.status = EpisodeStatus.FAILED.value
        db.commit()
        return {"status": "failed"}


@router.post("/queue/{episode_id}/progress")
async def update_progress(
    episode_id: str,
    request: ProgressRequest,
    db: Session = Depends(get_db),
    _: None = Depends(get_worker_auth),
):
    """Update the progress of a processing episode."""
    episode = db.query(Episode).filter_by(id=episode_id).first()
    if not episode:
        raise HTTPException(status_code=404, detail="Episode not found")

    # Only update progress for processing episodes
    if episode.status != EpisodeStatus.PROCESSING.value:
        return {"status": "ignored", "reason": "not_processing"}

    episode.progress_step = request.step
    episode.progress_percent = request.percent
    # Renew the claim lease: a job that is still reporting progress is alive,
    # so refresh claimed_at to keep stuck-job recovery from requeueing it.
    episode.claimed_at = datetime.utcnow()
    if transcripts_ready(db.get_bind()) and request.step in ("transcribing", "detecting", "splicing"):
        coverage = db.get(EpisodeTranscript, episode_id) if transcripts_ready(db.get_bind()) else None
        if coverage is None:
            coverage = EpisodeTranscript(episode_id=episode_id, state="missing")
            db.add(coverage)
        coverage.downloaded_at = coverage.downloaded_at or datetime.utcnow()
        if request.step == "transcribing" and not coverage.active_checksum:
            coverage.state = "processing"
    db.commit()

    return {"status": "updated"}
