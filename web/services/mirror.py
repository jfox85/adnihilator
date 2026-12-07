"""Mirror: copy episodes' original audio to R2 untouched.

The web service runs this itself (not the Mac worker), so mirrored feeds keep
filling while the laptop sleeps. Each copy is a bounded, destination-pinned
download (see ``worker.recovery.fetch``) followed by an R2 upload whose size
is checked before the episode is marked complete.
"""

import logging
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Protocol

from sqlalchemy import func
from sqlalchemy.orm import Session

from adnihilator.redaction import redact_secrets

from ..models import (
    Episode,
    EpisodeStatus,
    FeedMode,
    MirrorBackfill,
    MirrorStatus,
    Podcast,
)

logger = logging.getLogger(__name__)

MIRROR_MAX_BYTES = int(os.getenv("MIRROR_MAX_BYTES", str(1024 * 1024 * 1024)))  # 1 GiB
MIRROR_MAX_SECONDS = float(os.getenv("MIRROR_MAX_SECONDS", "1800"))
MIRROR_MAX_ATTEMPTS = 3

# Audio types worth keeping from the source. Anything else is served as MP3.
_EXTENSIONS = {
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/m4a": "m4a",
    "audio/aac": "aac",
    "audio/ogg": "ogg",
    "audio/opus": "opus",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/flac": "flac",
    "video/mp4": "mp4",
}


class AudioStore(Protocol):
    """The parts of ``worker.r2.R2Client`` the mirror needs."""

    def upload_file(self, local_path: str, key: str, content_type: str = "audio/mpeg") -> None: ...

    def get_file_size(self, key: str) -> int: ...


def mirror_audio_type(episode: Episode) -> str:
    """Content type for an episode's mirrored copy."""
    source_type = (episode.original_audio_type or "").lower()
    return source_type if source_type in _EXTENSIONS else "audio/mpeg"


def mirror_audio_key(episode: Episode) -> str:
    """R2 key for an episode's mirrored copy, beside its processed audio."""
    extension = _EXTENSIONS.get(mirror_audio_type(episode), "mp3")
    return f"{episode.podcast_id}/mirror/{episode.id}.{extension}"


def _eligible_backfill(db: Session, podcast: Podcast):
    """Query for episodes a podcast's backfill policy says to mirror."""
    query = db.query(Episode).filter(
        Episode.podcast_id == podcast.id,
        Episode.original_audio_url.isnot(None),
    )
    policy = podcast.effective_backfill
    if policy == MirrorBackfill.NEW:
        since = podcast.mirror_enabled_at or datetime.utcnow()
        return query.filter(Episode.created_at >= since)
    if policy == MirrorBackfill.RECENT:
        newest = (
            db.query(Episode.id)
            .filter(Episode.podcast_id == podcast.id, Episode.original_audio_url.isnot(None))
            .order_by(Episode.published_at.desc().nullslast(), Episode.created_at.desc())
            .limit(podcast.effective_backfill_count)
            .subquery()
        )
        return query.filter(Episode.id.in_(db.query(newest.c.id)))
    return query


def mark_mirror_candidates(db: Session, podcast: Podcast) -> int:
    """Queue the episodes this podcast's mode and backfill say to mirror.

    Mirror podcasts copy every eligible episode. Strip podcasts copy eligible
    episodes that aren't being (or haven't been) stripped, so played back
    catalog episodes appear in the feed. Episodes already mirrored, queued or
    failed are left alone. Does not commit.

    Returns:
        Number of episodes newly queued.
    """
    mode = podcast.effective_mode
    if mode == FeedMode.PASSTHROUGH:
        return 0
    query = _eligible_backfill(db, podcast).filter(Episode.mirror_status.is_(None))
    if mode == FeedMode.STRIP:
        query = query.filter(
            Episode.status.in_([EpisodeStatus.SKIPPED.value, EpisodeStatus.FAILED.value, EpisodeStatus.EXPIRED.value]),
            Episode.processed_audio_key.is_(None),
        )
    marked = 0
    for episode in query.all():
        episode.mirror_status = MirrorStatus.PENDING.value
        episode.mirror_error = None
        marked += 1
    return marked


def cancel_pending_mirrors(db: Session, podcast: Podcast) -> int:
    """Drop queued (not finished) mirror copies, e.g. after switching to passthrough.

    Finished copies stay in R2 and in the feed. Does not commit.
    """
    return (
        db.query(Episode)
        .filter(Episode.podcast_id == podcast.id, Episode.mirror_status == MirrorStatus.PENDING.value)
        .update({Episode.mirror_status: None}, synchronize_session=False)
    )


def set_feed_mode(
    db: Session,
    podcast: Podcast,
    mode: FeedMode,
    backfill: Optional[MirrorBackfill] = None,
    backfill_count: Optional[int] = None,
) -> int:
    """Change a podcast's mode and queue or cancel mirror copies. Commits.

    Strip keeps ``auto_process`` on so new episodes queue for ad removal, as
    before feed modes existed; the other modes turn it off.

    Returns:
        Number of episodes newly queued for mirroring.
    """
    podcast.feed_mode = mode.value
    podcast.auto_process = mode == FeedMode.STRIP
    if backfill is not None:
        podcast.mirror_backfill = backfill.value
    if backfill_count is not None:
        podcast.mirror_backfill_count = max(0, int(backfill_count))
    marked = 0
    if mode == FeedMode.PASSTHROUGH:
        cancel_pending_mirrors(db, podcast)
    else:
        if podcast.mirror_enabled_at is None:
            podcast.mirror_enabled_at = datetime.utcnow()
        marked = mark_mirror_candidates(db, podcast)
    db.commit()
    return marked


def mark_all_mirror_candidates(db: Session) -> int:
    """Queue backfill for every mirror or strip podcast. Commits."""
    total = 0
    for podcast in db.query(Podcast).all():
        if podcast.effective_mode != FeedMode.PASSTHROUGH:
            total += mark_mirror_candidates(db, podcast)
    db.commit()
    return total


def _default_fetch(url: str, path: Path) -> None:
    """Download with the pinned, bounded fetcher used for recovery."""
    from worker.recovery import fetch

    with path.open("wb") as output:
        fetch(url, output.write, MIRROR_MAX_BYTES, MIRROR_MAX_SECONDS)


def mirror_episode(
    db: Session,
    episode: Episode,
    store: AudioStore,
    fetch: Callable[[str, Path], None] = _default_fetch,
) -> bool:
    """Copy one episode's original audio to R2 and record the result. Commits.

    Returns:
        True when the copy finished and its size matched.
    """
    key = mirror_audio_key(episode)
    content_type = mirror_audio_type(episode)
    episode.mirror_attempts = (episode.mirror_attempts or 0) + 1
    try:
        with tempfile.TemporaryDirectory(prefix="adnihilator-mirror-") as tmpdir:
            path = Path(tmpdir) / "audio"
            fetch(episode.original_audio_url, path)
            local_size = path.stat().st_size
            if local_size == 0:
                raise RuntimeError("Downloaded audio was empty")
            store.upload_file(str(path), key, content_type=content_type)
            uploaded_size = store.get_file_size(key)
            if uploaded_size != local_size:
                raise RuntimeError(f"Upload verification failed: expected {local_size}, got {uploaded_size}")
    except Exception as error:
        message = redact_secrets(f"{type(error).__name__}: {error}")[:500]
        logger.warning("Mirror failed for episode %s: %s", episode.id, message)
        episode.mirror_error = message
        if episode.mirror_attempts >= MIRROR_MAX_ATTEMPTS:
            episode.mirror_status = MirrorStatus.FAILED.value
        db.commit()
        return False

    episode.mirror_status = MirrorStatus.COMPLETE.value
    episode.mirror_audio_key = key
    episode.mirror_audio_size = local_size
    episode.mirror_audio_type = content_type
    episode.mirror_error = None
    episode.mirrored_at = datetime.utcnow()
    db.commit()
    return True


def run_mirror_batch(
    db: Session,
    store: AudioStore,
    limit: int = 5,
    fetch: Callable[[str, Path], None] = _default_fetch,
) -> dict:
    """Mirror up to ``limit`` queued episodes, newest first.

    Newest first so a freshly switched feed shows its latest episodes soon,
    while the back catalog fills in behind them.
    """
    episodes = (
        db.query(Episode)
        .join(Podcast, Episode.podcast_id == Podcast.id)
        .filter(Episode.mirror_status == MirrorStatus.PENDING.value)
        .order_by(Episode.published_at.desc().nullslast(), Episode.created_at.desc())
        .limit(limit)
        .all()
    )
    done = failed = 0
    for episode in episodes:
        if mirror_episode(db, episode, store, fetch):
            done += 1
        else:
            failed += 1
    return {"mirrored": done, "failed": failed}


def mirror_counts(db: Session, podcast_id: str) -> dict:
    """Mirror status counts for one podcast, for the UI."""
    rows = (
        db.query(Episode.mirror_status, func.count(Episode.id))
        .filter(Episode.podcast_id == podcast_id, Episode.mirror_status.isnot(None))
        .group_by(Episode.mirror_status)
        .all()
    )
    return {status: count for status, count in rows}


def retry_failed_mirrors(db: Session, podcast_id: str) -> int:
    """Requeue a podcast's failed mirror copies. Commits."""
    count = (
        db.query(Episode)
        .filter(Episode.podcast_id == podcast_id, Episode.mirror_status == MirrorStatus.FAILED.value)
        .update(
            {Episode.mirror_status: MirrorStatus.PENDING.value, Episode.mirror_attempts: 0},
            synchronize_session=False,
        )
    )
    db.commit()
    return count


def store_from_env() -> Optional[AudioStore]:
    """An R2 client from the web service's environment, or None if unset.

    The web service needs its own write key for mirroring: R2_ACCESS_KEY,
    R2_SECRET_KEY, R2_BUCKET and R2_ENDPOINT, the same names the worker uses.
    """
    names = ("R2_ACCESS_KEY", "R2_SECRET_KEY", "R2_BUCKET", "R2_ENDPOINT")
    values = [os.getenv(name) for name in names]
    if not all(values):
        return None
    from worker.r2 import R2Client

    return R2Client(*values)
