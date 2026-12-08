"""Podcast management routes."""

import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..dependencies import get_db
from ..auth import verify_admin
from ..models import FeedMode, MirrorBackfill, Podcast
from ..services import mirror

router = APIRouter(prefix="/podcasts", tags=["podcasts"])

TEMPLATES_DIR = Path(__file__).parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def regex_replace(value: str, pattern: str, replacement: str) -> str:
    """Custom Jinja2 filter for regex replacement."""
    if value is None:
        return ""
    return re.sub(pattern, replacement, value)


def relative_time(dt: datetime | None) -> str:
    """Convert datetime to relative time string like '5m ago', '2h ago'."""
    if dt is None:
        return ""
    now = datetime.utcnow()
    diff = now - dt
    seconds = int(diff.total_seconds())

    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60}m ago"
    if seconds < 86400:
        return f"{seconds // 3600}h ago"
    if seconds < 604800:
        return f"{seconds // 86400}d ago"
    return dt.strftime("%b %d, %Y")


# Register custom filters
templates.env.filters["regex_replace"] = regex_replace
templates.env.filters["relative_time"] = relative_time


@router.get("")
async def list_podcasts(
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
) -> list[dict]:
    """List all podcasts."""
    podcasts = db.query(Podcast).order_by(Podcast.created_at.desc()).all()
    return [
        {
            "id": p.id,
            "title": p.title,
            "source_rss_url": p.source_rss_url,
            "feed_token": p.feed_token,
            "auto_process": p.auto_process,
            "feed_mode": p.effective_mode.value,
            "mirror_backfill": p.effective_backfill.value,
            "mirror_backfill_count": p.effective_backfill_count,
            "mirror": mirror.mirror_counts(db, p.id),
            "created_at": p.created_at.isoformat(),
        }
        for p in podcasts
    ]


class FeedModeRequest(BaseModel):
    """Body for changing a podcast's feed mode."""

    mode: FeedMode
    backfill: Optional[MirrorBackfill] = None
    backfill_count: Optional[int] = Field(default=None, ge=0, le=10_000)


def _mode_payload(db: Session, podcast: Podcast, queued: int = 0) -> dict:
    return {
        "feed_mode": podcast.effective_mode.value,
        "auto_process": podcast.auto_process,
        "mirror_backfill": podcast.effective_backfill.value,
        "mirror_backfill_count": podcast.effective_backfill_count,
        "mirror": mirror.mirror_counts(db, podcast.id),
        "queued": queued,
    }


@router.post("/{podcast_id}/mode")
def set_podcast_mode(
    podcast_id: str,
    body: FeedModeRequest,
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Set a podcast's feed mode: passthrough, mirror or strip.

    Mirror and strip queue back-catalog copies by the backfill policy; the
    mirror job on the server does the copying.
    """
    podcast = db.query(Podcast).filter_by(id=podcast_id).first()
    if not podcast:
        raise HTTPException(status_code=404, detail="Podcast not found")
    queued = mirror.set_feed_mode(
        db, podcast, body.mode, backfill=body.backfill, backfill_count=body.backfill_count
    )
    db.refresh(podcast)
    return _mode_payload(db, podcast, queued)


@router.post("/{podcast_id}/mirror/retry")
def retry_podcast_mirrors(
    podcast_id: str,
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Requeue a podcast's failed mirror copies."""
    podcast = db.query(Podcast).filter_by(id=podcast_id).first()
    if not podcast:
        raise HTTPException(status_code=404, detail="Podcast not found")
    count = mirror.retry_failed_mirrors(db, podcast_id)
    return {"requeued": count, "mirror": mirror.mirror_counts(db, podcast_id)}


# Feed-sync routes are plain `def` so FastAPI runs their blocking network and
# SQLite work in its thread pool instead of freezing the event loop.
@router.post("")
def add_podcast(
    source_rss_url: str = Form(...),
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Add a new podcast subscription and sync its feed."""
    from ..services.feed_sync import sync_podcast

    podcast = Podcast(source_rss_url=source_rss_url)
    db.add(podcast)
    db.commit()

    # Sync the feed to get title and episodes
    try:
        sync_podcast(db, podcast)
    except Exception:
        # If sync fails, the podcast is still added but without episodes
        pass

    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/{podcast_id}/sync")
def sync_podcast_feed(
    podcast_id: str,
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Sync a podcast's feed to get new episodes."""
    from ..services.feed_sync import sync_podcast

    podcast = db.query(Podcast).filter_by(id=podcast_id).first()
    if not podcast:
        raise HTTPException(status_code=404, detail="Podcast not found")

    episodes_added = sync_podcast(db, podcast)
    return {
        "status": "synced",
        "episodes_added": episodes_added,
        "title": podcast.title,
        "last_synced_at": podcast.last_synced_at.isoformat() if podcast.last_synced_at else None,
    }


@router.post("/sync-all")
def sync_all_podcasts(
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Sync all podcasts to get new episodes."""
    from ..services.feed_sync import sync_all_podcasts

    results = sync_all_podcasts(db)
    total_added = sum(r["added"] for r in results.values())
    return {"status": "synced", "total_episodes_added": total_added, "results": results}


@router.delete("/{podcast_id}")
async def delete_podcast(
    podcast_id: str,
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Delete a podcast subscription."""
    podcast = db.query(Podcast).filter_by(id=podcast_id).first()
    if not podcast:
        raise HTTPException(status_code=404, detail="Podcast not found")

    db.delete(podcast)
    db.commit()

    return {"status": "deleted"}


@router.get("/{podcast_id}/episodes", response_class=HTMLResponse)
async def list_episodes_html(
    podcast_id: str,
    request: Request,
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """List episodes for a podcast (HTML page)."""
    from ..models import Episode, EpisodeTranscript
    from ..transcript_migration import ready

    podcast = db.query(Podcast).filter_by(id=podcast_id).first()
    if not podcast:
        raise HTTPException(status_code=404, detail="Podcast not found")

    episodes = (
        db.query(Episode)
        .filter_by(podcast_id=podcast_id)
        .order_by(Episode.published_at.desc())
        .all()
    )

    return templates.TemplateResponse(
        request,
        "episodes.html",
        {
            "title": podcast.title or "Episodes",
            "podcast": podcast,
            "episodes": episodes,
            "transcript_states": {row.episode_id: row.state for row in db.query(EpisodeTranscript).join(Episode).filter(Episode.podcast_id == podcast_id)} if ready(db.get_bind()) else {},
        },
    )


@router.post("/{podcast_id}/episodes/{episode_id}/queue")
async def queue_episode(
    podcast_id: str,
    episode_id: str,
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Queue an episode for processing."""
    from ..models import Episode, EpisodeStatus

    episode = db.query(Episode).filter_by(id=episode_id, podcast_id=podcast_id).first()
    if not episode:
        raise HTTPException(status_code=404, detail="Episode not found")

    episode.status = EpisodeStatus.PENDING.value
    episode.retry_count = 0
    episode.error_message = None
    db.commit()

    return {"status": "queued"}


@router.post("/{podcast_id}/episodes/{episode_id}/skip")
async def skip_episode(
    podcast_id: str,
    episode_id: str,
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Mark an episode as skipped."""
    from ..models import Episode, EpisodeStatus

    episode = db.query(Episode).filter_by(id=episode_id, podcast_id=podcast_id).first()
    if not episode:
        raise HTTPException(status_code=404, detail="Episode not found")

    episode.status = EpisodeStatus.SKIPPED.value
    db.commit()

    return {"status": "skipped"}


@router.post("/{podcast_id}/episodes/skip-all")
async def skip_all_episodes(
    podcast_id: str,
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Skip all unprocessed episodes for a podcast."""
    from ..models import Episode, EpisodeStatus

    podcast = db.query(Podcast).filter_by(id=podcast_id).first()
    if not podcast:
        raise HTTPException(status_code=404, detail="Podcast not found")

    # Skip all pending/failed episodes
    updated = (
        db.query(Episode)
        .filter_by(podcast_id=podcast_id)
        .filter(Episode.status.in_([EpisodeStatus.PENDING.value, EpisodeStatus.FAILED.value]))
        .update({Episode.status: EpisodeStatus.SKIPPED.value}, synchronize_session=False)
    )
    db.commit()

    return {"status": "skipped", "count": updated}


@router.post("/{podcast_id}/episodes/queue-all")
async def queue_all_episodes(
    podcast_id: str,
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Queue all unprocessed episodes for processing."""
    from ..models import Episode, EpisodeStatus

    podcast = db.query(Podcast).filter_by(id=podcast_id).first()
    if not podcast:
        raise HTTPException(status_code=404, detail="Podcast not found")

    # Queue all skipped/failed episodes
    updated = (
        db.query(Episode)
        .filter_by(podcast_id=podcast_id)
        .filter(Episode.status.in_([EpisodeStatus.SKIPPED.value, EpisodeStatus.FAILED.value]))
        .update({Episode.status: EpisodeStatus.PENDING.value, Episode.retry_count: 0, Episode.error_message: None}, synchronize_session=False)
    )
    db.commit()

    return {"status": "queued", "count": updated}


@router.post("/{podcast_id}/auto-process")
async def toggle_auto_process(
    podcast_id: str,
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Toggle auto-process setting for a podcast."""
    podcast = db.query(Podcast).filter_by(id=podcast_id).first()
    if not podcast:
        raise HTTPException(status_code=404, detail="Podcast not found")

    # Auto-process is the strip mode's switch: turning it on means strip, and
    # turning it off leaves a strip podcast as passthrough. A mirror podcast
    # already has it off, so turning it on moves that podcast to strip.
    if podcast.auto_process:
        new_mode = FeedMode.PASSTHROUGH
    else:
        new_mode = FeedMode.STRIP
    mirror.set_feed_mode(db, podcast, new_mode)

    return {"auto_process": podcast.auto_process, "feed_mode": podcast.effective_mode.value}


@router.get("/{podcast_id}/episodes/status")
async def get_episode_statuses(
    podcast_id: str,
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Get status of all episodes for polling updates."""
    from ..models import Episode

    podcast = db.query(Podcast).filter_by(id=podcast_id).first()
    if not podcast:
        raise HTTPException(status_code=404, detail="Podcast not found")

    episodes = (
        db.query(Episode)
        .filter_by(podcast_id=podcast_id)
        .all()
    )

    return {
        "auto_process": podcast.auto_process,
        "feed_mode": podcast.effective_mode.value,
        "mirror": mirror.mirror_counts(db, podcast_id),
        "episodes": {
            ep.id: {
                "status": ep.status,
                "error_message": ep.error_message,
                "ads_removed_seconds": ep.ads_removed_seconds,
                "processed_duration": ep.processed_duration,
                "progress_step": ep.progress_step,
                "progress_percent": ep.progress_percent,
                "llm_cost_usd": float(ep.llm_cost_usd) if ep.llm_cost_usd is not None else None,
                "llm_model": ep.llm_model,
                "detection_source": ep.detection_source,
                "mirror_status": ep.mirror_status,
            }
            for ep in episodes
        },
    }


@router.get("/{podcast_id}/cutmap")
def get_cut_map(
    podcast_id: str,
    db: Session = Depends(get_db),
    _: None = Depends(verify_admin),
):
    """Episodes in this podcast's feed, with how their audio maps to the original.

    The Pocket Casts history script uses it to carry listening positions
    over: a stripped episode's position moves back by the ads cut before it.
    ``keep_segments`` is null for episodes stripped before cut maps were
    saved; the script then scales by duration and says so.
    """
    import json

    from ..models import Episode, EpisodeStatus
    from .feeds import feed_audio

    podcast = db.query(Podcast).filter_by(id=podcast_id).first()
    if not podcast:
        raise HTTPException(status_code=404, detail="Podcast not found")

    episodes = (
        db.query(Episode)
        .filter(Episode.podcast_id == podcast_id)
        .order_by(Episode.published_at.desc())
        .all()
    )
    rows = []
    for ep in episodes:
        audio = feed_audio(ep)
        if audio is None:
            continue
        stripped = audio[0] == ep.processed_audio_key and ep.status == EpisodeStatus.COMPLETE.value
        keep = None
        if stripped and ep.keep_segments_json:
            try:
                keep = json.loads(ep.keep_segments_json)
            except ValueError:
                keep = None
        rows.append({
            "guid": ep.guid,
            "title": ep.title,
            "published_at": ep.published_at.isoformat() if ep.published_at else None,
            "stripped": stripped,
            "original_duration": ep.duration,
            "processed_duration": ep.processed_duration if stripped else None,
            "ads_removed_seconds": ep.ads_removed_seconds if stripped else None,
            "keep_segments": keep,
        })
    return {
        "podcast_id": podcast.id,
        "title": podcast.title,
        "feed_mode": podcast.effective_mode.value,
        "episodes": rows,
    }
