"""RSS feed routes."""

import os
from datetime import timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from feedgen.feed import FeedGenerator
from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from ..dependencies import get_db
from ..models import Episode, EpisodeStatus, MirrorStatus, Podcast
from ..services.r2 import get_audio_url


def format_duration(seconds: int | float | None) -> str | None:
    """Format duration in seconds to HH:MM:SS format for iTunes."""
    if seconds is None:
        return None
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def feed_audio(episode: Episode) -> tuple[str, int, str] | None:
    """The audio an episode's feed entry serves: key, size and type.

    Ad-free audio wins over a mirrored copy. An episode with neither isn't
    listed. Size is 0 when unknown, which RSS readers accept.
    """
    if episode.status == EpisodeStatus.COMPLETE.value and episode.processed_audio_key:
        return episode.processed_audio_key, episode.processed_audio_size or 0, "audio/mpeg"
    if episode.mirror_status == MirrorStatus.COMPLETE.value and episode.mirror_audio_key:
        return (
            episode.mirror_audio_key,
            episode.mirror_audio_size or 0,
            episode.mirror_audio_type or "audio/mpeg",
        )
    return None


router = APIRouter(tags=["feeds"])


@router.get("/feed/{feed_token}.xml")
async def get_feed(
    feed_token: str,
    request: Request,
    db: Session = Depends(get_db),
):
    """Generate RSS feed for a podcast."""
    podcast = db.query(Podcast).filter_by(feed_token=feed_token).first()
    if not podcast:
        raise HTTPException(status_code=404, detail="Feed not found")

    # Episodes with ad-free audio or a finished mirror copy. The feed is built
    # from the database, so episodes stay listed after the show pulls them.
    episodes = (
        db.query(Episode)
        .filter(
            Episode.podcast_id == podcast.id,
            or_(
                and_(
                    Episode.status == EpisodeStatus.COMPLETE.value,
                    Episode.processed_audio_key.isnot(None),
                ),
                and_(
                    Episode.mirror_status == MirrorStatus.COMPLETE.value,
                    Episode.mirror_audio_key.isnot(None),
                ),
            ),
        )
        .order_by(Episode.published_at.desc())
        .all()
    )

    # Build feed
    fg = FeedGenerator()
    fg.load_extension("podcast")

    # Channel metadata
    title_suffix = os.environ.get("FEED_TITLE_SUFFIX", "")
    fg.title((podcast.title or "Untitled Podcast") + title_suffix)
    fg.link(href=podcast.source_rss_url, rel="alternate")

    # Use original description if available, otherwise create one
    if podcast.description:
        fg.description(podcast.description)
    else:
        fg.description(f"Ad-free version of {podcast.title or 'podcast'}")

    # Self-referencing link for the feed
    feed_url = str(request.url)
    fg.link(href=feed_url, rel="self", type="application/rss+xml")

    # Podcast artwork
    if podcast.artwork_url:
        fg.image(podcast.artwork_url)
        fg.podcast.itunes_image(podcast.artwork_url)

    # iTunes-specific channel tags
    fg.podcast.itunes_author(podcast.title or "Unknown")
    # Keep these personal feeds out of podcast directories and app search.
    fg.podcast.itunes_block(True)
    if podcast.description:
        fg.podcast.itunes_summary(podcast.description)

    for episode in episodes:
        audio = feed_audio(episode)
        stripped = bool(audio) and audio[0] == episode.processed_audio_key
        fe = fg.add_entry()
        fe.id(episode.guid)
        fe.title(episode.title or "Untitled Episode")

        # Episode description/summary
        # Prefer the description whose chapter times match the processed audio.
        description = (episode.processed_description if stripped else None) or episode.description
        if description:
            fe.description(description)
            fe.podcast.itunes_summary(description)

        if episode.published_at:
            # feedgen requires timezone-aware datetimes
            pub_date = episode.published_at
            if pub_date.tzinfo is None:
                pub_date = pub_date.replace(tzinfo=timezone.utc)
            fe.pubDate(pub_date)

        # Episode duration - use processed duration if available, otherwise original
        duration = (episode.processed_duration if stripped else None) or episode.duration
        if duration:
            fe.podcast.itunes_duration(format_duration(duration))

        # Audio enclosure pointing to R2
        if audio:
            key, size, audio_type = audio
            fe.enclosure(get_audio_url(key), str(size), audio_type)

    rss_xml = fg.rss_str(pretty=True)
    return Response(content=rss_xml, media_type="application/xml")
