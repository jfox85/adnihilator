"""Feed synchronization service."""

import socket
import threading
from datetime import datetime
from calendar import timegm

import feedparser
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from adnihilator.redaction import redact_secrets

from ..models import Episode, EpisodeStatus, FeedMode, MirrorStatus, Podcast


class FeedSyncError(RuntimeError):
    """A failed feed update with safe diagnostics and a rolled-back session."""


def parse_duration(duration_str: str | None) -> int | None:
    """Parse duration string to seconds.

    Supports formats like:
    - "3600" (seconds)
    - "01:00:00" (HH:MM:SS)
    - "60:00" (MM:SS)
    """
    if not duration_str:
        return None

    try:
        # Try parsing as integer seconds
        return int(duration_str)
    except ValueError:
        pass

    # Try parsing as HH:MM:SS or MM:SS
    parts = duration_str.split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        elif len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
    except ValueError:
        pass

    return None


def _enclosure_type(value) -> str | None:
    """Keep a plausible MIME type from a feed enclosure."""
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    if not value or len(value) > 100 or "/" not in value or any(c.isspace() for c in value):
        return None
    return value


def _enclosure_length(value) -> int | None:
    """Keep a positive byte length from a feed enclosure."""
    try:
        length = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return length if 0 < length < 2**31 else None


def sync_podcast(db: Session, podcast: Podcast) -> int:
    """Sync and commit one podcast, rolling back the session on failure.

    Retry once only when another sync inserted the same episode GUID after
    this sync's snapshot. Other database and feed errors are not retried.

    Args:
        db: Database session
        podcast: Podcast to sync

    Returns:
        Number of new episodes added
    """
    try:
        return _sync_podcast_entries(db, podcast)
    except Exception as error:
        db.rollback()
        guid_conflict = (
            isinstance(error, IntegrityError)
            and "UNIQUE constraint failed: episodes.podcast_id, episodes.guid" in str(error.orig)
        )
        if not guid_conflict:
            raise FeedSyncError(
                f"Feed sync failed ({type(error).__name__}): {redact_secrets(str(error))}"
            ) from None

    # Another process may have committed the same GUID after our snapshot.
    # Reload once after rollback; unrelated constraints must never be retried.
    try:
        return _sync_podcast_entries(db, podcast)
    except Exception as error:
        db.rollback()
        raise FeedSyncError(
            f"Feed sync failed ({type(error).__name__}): {redact_secrets(str(error))}"
        ) from None


# feedparser has no timeout parameter and uses urllib, which honours the
# process-wide default socket timeout. Bound each fetch so a stalled feed
# server cannot hang a sync forever.
FEED_FETCH_TIMEOUT_SECONDS = 30
_SOCKET_TIMEOUT_LOCK = threading.Lock()


def _parse_feed(url: str):
    """Fetch and parse a feed with a bounded network timeout."""
    with _SOCKET_TIMEOUT_LOCK:
        previous = socket.getdefaulttimeout()
        socket.setdefaulttimeout(FEED_FETCH_TIMEOUT_SECONDS)
        try:
            return feedparser.parse(url)
        finally:
            socket.setdefaulttimeout(previous)


def _sync_podcast_entries(db: Session, podcast: Podcast) -> int:
    """Apply one feed, leaving rollback on failure to the public sync boundary."""
    feed = _parse_feed(podcast.source_rss_url)

    # Update podcast metadata
    if hasattr(feed.feed, "title"):
        podcast.title = feed.feed.title
    if hasattr(feed.feed, "summary"):
        podcast.description = feed.feed.summary
    elif hasattr(feed.feed, "subtitle"):
        podcast.description = feed.feed.subtitle

    # Get artwork URL - prefer itunes:image (larger) over regular image (often favicon)
    # feedparser stores itunes:image as href in a dict with 'href' key
    if hasattr(feed.feed, "itunes_image"):
        # itunes_image can be a dict with 'href' or the href directly
        itunes_img = feed.feed.itunes_image
        if isinstance(itunes_img, dict) and "href" in itunes_img:
            podcast.artwork_url = itunes_img["href"]
        elif isinstance(itunes_img, str):
            podcast.artwork_url = itunes_img
    elif hasattr(feed.feed, "image") and hasattr(feed.feed.image, "href"):
        # Fall back to regular image (may be small favicon)
        podcast.artwork_url = feed.feed.image.href

    # Get existing episode GUIDs
    existing_guids = set(
        guid for (guid,) in db.query(Episode.guid).filter_by(podcast_id=podcast.id).all()
    )

    added = 0
    for entry in feed.entries:
        guid = getattr(entry, "id", None) or getattr(entry, "link", None)
        if not guid or guid in existing_guids:
            continue

        # Extract audio URL, type and length from enclosures
        audio_url = None
        audio_type = None
        audio_length = None
        if hasattr(entry, "enclosures") and entry.enclosures:
            for enc in entry.enclosures:
                if hasattr(enc, "href"):
                    audio_url = enc.href
                    audio_type = _enclosure_type(enc.get("type"))
                    audio_length = _enclosure_length(enc.get("length"))
                    break

        # Parse published date
        published_at = None
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            try:
                published_at = datetime.utcfromtimestamp(timegm(entry.published_parsed))
            except (ValueError, OverflowError):
                pass

        # Get episode description
        description = getattr(entry, "summary", None) or getattr(entry, "description", None)

        # Get episode duration (itunes:duration)
        duration = parse_duration(getattr(entry, "itunes_duration", None))

        # Get episode source URL (web page link for transcripts)
        source_url = getattr(entry, "link", None)

        episode = Episode(
            podcast_id=podcast.id,
            guid=guid,
            title=getattr(entry, "title", None),
            description=description,
            duration=duration,
            original_audio_url=audio_url,
            original_audio_type=audio_type,
            original_audio_length=audio_length,
            source_url=source_url,
            published_at=published_at,
            status=EpisodeStatus.PENDING.value if podcast.auto_process else EpisodeStatus.SKIPPED.value,
            # Mirror podcasts copy every new episode; strip podcasts remove its ads instead.
            mirror_status=(
                MirrorStatus.PENDING.value
                if podcast.effective_mode == FeedMode.MIRROR and audio_url
                else None
            ),
        )
        db.add(episode)
        existing_guids.add(guid)
        added += 1

    podcast.last_synced_at = datetime.utcnow()
    db.commit()
    return added


def sync_all_podcasts(db: Session) -> dict:
    """Sync all podcasts.

    Returns:
        Dict mapping podcast IDs to number of new episodes
    """
    results = {}
    podcast_ids = [podcast_id for (podcast_id,) in db.query(Podcast.id).all()]

    for podcast_id in podcast_ids:
        try:
            podcast = db.get(Podcast, podcast_id)
            if podcast is None:
                continue
            added = sync_podcast(db, podcast)
            results[podcast_id] = {"added": added, "error": None}
        except Exception as e:
            db.rollback()
            results[podcast_id] = {"added": 0, "error": redact_secrets(str(e))}

    return results
