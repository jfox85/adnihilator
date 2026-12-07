"""Pocket Casts sync API client and history-matching helpers.

Pocket Casts has no public API for user data. These calls are the ones its
own apps make (see the open-source Android app's SyncService), so they can
change without notice. Everything here runs on the user's own machine with
their own sign-in; the password is never stored.

Pocket Casts keys listening history by its own episode IDs, which differ
between two feeds of the same show. Carrying history from the original feed
to an Adnihilator feed therefore means matching episodes by title and date,
then writing the state onto the new feed's episodes.
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

import httpx

API_BASE = "https://api.pocketcasts.com"
CACHE_BASE = "https://podcast-api.pocketcasts.com"

STATUS_UNPLAYED = 1
STATUS_IN_PROGRESS = 2
STATUS_PLAYED = 3

MATCH_WINDOW_DAYS = 2


class PocketCastsError(RuntimeError):
    """A Pocket Casts call failed."""


@dataclass
class EpisodeInfo:
    """One episode as Pocket Casts' public podcast cache lists it."""

    uuid: str
    title: str
    published: Optional[datetime]
    duration: Optional[float]


@dataclass
class EpisodeState:
    """A user's state for one episode."""

    uuid: str
    status: int
    position: float
    duration: Optional[float]
    archived: bool
    starred: bool


class PocketCastsClient:
    """Minimal client for the Pocket Casts sync API."""

    def __init__(self, token: str, http: Optional[httpx.Client] = None):
        self._token = token
        self._http = http or httpx.Client(timeout=30.0, headers={"User-Agent": "adnihilator"})

    @classmethod
    def login(cls, email: str, password: str, http: Optional[httpx.Client] = None) -> "PocketCastsClient":
        """Sign in with email and password and return a client holding the token."""
        http = http or httpx.Client(timeout=30.0, headers={"User-Agent": "adnihilator"})
        response = http.post(
            f"{API_BASE}/user/login",
            json={"email": email, "password": password, "scope": "webplayer"},
        )
        if response.status_code != 200:
            raise PocketCastsError(f"Sign-in failed (HTTP {response.status_code})")
        token = response.json().get("token")
        if not token:
            raise PocketCastsError("Sign-in answered without a token")
        return cls(token, http)

    def _post(self, path: str, body: dict) -> Any:
        response = self._http.post(
            f"{API_BASE}{path}",
            json=body,
            headers={"Authorization": f"Bearer {self._token}"},
        )
        if response.status_code == 401:
            raise PocketCastsError("Pocket Casts sign-in expired; sign in again")
        if response.status_code != 200:
            raise PocketCastsError(f"{path} failed (HTTP {response.status_code})")
        return response.json() if response.content else {}

    def subscriptions(self) -> list[dict]:
        """Podcasts the user follows: uuid, title, author, url where given."""
        data = self._post("/user/podcast/list", {"v": 1})
        return list(data.get("podcasts") or [])

    def episode_states(self, podcast_uuid: str) -> dict[str, EpisodeState]:
        """The user's state for every episode of a podcast that has one."""
        data = self._post("/user/podcast/episodes", {"uuid": podcast_uuid})
        states = {}
        for row in data.get("episodes") or []:
            uuid = row.get("uuid")
            if not uuid:
                continue
            states[uuid] = EpisodeState(
                uuid=uuid,
                status=int(row.get("playingStatus") or STATUS_UNPLAYED),
                position=float(row.get("playedUpTo") or 0),
                duration=_float_or_none(row.get("duration")),
                archived=bool(row.get("isDeleted")),
                starred=bool(row.get("starred")),
            )
        return states

    def update_episode(
        self,
        podcast_uuid: str,
        episode_uuid: str,
        status: int,
        position: float,
        duration: Optional[float] = None,
    ) -> None:
        """Write one episode's played status and position."""
        body: dict[str, Any] = {
            "uuid": episode_uuid,
            "podcast": podcast_uuid,
            "status": status,
            "position": int(position),
        }
        if duration:
            body["duration"] = int(duration)
        self._post("/sync/update_episode", body)

    def podcast_episodes(self, podcast_uuid: str) -> list[EpisodeInfo]:
        """Every episode of a podcast from Pocket Casts' public cache."""
        response = self._http.get(f"{CACHE_BASE}/podcast/full/{podcast_uuid}")
        if response.status_code != 200:
            raise PocketCastsError(
                f"Pocket Casts has no episode list for {podcast_uuid} yet (HTTP {response.status_code})"
            )
        podcast = response.json().get("podcast") or {}
        return [
            EpisodeInfo(
                uuid=row["uuid"],
                title=row.get("title") or "",
                published=parse_time(row.get("published")),
                duration=_float_or_none(row.get("duration")),
            )
            for row in podcast.get("episodes") or []
            if row.get("uuid")
        ]


def _float_or_none(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def parse_time(value: Any) -> Optional[datetime]:
    """Parse an ISO time to a naive UTC datetime; None if it can't."""
    if not value or not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def normalize_title(title: str) -> str:
    """Title reduced to lowercase letters and digits, for matching."""
    text = unicodedata.normalize("NFKD", title or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def match_by_title_and_date(
    item_title: str,
    item_published: Optional[datetime],
    candidates: Iterable[Any],
    title_of=lambda c: c.title,
    published_of=lambda c: c.published,
    window_days: int = MATCH_WINDOW_DAYS,
) -> Optional[Any]:
    """The candidate with the same normalized title published nearest in time.

    A candidate more than ``window_days`` away doesn't match. When either side
    has no date, a title match counts only if it is the sole one. Episodes
    without a title never match, since dates alone are too loose.
    """
    key = normalize_title(item_title)
    if not key:
        return None
    same_title = [c for c in candidates if normalize_title(title_of(c) or "") == key]
    if not same_title:
        return None
    dated = []
    for candidate in same_title:
        published = published_of(candidate)
        if item_published is None or published is None:
            continue
        gap = abs((published - item_published).total_seconds())
        if gap <= window_days * 86400:
            dated.append((gap, candidate))
    if dated:
        dated.sort(key=lambda pair: pair[0])
        return dated[0][1]
    if len(same_title) == 1 and (item_published is None or published_of(same_title[0]) is None):
        return same_title[0]
    return None


def map_position(
    position: float,
    keep_segments: Optional[list] = None,
    original_duration: Optional[float] = None,
    processed_duration: Optional[float] = None,
) -> tuple[float, str]:
    """Move a position in the original audio onto the processed audio.

    With the kept spans of the original, the new position is the kept time
    before the old one, so a listener resumes at the same sentence. A position
    inside a cut ad lands where the show resumes. Without spans it scales by
    duration, which can be off by the length of an ad.

    Returns:
        The new position and how it was found: ``exact``, ``scaled`` or ``same``.
    """
    if keep_segments:
        kept = 0.0
        for span in sorted(keep_segments, key=lambda s: s[0]):
            start, end = float(span[0]), float(span[1])
            if start >= position:
                break
            kept += min(end, position) - start
        return max(0.0, kept), "exact"
    if original_duration and processed_duration and original_duration > 0:
        ratio = min(1.0, processed_duration / original_duration)
        return max(0.0, position * ratio), "scaled"
    return position, "same"


@dataclass
class PlannedUpdate:
    """One episode's history to write onto the new feed, or why it's skipped."""

    title: str
    old_uuid: str
    new_uuid: Optional[str]
    status: int
    old_position: float
    new_position: float
    how: str
    skip_reason: Optional[str] = None


def plan_migration(
    old_states: dict[str, EpisodeState],
    old_episodes: list[EpisodeInfo],
    new_episodes: list[EpisodeInfo],
    new_states: dict[str, EpisodeState],
    cut_map: Optional[list[dict]] = None,
) -> list[PlannedUpdate]:
    """Work out what to write on the new feed for each played or started episode.

    Never moves an episode backward: if the new feed's copy is already played,
    or further along, it is left alone. Archived episodes are reported, not
    carried over, since the sync API has no archive write here.
    """
    info_by_uuid = {e.uuid: e for e in old_episodes}
    cut_map = cut_map or []
    plan: list[PlannedUpdate] = []

    for uuid, state in old_states.items():
        if state.status not in (STATUS_IN_PROGRESS, STATUS_PLAYED) and state.position <= 0:
            continue
        info = info_by_uuid.get(uuid)
        title = info.title if info else ""
        status = STATUS_PLAYED if state.status == STATUS_PLAYED else STATUS_IN_PROGRESS
        update = PlannedUpdate(
            title=title or uuid,
            old_uuid=uuid,
            new_uuid=None,
            status=status,
            old_position=state.position,
            new_position=state.position,
            how="same",
        )
        plan.append(update)

        if info is None:
            update.skip_reason = "not in Pocket Casts' episode list for the old feed"
            continue
        target = match_by_title_and_date(info.title, info.published, new_episodes)
        if target is None:
            update.skip_reason = "not in the new feed"
            continue
        update.new_uuid = target.uuid

        if status == STATUS_IN_PROGRESS:
            cut = match_by_title_and_date(
                info.title,
                info.published,
                cut_map,
                title_of=lambda c: c.get("title"),
                published_of=lambda c: parse_time(c.get("published_at")),
            )
            if cut and cut.get("stripped"):
                update.new_position, update.how = map_position(
                    state.position,
                    cut.get("keep_segments"),
                    cut.get("original_duration") or info.duration,
                    cut.get("processed_duration") or target.duration,
                )
            else:
                update.new_position, update.how = state.position, "same"
        else:
            update.new_position = target.duration or 0
            update.how = "played"

        existing = new_states.get(target.uuid)
        if existing:
            if existing.status == STATUS_PLAYED:
                update.skip_reason = "already played on the new feed"
            elif status == STATUS_IN_PROGRESS and existing.position >= update.new_position:
                update.skip_reason = "already further along on the new feed"
        if state.archived and update.skip_reason is None and status == STATUS_IN_PROGRESS:
            update.how += ", was archived"

    return plan


def apply_plan(
    client: PocketCastsClient,
    new_podcast_uuid: str,
    plan: list[PlannedUpdate],
    new_episodes: list[EpisodeInfo],
    delay_seconds: float = 0.3,
    sleep=time.sleep,
) -> int:
    """Write every planned update that isn't skipped. Returns how many were written."""
    durations = {e.uuid: e.duration for e in new_episodes}
    written = 0
    for update in plan:
        if update.skip_reason or not update.new_uuid:
            continue
        client.update_episode(
            new_podcast_uuid,
            update.new_uuid,
            update.status,
            update.new_position,
            durations.get(update.new_uuid),
        )
        written += 1
        sleep(delay_seconds)
    return written
