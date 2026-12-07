"""Tests for Pocket Casts history matching and position mapping."""

from datetime import datetime

import httpx
import pytest

from adnihilator.pocketcasts import (
    STATUS_IN_PROGRESS,
    STATUS_PLAYED,
    EpisodeInfo,
    EpisodeState,
    PocketCastsClient,
    apply_plan,
    map_position,
    match_by_title_and_date,
    normalize_title,
    parse_time,
    plan_migration,
)


def info(uuid, title, day, duration=3600.0):
    return EpisodeInfo(uuid=uuid, title=title, published=datetime(2026, 3, day, 10), duration=duration)


def state(uuid, status, position=0.0, archived=False):
    return EpisodeState(uuid=uuid, status=status, position=position, duration=3600.0, archived=archived, starred=False)


def test_normalize_title_ignores_case_punctuation_and_accents():
    assert normalize_title("Épisode #12: The Café!") == normalize_title("episode 12 the cafe")


def test_parse_time_returns_naive_utc():
    assert parse_time("2026-03-01T10:00:00Z") == datetime(2026, 3, 1, 10)
    assert parse_time("2026-03-01T02:00:00-08:00") == datetime(2026, 3, 1, 10)
    assert parse_time("garbage") is None


def test_match_prefers_nearest_date_and_respects_window():
    candidates = [info("a", "Mailbag", 1), info("b", "Mailbag", 8), info("c", "Other", 1)]
    assert match_by_title_and_date("mailbag", datetime(2026, 3, 8, 12), candidates).uuid == "b"
    assert match_by_title_and_date("Mailbag", datetime(2026, 3, 20), candidates) is None
    assert match_by_title_and_date("", datetime(2026, 3, 1), candidates) is None


def test_match_without_dates_needs_a_unique_title():
    undated = [EpisodeInfo("a", "Solo", None, None), EpisodeInfo("b", "Twin", None, None), EpisodeInfo("c", "Twin", None, None)]
    assert match_by_title_and_date("Solo", None, undated).uuid == "a"
    assert match_by_title_and_date("Twin", None, undated) is None


def test_map_position_with_keep_segments():
    keep = [[0, 100], [160, 1000], [1090, 2000]]
    assert map_position(50, keep) == (50, "exact")
    assert map_position(130, keep) == (100, "exact")  # inside a cut ad: lands where the show resumes
    assert map_position(500, keep) == (440, "exact")
    assert map_position(1500, keep) == (100 + 840 + 410, "exact")


def test_map_position_scales_without_segments():
    assert map_position(1800, None, 3600, 3000) == (1500, "scaled")
    assert map_position(1800) == (1800, "same")


def test_plan_carries_played_and_resumes_and_never_moves_backward():
    old_eps = [info("o1", "One", 1), info("o2", "Two", 2), info("o3", "Three", 3), info("o4", "Four", 4), info("o5", "Gone", 5)]
    new_eps = [info("n1", "One", 1, 3000.0), info("n2", "Two", 2, 3000.0), info("n3", "Three", 3), info("n4", "Four", 4)]
    old_states = {
        "o1": state("o1", STATUS_PLAYED),
        "o2": state("o2", STATUS_IN_PROGRESS, 500),
        "o3": state("o3", STATUS_IN_PROGRESS, 600),
        "o4": state("o4", STATUS_PLAYED),
        "o5": state("o5", STATUS_IN_PROGRESS, 10),
        "o6": state("o6", 1, 0),
    }
    new_states = {"n3": state("n3", STATUS_IN_PROGRESS, 900), "n4": state("n4", STATUS_PLAYED)}
    cut_map = [
        {"title": "Two", "published_at": "2026-03-02T10:00:00", "stripped": True,
         "keep_segments": [[0, 100], [160, 3600]], "original_duration": 3600, "processed_duration": 3540},
    ]
    plan = {u.old_uuid: u for u in plan_migration(old_states, old_eps, new_eps, new_states, cut_map)}

    assert set(plan) == {"o1", "o2", "o3", "o4", "o5"}
    assert plan["o1"].new_uuid == "n1" and plan["o1"].status == STATUS_PLAYED and plan["o1"].skip_reason is None
    assert plan["o1"].new_position == 3000.0
    assert plan["o2"].new_uuid == "n2" and plan["o2"].new_position == 440 and plan["o2"].how == "exact"
    assert plan["o3"].skip_reason == "already further along on the new feed"
    assert plan["o4"].skip_reason == "already played on the new feed"
    assert plan["o5"].skip_reason == "not in the new feed"


class RecordingClient:
    def __init__(self):
        self.calls = []

    def update_episode(self, podcast, episode, status, position, duration=None):
        self.calls.append((podcast, episode, status, int(position), duration))


def test_apply_plan_writes_only_unskipped():
    old_eps = [info("o1", "One", 1), info("o2", "Two", 2)]
    new_eps = [info("n1", "One", 1, 3000.0)]
    plan = plan_migration(
        {"o1": state("o1", STATUS_IN_PROGRESS, 120), "o2": state("o2", STATUS_PLAYED)},
        old_eps, new_eps, {},
    )
    client = RecordingClient()
    assert apply_plan(client, "NEW", plan, new_eps, sleep=lambda s: None) == 1
    assert client.calls == [("NEW", "n1", STATUS_IN_PROGRESS, 120, 3000.0)]


def test_client_login_and_calls_use_bearer_token():
    seen = []

    def handler(request: httpx.Request):
        seen.append(request)
        if request.url.path == "/user/login":
            return httpx.Response(200, json={"token": "tok"})
        if request.url.path == "/user/podcast/episodes":
            return httpx.Response(200, json={"episodes": [{"uuid": "e1", "playingStatus": 2, "playedUpTo": 61, "duration": 100}]})
        if request.url.path.startswith("/podcast/full/"):
            return httpx.Response(200, json={"podcast": {"episodes": [{"uuid": "e1", "title": "T", "published": "2026-03-01T10:00:00Z", "duration": 100}]}})
        return httpx.Response(200, json={})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = PocketCastsClient.login("me@example.com", "pw", http=http)
    states = client.episode_states("p1")
    assert states["e1"].position == 61 and states["e1"].status == STATUS_IN_PROGRESS
    episodes = client.podcast_episodes("p1")
    assert episodes[0].published == datetime(2026, 3, 1, 10)
    client.update_episode("p1", "e1", STATUS_IN_PROGRESS, 61.7, 100)
    assert seen[1].headers["Authorization"] == "Bearer tok"
    assert b'"position":61' in seen[-1].content.replace(b" ", b"")


def test_client_reports_expired_sign_in():
    from adnihilator.pocketcasts import PocketCastsError

    http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    with pytest.raises(PocketCastsError, match="expired"):
        PocketCastsClient("old", http).subscriptions()
