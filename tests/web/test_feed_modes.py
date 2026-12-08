"""Tests for feed modes: the mirror job, the mode endpoint, feeds, cut maps
and the feed list transformer."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from lxml import etree

from web.models import Episode, EpisodeStatus, FeedMode, MirrorBackfill, MirrorStatus, Podcast

AUTH = ("admin", "testpass")


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "testpass")
    monkeypatch.setenv("WORKER_API_KEY", "test-key")
    monkeypatch.setenv("R2_PUBLIC_URL", "https://audio.example.com")
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))
    monkeypatch.delenv("PUBLIC_BASE_URL", raising=False)
    from web.app import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def db(client):
    from web.dependencies import SessionFactory

    session = SessionFactory()
    yield session
    session.close()


def make_podcast(db, url="https://example.com/feed.xml", auto_process=False, title="Show"):
    podcast = Podcast(source_rss_url=url, title=title, auto_process=auto_process)
    db.add(podcast)
    db.commit()
    return podcast


def make_episode(db, podcast, n, status=EpisodeStatus.SKIPPED, days_ago=None, **kw):
    published = datetime(2026, 1, 1) + timedelta(days=n) if days_ago is None else datetime.utcnow() - timedelta(days=days_ago)
    ep = Episode(
        podcast_id=podcast.id,
        guid=f"guid-{n}",
        title=f"Episode {n}",
        original_audio_url=f"https://cdn.example.com/{n}.mp3",
        original_audio_type="audio/mpeg",
        published_at=published,
        status=status.value,
        duration=3600,
        **kw,
    )
    db.add(ep)
    db.commit()
    return ep


class FakeStore:
    def __init__(self):
        self.uploads = {}

    def upload_file(self, local_path, key, content_type="audio/mpeg"):
        self.uploads[key] = (Path(local_path).read_bytes(), content_type)

    def get_file_size(self, key):
        return len(self.uploads[key][0])


def fake_fetch(url, path):
    Path(path).write_bytes(b"ID3" + url.encode())


def failing_fetch(url, path):
    raise RuntimeError("connection reset by https://user:secret@cdn.example.com")


# --- mirror service ---------------------------------------------------------


def test_effective_mode_follows_auto_process_until_set(db):
    from web.services.mirror import set_feed_mode

    on = make_podcast(db, url="https://a.example.com/rss", auto_process=True)
    off = make_podcast(db, url="https://b.example.com/rss")
    assert on.effective_mode == FeedMode.STRIP
    assert off.effective_mode == FeedMode.PASSTHROUGH

    set_feed_mode(db, off, FeedMode.MIRROR)
    assert off.effective_mode == FeedMode.MIRROR
    assert off.auto_process is False
    set_feed_mode(db, off, FeedMode.STRIP)
    assert off.auto_process is True


def test_mirror_recent_backfill_marks_newest_n(db):
    from web.services.mirror import set_feed_mode

    podcast = make_podcast(db)
    eps = [make_episode(db, podcast, n) for n in range(5)]
    queued = set_feed_mode(db, podcast, FeedMode.MIRROR, MirrorBackfill.RECENT, 2)
    assert queued == 2
    statuses = {e.title: db.get(Episode, e.id).mirror_status for e in eps}
    assert statuses["Episode 4"] == MirrorStatus.PENDING.value
    assert statuses["Episode 3"] == MirrorStatus.PENDING.value
    assert statuses["Episode 0"] is None


def test_mirror_new_backfill_marks_nothing_existing(db):
    from web.services.mirror import set_feed_mode

    podcast = make_podcast(db)
    make_episode(db, podcast, 1)
    assert set_feed_mode(db, podcast, FeedMode.MIRROR, MirrorBackfill.NEW) == 0


def test_strip_mode_mirrors_only_unprocessed_back_catalog(db):
    from web.services.mirror import set_feed_mode

    podcast = make_podcast(db)
    done = make_episode(db, podcast, 1, status=EpisodeStatus.COMPLETE, processed_audio_key="p/1.mp3")
    skipped = make_episode(db, podcast, 2)
    set_feed_mode(db, podcast, FeedMode.STRIP, MirrorBackfill.ALL)
    assert db.get(Episode, done.id).mirror_status is None
    assert db.get(Episode, skipped.id).mirror_status == MirrorStatus.PENDING.value


def test_passthrough_cancels_pending(db):
    from web.services.mirror import set_feed_mode

    podcast = make_podcast(db)
    ep = make_episode(db, podcast, 1)
    set_feed_mode(db, podcast, FeedMode.MIRROR, MirrorBackfill.ALL)
    set_feed_mode(db, podcast, FeedMode.PASSTHROUGH)
    assert db.get(Episode, ep.id).mirror_status is None


def test_mirror_episode_uploads_and_records(db):
    from web.services.mirror import mirror_episode, run_mirror_batch, set_feed_mode

    podcast = make_podcast(db)
    ep = make_episode(db, podcast, 1)
    set_feed_mode(db, podcast, FeedMode.MIRROR, MirrorBackfill.ALL)
    store = FakeStore()
    assert run_mirror_batch(db, store, fetch=fake_fetch) == {"mirrored": 1, "failed": 0}
    ep = db.get(Episode, ep.id)
    assert ep.mirror_status == MirrorStatus.COMPLETE.value
    assert ep.mirror_audio_key == f"{podcast.id}/mirror/{ep.id}.mp3"
    assert ep.mirror_audio_size == len(store.uploads[ep.mirror_audio_key][0])
    assert store.uploads[ep.mirror_audio_key][1] == "audio/mpeg"


def test_mirror_failure_retries_then_fails_without_leaking_credentials(db):
    from web.services.mirror import MIRROR_MAX_ATTEMPTS, run_mirror_batch, set_feed_mode

    podcast = make_podcast(db)
    ep = make_episode(db, podcast, 1)
    set_feed_mode(db, podcast, FeedMode.MIRROR, MirrorBackfill.ALL)
    for _ in range(MIRROR_MAX_ATTEMPTS):
        run_mirror_batch(db, FakeStore(), fetch=failing_fetch)
    ep = db.get(Episode, ep.id)
    assert ep.mirror_status == MirrorStatus.FAILED.value
    assert "secret" not in (ep.mirror_error or "")


def test_new_episode_from_sync_is_marked_for_mirror(db, monkeypatch):
    from web.services import feed_sync
    from web.services.mirror import set_feed_mode

    podcast = make_podcast(db)
    set_feed_mode(db, podcast, FeedMode.MIRROR, MirrorBackfill.NEW)
    rss = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>Show</title>
    <item><title>Fresh</title><guid>fresh-1</guid><pubDate>Mon, 07 Dec 2026 10:00:00 GMT</pubDate>
    <enclosure url="https://cdn.example.com/fresh.m4a" type="audio/x-m4a" length="12345"/></item>
    </channel></rss>"""
    import feedparser

    monkeypatch.setattr(feed_sync, "_parse_feed", lambda url: feedparser.parse(rss))
    feed_sync.sync_podcast(db, podcast)
    ep = db.query(Episode).filter_by(guid="fresh-1").one()
    assert ep.mirror_status == MirrorStatus.PENDING.value
    assert ep.original_audio_type == "audio/x-m4a"
    assert ep.original_audio_length == 12345


# --- routes -------------------------------------------------------------------


def test_mode_endpoint_sets_mode_and_queues(client, db):
    podcast = make_podcast(db)
    make_episode(db, podcast, 1)
    r = client.post(f"/podcasts/{podcast.id}/mode", json={"mode": "mirror", "backfill": "all"}, auth=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert body["feed_mode"] == "mirror"
    assert body["queued"] == 1
    assert body["mirror"] == {"pending": 1}

    listed = client.get("/podcasts", auth=AUTH).json()
    assert listed[0]["feed_mode"] == "mirror"


def test_mode_endpoint_rejects_bad_mode_and_needs_admin(client, db):
    podcast = make_podcast(db)
    assert client.post(f"/podcasts/{podcast.id}/mode", json={"mode": "nope"}, auth=AUTH).status_code == 422
    assert client.post(f"/podcasts/{podcast.id}/mode", json={"mode": "mirror"}).status_code in (401, 302, 303, 307)
    assert client.post("/podcasts/missing/mode", json={"mode": "mirror"}, auth=AUTH).status_code == 404


def test_auto_process_toggle_moves_between_strip_and_passthrough(client, db):
    podcast = make_podcast(db)
    r = client.post(f"/podcasts/{podcast.id}/auto-process", auth=AUTH).json()
    assert r == {"auto_process": True, "feed_mode": "strip"}
    r = client.post(f"/podcasts/{podcast.id}/auto-process", auth=AUTH).json()
    assert r == {"auto_process": False, "feed_mode": "passthrough"}


def test_retry_failed_mirrors(client, db):
    podcast = make_podcast(db)
    make_episode(db, podcast, 1, mirror_status=MirrorStatus.FAILED.value, mirror_attempts=3)
    r = client.post(f"/podcasts/{podcast.id}/mirror/retry", auth=AUTH).json()
    assert r["requeued"] == 1
    assert r["mirror"] == {"pending": 1}


def test_dashboard_shows_mode_select(client, db):
    podcast = make_podcast(db, auto_process=True)
    make_episode(db, podcast, 1, mirror_status=MirrorStatus.COMPLETE.value)
    html = client.get("/", auth=AUTH).text
    assert 'class="feed-mode-select"' in html
    assert '<option value="strip" selected>' in html
    assert "Copied 1" in html


# --- feeds --------------------------------------------------------------------

NS = {"itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd"}


def test_feed_serves_mirror_copies_and_stripped_audio(client, db):
    podcast = make_podcast(db)
    stripped = make_episode(
        db, podcast, 2, status=EpisodeStatus.COMPLETE, processed_audio_key="p/2.mp3",
        processed_audio_size=999, processed_duration=3000.0,
    )
    mirrored = make_episode(
        db, podcast, 1, mirror_status=MirrorStatus.COMPLETE.value,
        mirror_audio_key="p/mirror/1.m4a", mirror_audio_size=555, mirror_audio_type="audio/x-m4a",
    )
    make_episode(db, podcast, 0)  # neither: not listed

    xml = client.get(f"/feed/{podcast.feed_token}.xml").content
    root = etree.fromstring(xml)
    items = root.findall(".//item")
    assert len(items) == 2
    enclosures = {i.findtext("guid"): i.find("enclosure").attrib for i in items}
    assert enclosures["guid-2"] == {
        "url": "https://audio.example.com/p/2.mp3", "length": "999", "type": "audio/mpeg",
    }
    assert enclosures["guid-1"] == {
        "url": "https://audio.example.com/p/mirror/1.m4a", "length": "555", "type": "audio/x-m4a",
    }
    assert root.findtext(".//channel/itunes:block", namespaces=NS) == "yes"


# --- cut map ------------------------------------------------------------------


def test_cut_map_lists_feed_episodes_with_spans(client, db):
    podcast = make_podcast(db)
    make_episode(
        db, podcast, 2, status=EpisodeStatus.COMPLETE, processed_audio_key="p/2.mp3",
        processed_duration=3000.0, keep_segments_json=json.dumps([[0, 100], [160, 3600]]),
    )
    make_episode(db, podcast, 1, mirror_status=MirrorStatus.COMPLETE.value, mirror_audio_key="m/1.mp3")
    make_episode(db, podcast, 0)
    r = client.get(f"/podcasts/{podcast.id}/cutmap", auth=AUTH).json()
    rows = {e["guid"]: e for e in r["episodes"]}
    assert set(rows) == {"guid-2", "guid-1"}
    assert rows["guid-2"]["stripped"] is True
    assert rows["guid-2"]["keep_segments"] == [[0, 100], [160, 3600]]
    assert rows["guid-1"]["stripped"] is False
    assert client.get(f"/podcasts/{podcast.id}/cutmap").status_code != 200


# --- feed list transformer -------------------------------------------------

OPML = b"""<?xml version="1.0" encoding="utf-8"?>
<opml version="1.0"><head><title>Pocket Casts Feeds</title></head><body>
<outline text="feeds">
  <outline type="rss" text="Mirrored" xmlUrl="http://WWW.Example.com/mirror.xml/" />
  <outline type="rss" text="Stripped" xmlUrl="https://example.com/strip.xml" />
  <outline type="rss" text="Plain" xmlUrl="https://example.com/plain.xml" />
  <outline type="rss" text="Unknown" xmlUrl="https://other.example.net/feed" />
</outline></body></opml>"""


def test_transform_rewrites_by_mode(client, db):
    from web.services.mirror import set_feed_mode

    mirror_pod = make_podcast(db, url="https://example.com/mirror.xml")
    set_feed_mode(db, mirror_pod, FeedMode.MIRROR, MirrorBackfill.NEW)
    strip_pod = make_podcast(db, url="https://example.com/strip.xml", auto_process=True)
    plain_pod = make_podcast(db, url="https://example.com/plain.xml")

    r = client.post("/opml/transform", files={"file": ("pc.opml", OPML, "text/xml")}, auth=AUTH)
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["rewritten"], body["unchanged"], body["unknown"]) == (2, 1, 1)

    root = etree.fromstring(body["opml"].encode())
    urls = {o.get("text"): o.get("xmlUrl") for o in root.iter("outline") if o.get("xmlUrl")}
    assert urls["Mirrored"] == f"http://testserver/feed/{mirror_pod.feed_token}.xml"
    assert urls["Stripped"] == f"http://testserver/feed/{strip_pod.feed_token}.xml"
    assert urls["Plain"] == "https://example.com/plain.xml"
    assert urls["Unknown"] == "https://other.example.net/feed"
    assert root.find(".//head/title").text == "Pocket Casts Feeds"


def test_transform_uses_public_base_url_and_reverts_passthrough(client, db, monkeypatch):
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://pods.example.com/")
    pod = make_podcast(db, url="https://example.com/plain.xml")
    opml = (
        '<opml version="2.0"><body>'
        f'<outline type="rss" text="A" xmlUrl="https://pods.example.com/feed/{pod.feed_token}.xml"/>'
        "</body></opml>"
    ).encode()
    body = client.post("/opml/transform", files={"file": ("a.opml", opml)}, auth=AUTH).json()
    assert body["feeds"][0]["new_url"] == "https://example.com/plain.xml"
    assert body["rewritten"] == 1


def test_transform_rejects_entities_and_needs_admin(client):
    evil = b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><opml><body/></opml>'
    assert client.post("/opml/transform", files={"file": ("a.opml", evil)}, auth=AUTH).status_code == 400
    assert client.post("/opml/transform", files={"file": ("a.opml", OPML)}).status_code != 200


def test_normalize_feed_url():
    from web.routes.opml import normalize_feed_url

    assert normalize_feed_url("HTTP://www.Example.com:80/a/") == normalize_feed_url("https://example.com/a")
    assert normalize_feed_url("https://example.com/a?k=1") != normalize_feed_url("https://example.com/a?k=2")
