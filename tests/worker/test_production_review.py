"""Production routing must keep transcripts, rendering and completion aligned."""

import json
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from adnihilator.models import AdSpan, TranscriptSegment
from adnihilator.splice import plan_cuts
from tests.test_provider_completion_safety import openai_response
from tests.worker.test_authoritative_transcripts import (
    job,
    pipeline,
    worker,  # noqa: F401
)
from tests.worker.test_shadow import reply
from worker import production_review, shadow
from worker.daemon import WorkerDaemon


@pytest.fixture(autouse=True)
def review_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a synthetic local proxy and a fresh single review slot."""
    monkeypatch.setenv("ADNIHILATOR_PRODUCTION_REVIEW", "sonnet")
    monkeypatch.setenv("ADNIHILATOR_SHADOW_MODE", "all")
    monkeypatch.setenv("CLIPROXYAPI_API_KEY", "fixture")
    monkeypatch.delenv("ADNIHILATOR_SHADOW_MODEL", raising=False)
    monkeypatch.setattr(shadow, "_SLOT", threading.BoundedSemaphore(1))


def lines() -> list[TranscriptSegment]:
    """Keep gaps so a second snap would move both boundaries."""
    return [
        TranscriptSegment(index=i, start=i * 12, end=i * 12 + 10, text=text)
        for i, text in enumerate(["Welcome", "A message", "More content"])
    ]


class TestProductionReview:
    """Verify no accidental second request, stale decision or additional padding."""

    @pytest.mark.parametrize("route", ["whisper", "parakeet", "external"])
    def test_publication(self, worker: WorkerDaemon, tmp_path: Path, route: str) -> None:  # noqa: F811
        """The exact chosen intervals feed all outputs and bypass unrelated sources."""
        worker.artifacts_dir = tmp_path / "artifacts"
        with (
            openai_response('{"ads":[]}') as sdk,
            patch("openai.OpenAI", return_value=sdk),
            pipeline(worker, route, lines()) as splice,
            patch.object(worker, "_persist_transcript") as persist,
            patch("worker.shadow.schedule") as schedule,
            patch("httpx.post", return_value=reply('{"ads":[{"first":1,"last":1}]}')) as post,
        ):
            worker.process_job(job(route))
        schedule.assert_not_called()
        kwargs = worker.api_client.complete.call_args.kwargs
        artifact = json.loads(Path(kwargs["detection_result_path"]).read_text())
        if route == "external":
            post.assert_not_called()
            assert "production_review" not in artifact["model_info"]
            return
        post.assert_called_once()
        spans = splice.call_args.args[2]
        assert len(spans) == 1 and spans == persist.call_args.args[4]
        assert [(s.start, s.end) for s in plan_cuts(spans, 120, lines())] == [(11.85, 22.15)]
        assert kwargs["keep_segments"] == [(0, 11.85), (22.15, 120)]
        assert kwargs["detection_source"] == "sonnet"
        assert artifact["ad_spans"] == [spans[0].model_dump()]
        assert artifact["model_info"]["production_review"]["status"] == "applied"

    @pytest.mark.parametrize(
        "payload", ["{}", '{"ads":[{"first":0,"last":4}]}', '{"ads":[{"first":0,"last":2}]}']
    )
    def test_fallback(self, payload: str) -> None:
        """Malformed, out-of-bounds and excessive proposals retain the original detector."""
        base = [AdSpan(start=5, end=9, confidence=1, reason="baseline")]
        with patch("httpx.post", return_value=reply(payload)):
            cuts, info = production_review.select_cuts(lines(), 60, base, [])
        assert cuts is base and info["status"] == "fallback"

    def test_no_ads(self) -> None:
        """A valid negative decision can protect against a false positive."""
        base = [AdSpan(start=5, end=9, confidence=1, reason="baseline")]
        with patch("httpx.post", return_value=reply('{"ads":[]}')):
            cuts, info = production_review.select_cuts(lines(), 120, base, [])
        assert cuts == [] and info["status"] == "applied" and info["baseline"]

    def test_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Late completions cannot change a decision or create a backlog."""
        hold = threading.Event()
        monkeypatch.setattr(production_review, "DEADLINE", 0.05)

        def stall(*args: object, **kwargs: object) -> None:
            hold.wait(3)
            raise RuntimeError("untrusted provider message")

        with patch("worker.shadow._request", side_effect=stall) as request:
            try:
                _, info = production_review.select_cuts(lines(), 120, [], [])
                assert info["error"] == "TimeoutError"
                _, second = production_review.select_cuts(lines(), 120, [], [])
                assert second["error"] == "BlockingIOError"
                request.assert_called_once()
            finally:
                hold.set()
                assert shadow._SLOT.acquire(timeout=2)
                shadow._SLOT.release()

    @pytest.mark.parametrize("enabled", [True, False])
    def test_proxy_failure_or_rollback(
        self,
        worker: WorkerDaemon,  # noqa: F811
        monkeypatch: pytest.MonkeyPatch,
        enabled: bool,
    ) -> None:
        """Keep a real baseline ad decision when rolled back or missing the local key."""
        monkeypatch.delenv("CLIPROXYAPI_API_KEY")
        if not enabled:
            monkeypatch.delenv("ADNIHILATOR_PRODUCTION_REVIEW")
        from tests.worker.test_authoritative_transcripts import transcript

        decision = '{"ads":[{"start_line":0,"end_line":0,"confidence":0.95}]}'
        with (
            openai_response(decision) as sdk,
            patch("openai.OpenAI", return_value=sdk),
            pipeline(worker, "whisper", transcript()),
            patch("httpx.post") as post,
            patch.object(
                production_review, "select_cuts", wraps=production_review.select_cuts
            ) as select,
        ):
            worker.process_job(job())
        post.assert_not_called()
        assert select.call_count == int(enabled)
        completion = worker.api_client.complete.call_args.kwargs
        assert completion["ads_removed"] == 40 and completion["detection_source"] != "sonnet"
