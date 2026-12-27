"""Bounded full-transcript decisions for original-audio worker jobs."""

import math
import os
import time
from concurrent.futures import Future
from threading import Thread
from typing import Any

from adnihilator.models import AdSpan, DetectionResult, TranscriptSegment
from adnihilator.provider_responses import completed_openai_text
from adnihilator.splice import FINAL_REVIEW_SOURCE

from . import shadow

DEADLINE = 15.0


def _infer(result: DetectionResult, primary: dict[str, Any]) -> tuple[list[AdSpan], dict[str, Any]]:
    model = os.getenv("ADNIHILATOR_SHADOW_MODEL", shadow.MODEL)
    if model.split("/")[-1] != shadow.MODEL:
        raise ValueError("Unexpected review model")
    deadline = time.monotonic() + DEADLINE
    offers = result.model_info.get("sponsor_hints", [])
    rows = shadow.transcript_rows(result)
    response = shadow._request(model, rows, timeout=DEADLINE)
    if response.model.split("/")[-1] != shadow.MODEL:
        raise ValueError("Unexpected response model")
    review = shadow.Review.model_validate_json(completed_openai_text(response))
    proposals = shadow._proposals(result, review)
    info = {
        "model": shadow.MODEL,
        "ranges": review.model_dump()["ads"],
        "usage": shadow._usage(response),
    }
    shadow._protect(
        info, result, proposals, offers, model=model, deadline=deadline, primary=primary
    )
    return _validated(result, info)


def _validated(
    result: DetectionResult, info: dict[str, Any]
) -> tuple[list[AdSpan], dict[str, Any]]:
    cuts = info.pop("conservative")
    final = []
    previous = 0.0
    for start, end in cuts:
        if not previous <= start < end <= result.duration or end - start > 600:
            raise ValueError("Unsafe review interval")
        final.append(
            AdSpan(
                start=start,
                end=end,
                confidence=1,
                reason="Protected transcript review",
                sources=[FINAL_REVIEW_SOURCE],
            )
        )
        previous = end
    if sum(span.end - span.start for span in final) > result.duration / 3:
        raise ValueError("Excessive total cut time")
    return final, info


def _bounded(result: DetectionResult) -> tuple[list[AdSpan], dict[str, Any]]:
    # HTTP read timeouts alone cannot bound a streaming or stalled proxy. A late
    # result owns the slot until it exits and can never publish or change the job.
    slot = shadow._SLOT
    if not slot.acquire(blocking=False):
        raise BlockingIOError("Review busy")
    future: Future[tuple[list[AdSpan], dict[str, Any]]] = Future()

    primary: dict[str, Any] = {}

    def run() -> None:
        try:
            future.set_result(_infer(result, primary))
        except Exception as exc:  # noqa: BLE001 - isolate proxy and parsing failures
            future.set_exception(exc.with_traceback(None))
        finally:
            slot.release()

    try:
        Thread(target=run, name="sonnet-review", daemon=True).start()
    except Exception:
        slot.release()
        raise
    try:
        return future.result(timeout=DEADLINE)
    except TimeoutError:
        if not primary:
            raise
        return _validated(result, primary)


def select_cuts(
    segments: list[TranscriptSegment],
    duration: float,
    baseline: list[AdSpan],
    vetoes: list[AdSpan],
    *,
    offers: list[dict] | None = None,
) -> tuple[list[AdSpan], dict[str, Any]]:
    """Apply the tested policy once, retaining original decisions on any review failure."""
    start = time.monotonic()
    try:
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid duration")
        result = DetectionResult(
            audio_path="",
            duration=duration,
            segments=segments,
            candidates=[],
            ad_spans=baseline,
            model_info={
                "review_vetoes": [[v.start, v.end] for v in vetoes],
                "sponsor_hints": offers or [],
            },
        )
        chosen, info = _bounded(result)
        info.update(status="applied", baseline=shadow._intervals(result, baseline))
    except Exception as exc:  # noqa: BLE001 - never discard the completed baseline on failure
        chosen = baseline
        info = {"status": "fallback", "error": type(exc).__name__}
    info["elapsed_s"] = round(time.monotonic() - start, 2)
    print(
        f"  Sonnet review: {info['status']} {info.get('error', '')} in {info['elapsed_s']}s, {len(chosen)} spans"
    )
    return chosen, info
