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

from . import shadow, shadow_protections

DEADLINE = 15.0


def _infer(result: DetectionResult) -> tuple[list[AdSpan], dict[str, Any]]:
    model = os.getenv("ADNIHILATOR_SHADOW_MODEL", shadow.MODEL)
    if model.split("/")[-1] != shadow.MODEL:
        raise ValueError("Unexpected review model")
    response = shadow._request(model, shadow.transcript_rows(result), timeout=DEADLINE)
    if response.model.split("/")[-1] != shadow.MODEL:
        raise ValueError("Unexpected response model")
    review = shadow.Review.model_validate_json(completed_openai_text(response))
    proposals = shadow._proposals(result, review)
    cuts = shadow_protections.conservative_cuts(result, proposals)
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
    return final, {
        "model": shadow.MODEL,
        "protection_version": shadow_protections.VERSION,
        "ranges": review.model_dump()["ads"],
        "usage": shadow._usage(response),
    }


def _bounded(result: DetectionResult) -> tuple[list[AdSpan], dict[str, Any]]:
    # HTTP read timeouts alone cannot bound a streaming or stalled proxy. A late
    # result owns the slot until it exits and can never publish or change the job.
    if not shadow._SLOT.acquire(blocking=False):
        raise BlockingIOError("Review busy")
    future: Future[tuple[list[AdSpan], dict[str, Any]]] = Future()

    def run() -> None:
        try:
            future.set_result(_infer(result))
        except Exception as exc:  # noqa: BLE001 - isolate proxy and parsing failures
            future.set_exception(exc.with_traceback(None))
        finally:
            shadow._SLOT.release()

    try:
        Thread(target=run, name="sonnet-review", daemon=True).start()
    except Exception:
        shadow._SLOT.release()
        raise
    return future.result(timeout=DEADLINE)


def select_cuts(
    segments: list[TranscriptSegment], duration: float, baseline: list[AdSpan], vetoes: list[AdSpan]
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
            model_info={"review_vetoes": [[v.start, v.end] for v in vetoes]},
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
