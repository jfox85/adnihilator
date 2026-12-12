"""Measure missed ads and lost show content on reviewed transcript excerpts."""

import argparse
import hashlib
import json
from pathlib import Path

from adnihilator.cut_refinement import refine_cuts
from adnihilator.models import DetectionResult
from adnihilator.splice import _snap_span_to_transcript

Interval = tuple[float, float]


def covered_seconds(window: Interval, cuts: list[Interval]) -> float:
    """Count the union of cuts inside a reviewed interval."""
    cursor, stop = window
    total = 0.0
    for start, end in sorted(cuts):
        total += max(0.0, min(stop, end) - max(cursor, start))
        cursor = max(cursor, end)
    return total


def score(path: Path, case: dict, *, refine: bool = False) -> None:
    """Replay the default splice threshold and snapping on the original timeline."""
    data = json.loads(path.read_text())
    digest = hashlib.sha256(json.dumps(data["segments"], sort_keys=True).encode()).hexdigest()
    if digest != case["segments_sha256"]:
        raise ValueError(f"Transcript changed for {path}. Recheck labels before scoring.")

    result = DetectionResult.model_validate(data)
    cuts = []
    spans = refine_cuts(result.ad_spans, result.segments) if refine else result.ad_spans
    for span in spans:
        if span.confidence >= 0.35:
            snapped = _snap_span_to_transcript(span, result.segments, result.duration)
            cuts.append((snapped.start, snapped.end))

    print(case["title"])
    for action in ("remove", "keep"):
        total = error = 0.0
        for first, last in case[action]:
            start = result.segments[first].start
            end = result.segments[last].end
            length = end - start
            removed = covered_seconds((start, end), cuts)
            missed = length - removed if action == "remove" else removed
            total += length
            error += missed
            print(f"  {action:6} {start:7.1f}-{end:7.1f}  error {missed:6.1f}s")
        metric = "ad left" if action == "remove" else "show lost"
        print(f"  {metric}: {error:.1f}s of {total:.1f}s")


def main() -> None:
    """Score saved detection results from the specified artifact root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("reviewed_cuts.json"),
                        help="Private JSON labels with artifact path, title, segments_sha256 and inclusive remove/keep index pairs")
    parser.add_argument("--refine", action="store_true", help="Replay refinement on pre-change parallel results")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    for case in cases:
        score(args.artifacts / case["artifact"], case, refine=args.refine)


if __name__ == "__main__":
    main()
