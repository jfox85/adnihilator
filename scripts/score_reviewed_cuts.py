"""Measure missed ads and lost show content on reviewed transcript excerpts."""

import argparse
import hashlib
import json
from pathlib import Path

from adnihilator.cut_refinement import refine_boundaries, refine_cuts
from adnihilator.models import AdSpan, DetectionResult
from adnihilator.splice import plan_cuts

Interval = tuple[float, float]


def covered_seconds(window: Interval, cuts: list[Interval]) -> float:
    """Count the union of cuts inside a reviewed interval."""
    cursor, stop = window
    total = 0.0
    for start, end in sorted(cuts):
        total += max(0.0, min(stop, end) - max(cursor, start))
        cursor = max(cursor, end)
    return total


def added_intervals(cuts: list[Interval], excluded: list[Interval]) -> list[Interval]:
    """Subtract existing cuts and/or labeled intervals without double counting."""
    result = []
    cursor = 0.0
    for start, end in sorted(cuts):
        cursor = max(cursor, start)
        for left, right in sorted(excluded):
            if left >= end:
                break
            if cursor < left:
                result.append((cursor, left))
            cursor = max(cursor, right)
        if cursor < end:
            result.append((cursor, end))
        cursor = max(cursor, end)
    return result


def score(path: Path, case: dict, *, refine: bool = False) -> None:
    """Replay the default splice threshold and snapping on the original timeline."""
    data = json.loads(path.read_text())
    digest = hashlib.sha256(json.dumps(data["segments"], sort_keys=True).encode()).hexdigest()
    if digest != case["segments_sha256"]:
        raise ValueError(f"Transcript changed for {path}. Recheck labels before scoring.")

    result = DetectionResult.model_validate(data)

    def intervals(spans: list[AdSpan]) -> list[Interval]:
        return [(s.start, s.end) for s in plan_cuts(spans, result.duration, result.segments)]

    print(case["title"])
    cuts = intervals(result.ad_spans)
    if refine:
        version = result.model_info.get("cut_refinement", 0)
        if result.model_info.get("detection_source") != "parallel" or version not in (0, 1):
            raise ValueError("Expected a parallel artifact from before refinement v2")
        intervals_vetoed = result.model_info["review_vetoes"] if version else case["vetoes"]
        vetoes = [
            AdSpan(start=a, end=b, confidence=0, reason="review veto") for a, b in intervals_vetoed
        ]
        refine_step = refine_boundaries if version else refine_cuts
        spans = refine_step(result.ad_spans, result.segments, vetoes=vetoes)
        baseline, cuts = cuts, intervals(spans)
        ads = [(result.segments[a].start, result.segments[b].end) for a, b in case["remove"]]
        for s in spans:
            if s not in result.ad_spans:
                print(f"  {s.sources[-1]} {s.start:.2f}-{s.end:.2f}")
        print("  restored:", added_intervals(baseline, cuts))
        print("  new cuts:", added_intervals(cuts, baseline))
        unknown = added_intervals(cuts, baseline + ads)
        if unknown:
            raise ValueError(f"New cuts outside ad labels: {unknown}")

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
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(__file__).with_name("reviewed_cuts.json"),
        help="Private JSON labels with artifact path, title, segments_sha256 and inclusive remove/keep index pairs",
    )
    parser.add_argument(
        "--refine", action="store_true", help="Replay refinement on pre-change parallel results"
    )
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    for case in cases:
        score(args.artifacts / case["artifact"], case, refine=args.refine)


if __name__ == "__main__":
    main()
