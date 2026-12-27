"""Score cached full-transcript reviews against private local labels."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from adnihilator.ad_timestamps import extract_ad_timestamps, timestamp_spans
from adnihilator.cut_refinement import refine_boundaries
from adnihilator.models import AdSpan, DetectionResult
from adnihilator.splice import plan_cuts
from adnihilator.sponsors import extract_sponsors_with_patterns
from scripts.score_reviewed_cuts import Interval, added_intervals, covered_seconds
from worker.shadow import compare
from worker.sponsor_review import hints


def windows(result: DetectionResult, labels: list[list[int]]) -> list[Interval]:
    """Union labeled windows on the original transcript timeline."""
    intervals = []
    for first, last in sorted(labels):
        if not 0 <= first <= last < len(result.segments):
            raise ValueError("Invalid labels")
        start, end = result.segments[first].start, result.segments[last].end
        if intervals and start <= intervals[-1][1]:
            start, previous_end = intervals.pop()
            end = max(previous_end, end)
        intervals.append((start, end))
    return intervals


def metrics(cuts: list[Interval], ads: list[Interval], keep: list[Interval]) -> Counter:
    """Report off-label time separately. Exclude conflicting ASR edges."""
    ads, keep = added_intervals(ads, keep), added_intervals(keep, ads)
    return Counter(
        ad_s=sum(b - a for a, b in ads),
        removed_ad_s=sum(covered_seconds(w, cuts) for w in ads),
        lost_show_s=sum(covered_seconds(w, cuts) for w in keep),
        unclassified_s=sum(b - a for a, b in added_intervals(cuts, ads + keep)),
    )


def reviewed_windows(result: DetectionResult, case: dict, name: str) -> list[Interval]:
    """Include inclusive token ranges on lines with mixed editorial and ad speech."""
    spans = windows(result, case[name])
    for label, line, first, last in case.get("tokens", []):
        if label not in {"keep", "remove"} or not 0 <= line < len(result.segments):
            raise ValueError("Invalid token label")
        words = result.segments[line].words
        if not words or not 0 <= first <= last < len(words):
            raise ValueError("Invalid token range")
        if label == name:
            spans.append((words[first].start, words[last].end))
    return added_intervals(spans, [])


def timestamp_plan(result: DetectionResult, description: str | None) -> list[Interval] | None:
    """Mirror the worker's first tier, including its audio edit mismatch check."""
    if description is not None:
        spans = timestamp_spans(extract_ad_timestamps(description))
    elif result.model_info.get("detection_source") == "timestamps":
        spans = result.ad_spans
    else:
        return None
    if not spans:
        return None
    if max(s.end for s in spans) > result.duration:
        raise ValueError("Description timestamps exceed the audio duration")
    # Production skips transcription on this path. Never snap to the labeling transcript.
    cuts = plan_cuts(spans, result.duration, [])
    return added_intervals([(s.start, s.end) for s in cuts], [])


def score(result: DetectionResult, case: dict, record: dict, replay_v2: bool) -> dict:
    """Compare shadow with the saved splice or a local replay of refinement v2."""
    baseline = record["baseline"]
    if replay_v2 and not record.get("static") and result.model_info.get("cut_refinement") == 1:
        vetoes = [
            AdSpan(start=a, end=b, confidence=0, reason="veto")
            for a, b in result.model_info["review_vetoes"]
        ]
        spans = refine_boundaries(result.ad_spans, result.segments, vetoes=vetoes)
        baseline = [(c.start, c.end) for c in plan_cuts(spans, result.duration, result.segments)]
    ads, keep = (reviewed_windows(result, case, key) for key in ("remove", "keep"))
    return {
        "baseline": metrics(baseline, ads, keep),
        "shadow": metrics(record["shadow"], ads, keep),
        "conservative": metrics(record["conservative"], ads, keep),
        "conservative_only": added_intervals(record["conservative"], baseline),
        "baseline_only_vs_conservative": added_intervals(baseline, record["conservative"]),
        "shadow_only": added_intervals(record["shadow"], baseline),
        "baseline_only": added_intervals(baseline, record["shadow"]),
    }


def main() -> None:
    """Read cached comparisons by default. Explicit --run permits proxy inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Sidecar root (default sibling of artifacts)")
    parser.add_argument(
        "--run", action="store_true", help="Send uncached transcripts to local CLIProxyAPI"
    )
    parser.add_argument(
        "--replay-v2", action="store_true", help="Upgrade v1 baseline cuts for scoring"
    )
    parser.add_argument(
        "--descriptions", type=Path, help="Private JSON map from episode ID to description"
    )
    args = parser.parse_args()
    descriptions = json.loads(args.descriptions.read_text()) if args.descriptions else None
    output = args.output or args.artifacts.parent / "shadow"
    totals = {name: Counter() for name in ("baseline", "shadow", "conservative")}
    usage = Counter()
    failed = 0
    for case in json.loads(args.cases.read_text()):
        artifact = args.artifacts / case["artifact"]
        try:
            data = json.loads(artifact.read_bytes())
            digest = hashlib.sha256(
                json.dumps(data["segments"], sort_keys=True).encode()
            ).hexdigest()
            if case["segments_sha256"] != digest:
                raise ValueError("Transcript changed during comparison")
            result = DetectionResult.model_validate(data)
            description = (
                descriptions[artifact.stem] if args.descriptions else case.get("description")
            )
            static = timestamp_plan(result, description)
            if static is not None:
                record = {
                    "static": True,
                    "baseline": static,
                    "shadow": static,
                    "conservative": static,
                }
            else:
                record = compare(
                    artifact,
                    output / artifact.parent.name,
                    expected_digest=digest,
                    cached_only=not args.run or "fingerprint" in case,
                    pinned_fingerprint=case.get("fingerprint"),
                    offers=hints(extract_sponsors_with_patterns(description)) if description else None,
                )
                if record["status"] != "ok":
                    raise ValueError("Invalid review")
            for key in ("input_tokens", "output_tokens", "list_usd", "baseline_usd", "elapsed_s"):
                if record.get(key) is not None:
                    usage[key] += record[key]
                    usage[key + "_samples"] += 1
            scored = score(result, case, record, args.replay_v2)
            scored["source"] = "timestamps" if static is not None else "transcript"
            for name, counts in totals.items():
                counts.update(scored[name])
            print(json.dumps({"episode": artifact.stem, **scored}))
        except Exception as exc:  # noqa: BLE001 - isolate each episode and redact failures
            failed += 1
            print(json.dumps({"episode": artifact.stem, "error": type(exc).__name__}))
    for counts in totals.values():
        tp = counts["removed_ad_s"]
        removed = tp + counts["lost_show_s"]
        counts["precision"] = tp / removed if removed else None
        counts["recall"] = tp / counts["ad_s"] if counts["ad_s"] else None
    print(json.dumps({"failed": failed, "usage": usage, **totals}))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
