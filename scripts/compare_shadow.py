"""Score cached full-transcript reviews against private local labels."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from adnihilator.cut_refinement import refine_boundaries
from adnihilator.models import AdSpan, DetectionResult
from adnihilator.splice import plan_cuts
from scripts.score_reviewed_cuts import Interval, added_intervals, covered_seconds
from worker.shadow import compare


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


def score(result: DetectionResult, case: dict, record: dict, replay_v2: bool) -> dict:
    """Compare shadow with the saved splice or a local replay of refinement v2."""
    baseline = record["baseline"]
    if replay_v2 and result.model_info.get("cut_refinement") == 1:
        vetoes = [
            AdSpan(start=a, end=b, confidence=0, reason="veto")
            for a, b in result.model_info["review_vetoes"]
        ]
        spans = refine_boundaries(result.ad_spans, result.segments, vetoes=vetoes)
        baseline = [(c.start, c.end) for c in plan_cuts(spans, result.duration, result.segments)]
    ads, keep = windows(result, case["remove"]), windows(result, case["keep"])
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
    args = parser.parse_args()
    output = args.output or args.artifacts.parent / "shadow"
    totals = {name: Counter() for name in ("baseline", "shadow", "conservative")}
    usage = Counter()
    failed = 0
    for case in json.loads(args.cases.read_text()):
        artifact = args.artifacts / case["artifact"]
        try:
            record = compare(
                artifact,
                output / artifact.parent.name,
                expected_digest=case["segments_sha256"],
                cached_only=not args.run,
            )
            for key in ("input_tokens", "output_tokens", "list_usd", "baseline_usd", "elapsed_s"):
                if record.get(key) is not None:
                    usage[key] += record[key]
                    usage[key + "_samples"] += 1
            if record["status"] != "ok":
                raise ValueError("Invalid review")
            data = json.loads(artifact.read_bytes())
            digest = hashlib.sha256(
                json.dumps(data["segments"], sort_keys=True).encode()
            ).hexdigest()
            if record["segments_sha256"] != digest:
                raise ValueError("Transcript changed during comparison")
            result = DetectionResult.model_validate(data)
            scored = score(result, case, record, args.replay_v2)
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
