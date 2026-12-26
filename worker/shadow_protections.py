"""Experimental Sonnet boundary rules for post-publication comparisons only."""

import re

from adnihilator.cut_refinement import refine_cuts
from adnihilator.models import AdSpan, DetectionResult, TranscriptSegment
from adnihilator.splice import plan_cuts

VERSION = 1
Plan = list[tuple[float, float]]
APPEAL = re.compile(
    r"\b(?:club|memberships?|our members|patreon|ad.free versions?|listener survey|support us)\b",
    re.IGNORECASE,
)
PRICE = re.compile(
    r"\b(?:\d+% off|(?:\d+|ten|five) (?:bucks|dollars) (?:per|a) (?:month|year)|coupon code|ad.free versions?|free trial|weeks? free)\b|\$\d+",
    re.IGNORECASE,
)
SURVEY = re.compile(r"\bsurvey\b", re.IGNORECASE)


RETURN = re.compile(
    r"\b(?:back to (?:the|our) (?:show|episode|conversation|interview|program)|resume (?:our|the) (?:conversation|interview))\b",
    re.IGNORECASE,
)
RESTART = re.compile(
    r"\b(?:okay|ok|all right|alright|hey)[,!.]? (?:so |everyone|you|folks|listeners)",
    re.IGNORECASE,
)
URL = re.compile(r"\b([a-z0-9-]+(?:\.| dot )(?:com|net|org|io|co|ai))\b", re.IGNORECASE)


def _trim(cuts: Plan, result: DetectionResult) -> Plan:
    """Preserve mixed opening lines and commentary after a return or repeated URL."""
    output = []
    for start, end in cuts:
        rows = [s for s in result.segments if s.start >= start and s.end <= end]
        if not rows:
            continue
        first = rows[0]
        if first.end - first.start >= 8 and RESTART.search(first.text, len(first.text) // 6):
            start = first.end
        for i, s in enumerate(rows):
            if s.end < end - 25:
                continue
            if RETURN.search(s.text):
                end = s.start
                break
            if (
                i
                and (domains := URL.findall(s.text.lower()))
                and len(s.text.split()) <= 10
                and set(domains).intersection(URL.findall(rows[i - 1].text.lower()))
            ):
                end = s.end
                break
        if end - start >= 5:
            output.append((start, end))
    return output


def _union(plan: Plan) -> Plan:
    """Return nonoverlapping windows with gaps preserved."""
    merged = []
    for start, end in sorted(plan):
        if merged and start <= merged[-1][1]:
            start, prev = merged.pop()
            end = max(end, prev)
        merged.append((start, end))
    return merged


def _offers(block: list[TranscriptSegment], end: float) -> Plan:
    """Keep complete lines around explicit offers, starting at the first offer in each group."""
    anchors = [line for line in block if PRICE.search(line.text) and not SURVEY.search(line.text)]
    if not anchors:
        return []
    cuts: Plan = []
    first = None
    last = 0.0
    for line in block:
        if SURVEY.search(line.text):
            break
        nearby = line.end <= end and any(
            a.start - 10 <= line.start and line.end <= a.end + 10 for a in anchors
        )
        if first is not None and (not nearby or line.start - last > 1):
            if last - first >= 5:
                cuts.append((first, last))
            first = None
        if nearby:
            if first is None and PRICE.search(line.text):
                first = line.start
            last = line.end
    if first is not None and last - first >= 5:
        cuts.append((first, last))
    return cuts


def conservative_cuts(result: DetectionResult, proposals: list[AdSpan]) -> list[list[float]]:
    """Refine independent proposals on the original timeline without changing production spans."""
    lines = result.segments
    vetoes = [
        AdSpan(start=a, end=b, confidence=0, reason="veto")
        for a, b in result.model_info.get("review_vetoes", [])
    ]
    normal = []
    cuts: Plan = []
    for span in refine_cuts(proposals, lines, vetoes=vetoes):
        block = [line for line in lines if span.start <= line.start < span.end]
        if any(APPEAL.search(line.text) for line in block):
            # Offer boundaries deliberately skip splice padding into surrounding discussion.
            cuts.extend(_offers(block, span.end))
        else:
            normal.append(span)
    cuts.extend((s.start, s.end) for s in plan_cuts(normal, result.duration, lines))
    return [[a, b] for a, b in _trim(_union(cuts), result)]
