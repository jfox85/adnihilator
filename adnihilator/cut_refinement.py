"""Deterministic checks on reviewed parallel cuts, on the original timeline."""

import re
from collections import defaultdict
from difflib import SequenceMatcher

from .models import AdSpan, TranscriptSegment

_RETURN = re.compile(
    r"^(?:hello(?:,? everyone)?[,]? and welcome to\b|"
    r"(?:.{1,40}, )?before we get to our (?:review|discussion)\b|"
    r"all right,? (?:guys|folks),? (?:we're|time to)\b|"
    r"many,? (?:many )?thanks (?:uh )?to (?!our sponsor)|"
    r"(?:and )?(?:now )?back to (?:our|the) (?:show|episode|interview)\b)",
    re.I,
)
_PITCH = re.compile(r"brought to you by|sponsored by|\.com\b|terms apply|promo code", re.I)


def _trim_return(span: AdSpan, lines: list[TranscriptSegment]) -> AdSpan:
    last_pitch = None
    for line in lines:
        if not span.start <= line.start < span.end:
            continue
        if (last_pitch is not None and 0 <= line.start - last_pitch <= 30
                and _RETURN.search(line.text.strip()) and line.start > span.start):
            return span.model_copy(update={
                "end": line.start,
                "sources": [*span.sources, "editorial_return"],
            })
        if _PITCH.search(line.text):
            last_pitch = line.end
    return span


_OFFER = re.compile(
    r"promo code|terms apply|monthly bill credits|member fdic|"
    r"\bsee .{1,40}\.com (?:slash|for)|\b\d+% off\b|free trial", re.I,
)


def _repeat_spans(spans: list[AdSpan], lines: list[TranscriptSegment]) -> list[AdSpan]:
    """Align consecutive target sentences with an approved source in one episode."""
    words = [re.findall(r"\w+", line.text.lower()) for line in lines]
    # Index approved lines only. Never use a newly inferred copy as a seed.
    index = defaultdict(list)
    for n, span in enumerate(spans):
        if span.confidence < 0.35 or "repeated_copy" in span.sources:
            continue
        for i, line in enumerate(lines):
            if line.start >= span.start and line.end <= span.end and words[i]:
                for token in set(words[i]):
                    index[token].append((n, i))

    found = []
    run = []
    previous = None

    def finish() -> None:
        if len(run) < 3:
            return
        start, end = lines[run[0]].start, lines[run[-1]].end
        if not 10 <= end - start <= 150:
            return
        if sum(len(words[i]) >= 9 for i in run) < 2:
            return
        if not any(_OFFER.search(lines[i].text) for i in run):
            return
        found.append(AdSpan(start=start, end=end, confidence=0.9,
                            reason="Repeated approved commercial with local offer",
                            sources=["repeated_copy"], ad_type="dynamic_insertion"))

    for j, line in enumerate(lines):
        match = None
        if words[j] and not any(s.start < line.end and line.start < s.end for s in spans):
            # Look up rare words first and bound work on common filler.
            candidates = set()
            for token in sorted(set(words[j]), key=lambda t: (len(index.get(t, ())), t)):
                candidates.update(index.get(token, ()))
                if len(candidates) >= 32:
                    break
            for n, i in sorted(candidates):
                if previous and (n != previous[0] or i <= previous[1]):
                    continue
                if abs(lines[i].start - line.start) < 30 or len(words[j]) > 100:
                    continue
                if SequenceMatcher(None, words[i], words[j]).ratio() >= 0.78:
                    match = (n, i)
                    break
        if match is None or (run and line.start - lines[run[-1]].end > 30):
            finish()
            run = []
        if match:
            run.append(j)
        previous = match
    finish()
    return found


def refine_cuts(spans: list[AdSpan], segments: list[TranscriptSegment]) -> list[AdSpan]:
    """Protect host returns and recover repeated approved commercials."""
    lines = sorted(segments, key=lambda line: line.start)
    trimmed = [_trim_return(span, lines) for span in spans]
    return sorted(trimmed + _repeat_spans(trimmed, lines), key=lambda span: span.start)
