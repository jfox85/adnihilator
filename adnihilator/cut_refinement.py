"""Deterministic checks on reviewed parallel cuts, on the original timeline."""

import re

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


def refine_cuts(spans: list[AdSpan], segments: list[TranscriptSegment]) -> list[AdSpan]:
    """Trim overshoots where a pitch is followed by a clear host return."""
    lines = sorted(segments, key=lambda line: line.start)
    return [_trim_return(span, lines) for span in spans]
