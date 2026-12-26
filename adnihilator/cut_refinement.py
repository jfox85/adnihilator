"""Conservative transcript checks on reviewed parallel cuts."""

import re
from collections import defaultdict
from difflib import SequenceMatcher

from .models import AdSpan, TranscriptSegment
from .splice import DEFAULT_MIN_CONFIDENCE

_RETURN = re.compile(
    r"^(?:hello(?:,? everyone)?[,]? and welcome to\b|"
    r"(?:.{1,40}, )?before we get to our (?:review|discussion|interview)\b|"
    r"all right,? (?:guys|folks),? (?:we're|time to)\b|"
    r"many,? (?:many )?thanks (?:uh )?to (?!our sponsor)|"
    r"(?:and )?(?:now )?back to (?:our|the) (?:show|episode|interview)\b)",
    re.IGNORECASE,
)
_SPONSOR = re.compile(r"brought to you by|sponsored by|our (?:next )?sponsor", re.IGNORECASE)
_OFFER = re.compile(
    r"promo code|terms apply|monthly bill credits|\bsee .{1,40}\.com (?:slash|for)|"
    r"\b\d+% off\b|free trial|use code|discount code",
    re.IGNORECASE,
)
_BREAK = re.compile(
    r"\b(?:back to|welcome back|we're back|after this|take a break)\b", re.IGNORECASE
)
_TAGS = {"repeated_copy", "continuous_read", "editorial_return", "anchored_intro", "sponsor_return"}


def _trim_return(span: AdSpan, lines: list[TranscriptSegment]) -> AdSpan:
    last_pitch = boundary = None
    for line in lines:
        if line.end <= span.start or line.start >= span.end:
            continue
        text = line.text.strip()
        if _SPONSOR.search(text) or _OFFER.search(text):
            boundary = None  # another pitch after a possible return
            last_pitch = line.end
        elif (
            boundary is None
            and last_pitch is not None
            and line.start > span.start
            and -1 <= line.start - last_pitch <= 30
            and _RETURN.search(text)
        ):
            boundary = line.start
        elif ".com" in text.lower():
            last_pitch = line.end
    if boundary is None:
        return span
    return span.model_copy(update={"end": boundary, "sources": [*span.sources, "editorial_return"]})


def _blocked(start: float, end: float, vetoes: list[AdSpan]) -> bool:
    return any(s.start < end and start < s.end for s in vetoes)


def _tokens(line: TranscriptSegment) -> list[str]:
    if not 0 < line.end - line.start <= 20 or len(line.text) > 600:
        return []
    return re.findall(r"\w+", line.text.lower())


def _repeat_spans(
    spans: list[AdSpan], lines: list[TranscriptSegment], vetoes: list[AdSpan]
) -> list[AdSpan]:
    """Align contiguous sentences to one trusted seed, never to a recovered copy."""
    words = [_tokens(line) for line in lines]
    index = defaultdict(list)
    for span in spans:
        if span.confidence < 0.8 or "continuous_read" in span.sources:
            continue
        for i, line in enumerate(lines):
            if line.start >= span.start and line.end <= span.end and len(words[i]) >= 6:
                index[tuple(words[i][:3])].append((span, i))

    found = []
    j = 0
    while j < len(lines):
        best = None
        for seed, i in index.get(tuple(words[j][:3]), [])[:16]:
            if abs(lines[i].start - lines[j].start) < 30:
                continue
            long_matches = 0
            offer = False
            for k in range(min(60, len(lines) - i, len(lines) - j)):
                source, target = lines[i + k], lines[j + k]
                a, b = words[i + k], words[j + k]
                if (
                    not a
                    or not b
                    or source.end > seed.end
                    or target.end - lines[j].start > 150
                    or _blocked(target.start, target.end, spans + vetoes)
                    or _BREAK.search(target.text)
                    or _RETURN.search(target.text.strip())
                    or _SPONSOR.search(target.text)
                ):
                    break
                if k and (
                    not -0.5 <= target.start - lines[j + k - 1].end <= 4
                    or not -0.5 <= source.start - lines[i + k - 1].end <= 4
                ):
                    break
                ratio = SequenceMatcher(None, a, b).ratio()
                if ratio < 0.8 or (not k and ratio < 0.9):
                    break
                long_matches += min(len(a), len(b)) >= 9
                if _OFFER.search(source.text) and _OFFER.search(target.text):
                    offer = True
                if (
                    k >= 2
                    and long_matches >= 2
                    and offer
                    and ratio >= 0.9
                    and len(b) <= len(a) + 1
                    and target.end - lines[j].start >= 10
                    and (best is None or k > best[0])
                ):
                    best = (k, seed)
        if best is None:
            j += 1
            continue
        k, seed = best
        start, end = lines[j].start, lines[j + k].end
        if not _blocked(start, end, spans + vetoes + found):
            found.append(
                AdSpan(
                    start=start,
                    end=end,
                    confidence=min(seed.confidence, 0.9),
                    reason="Repeated approved commercial with matching local offer",
                    sources=["repeated_copy"],
                    ad_type=seed.ad_type,
                )
            )
        j += k + 1
    return found


_INTRO = re.compile(r"\b(?:brought to you by|sponsored by) ([\w -]{5,60})[.!]?$", re.IGNORECASE)
_BENEFIT = re.compile(
    r"\b(?:no extra cost|customers|five.star reviews|sign up|free trial)\b", re.IGNORECASE
)


def _continuous_read(left: AdSpan, right: AdSpan, lines: list[TranscriptSegment]) -> bool:
    """Require spaced brand mentions and sales copy inside a split host read."""
    if (
        min(left.confidence, right.confidence) < 0.6
        or not 0 < right.start - left.end <= 150
        or not 120 <= right.end - left.start <= 240
        or _TAGS.intersection(left.sources)
    ):
        return False
    block = [line for line in lines if left.start <= line.start < right.end]
    for pos, line in enumerate(block):
        if line.start >= left.end:
            break
        match = _INTRO.search(line.text.strip())
        if not match or not _tokens(line):
            continue
        name = re.findall(r"\w+", match[1].lower())
        domain = "".join(name)
        if not 2 <= len(name) <= 5 or len(domain) < 6:
            return False
        last_brand = cursor = line.end
        mentions = []
        benefits = 0
        for part in block[pos + 1 :]:
            text = part.text.strip()
            tokens = _tokens(part)
            if (
                not tokens
                or not -1 <= part.start - cursor <= 5
                or part.start - last_brand > 55
                or _BREAK.search(text)
                or _RETURN.search(text)
                or _SPONSOR.search(text)
            ):
                return False
            cursor = part.end
            if (
                part.start >= right.start
                and part.end <= right.end
                and domain in re.findall(r"\b(\w+)\.com\b", text.lower())
                and re.search(r"\b(?:save|discount|off|code)\b", text, re.IGNORECASE)
            ):
                return benefits >= 2 and len(mentions) >= 3 and mentions[-1] - mentions[0] >= 40
            if left.end <= part.start < right.start and _BENEFIT.search(text):
                benefits += 1
            if any(tokens[i : i + len(name)] == name for i in range(len(tokens))):
                if left.end <= part.start < right.start:
                    mentions.append(part.start)
                last_brand = part.end
        return False
    return False


def refine_cuts(
    spans: list[AdSpan], segments: list[TranscriptSegment], *, vetoes: list[AdSpan] | None = None
) -> list[AdSpan]:
    """Refine once, leaving rejected regions and subthreshold decisions untouched."""
    if not spans or any(_TAGS.intersection(s.sources) for s in spans):
        return spans
    lines = sorted(segments, key=lambda line: line.start)
    blocked = list(vetoes or [])
    approved = []
    for span in sorted(spans, key=lambda s: s.start):
        if span.confidence < DEFAULT_MIN_CONFIDENCE or weak_keyword_cut(span):
            blocked.append(span)
            continue
        trimmed = _trim_return(span, lines)
        if trimmed.end < span.end:
            blocked.append(span.model_copy(update={"start": trimmed.end}))
        if (
            approved
            and not _blocked(approved[-1].end, trimmed.start, blocked)
            and _continuous_read(approved[-1], trimmed, lines)
        ):
            first = approved.pop()
            trimmed = first.model_copy(
                update={
                    "end": trimmed.end,
                    "confidence": min(first.confidence, trimmed.confidence),
                    "sources": list(
                        dict.fromkeys([*first.sources, *trimmed.sources, "continuous_read"])
                    ),
                    "reason": "Continuous sponsor read through matching offer",
                }
            )
        approved.append(trimmed)
    kept = [s for s in spans if s.confidence < DEFAULT_MIN_CONFIDENCE]
    repeats = _repeat_spans(approved, lines, blocked)
    initial = sorted(kept + approved + repeats, key=lambda s: s.start)
    return refine_boundaries(initial, lines, vetoes=blocked)


# Version 2 runs after the original repeat/read pass, including in offline
# replay. Never let a newly expanded cut seed another deletion.
_HOST_INTRO = re.compile(
    r"^(?:(?:this|our|today's) (?:show|podcast|episode)(?: of [\w '’-]{1,60})?"
    r"(?: today)?(?: is)? )?(?:brought to you by|sponsored by) "
    r"([a-z]+(?: [a-z]+){0,2})[.!]?$",
    re.I,
)
_CTA = re.compile(r"\b(?:discover more|learn more|visit|go to|try|sign up|get started)\b", re.I)
_FEATURE = re.compile(
    r"^(?:now for )?(today['’]s [\w -]{2,40}?) (?:is |was )?brought to you by (\w+)",
    re.I,
)
_HOST_RESUMES = re.compile(
    r"^(?:(?:so |well, )?let's get to (?:it|spoilers|our (?:review|interview))\b|"
    r"(?:we're|we are) (?:going to|gonna) start by talking about\b|"
    r"(?:do )?you want to hear (?:a |another )?(?:funny )?story\b)",
    re.I,
)


def _recover_intro(span: AdSpan, lines: list[TranscriptSegment], blocked: list[AdSpan]) -> AdSpan:
    """Recover a clipped read only with matching intro, repeated brand and closing CTA."""
    if (
        span.confidence < 0.9
        or "gemini" not in span.sources
        or span.end - span.start > 120
        or _TAGS.intersection(span.sources)
    ):
        return span
    block = [s for s in lines if span.end - 225 <= s.start < span.end]
    for i in reversed(range(len(block))):
        intro = block[i]
        match = _HOST_INTRO.fullmatch(intro.text.strip())
        if not match:
            continue
        if (
            not 15 <= span.start - intro.start <= 155
            or _blocked(intro.start, span.start, blocked)
            or (i and block[i - 1].end > intro.start)
        ):
            return span
        brand = match[1].lower()
        domain = brand.replace(" ", "")
        if len(domain) < 6 or not _tokens(intro):
            return span
        name = re.compile(rf"\b(?:{re.escape(brand)}|{domain})\b", re.I)
        url = re.compile(rf"\b{domain}(?:\.com| dot com)\b", re.I)
        mentions = 0
        closing_offer = False
        cursor = intro.end
        for line in block[i + 1 :]:
            text = line.text.strip()
            if (
                not _tokens(line)
                or not -0.5 <= line.start - cursor <= 2
                or _BREAK.search(text)
                or _RETURN.search(text)
                or _HOST_RESUMES.match(text)
                or _SPONSOR.search(text)
            ):
                return span
            cursor = line.end
            if line.end <= span.start and name.search(text):
                mentions += 1
            if (
                max(span.start, span.end - 30) <= line.start
                and line.end <= span.end
                and url.search(text)
                and (_CTA.search(text) or _OFFER.search(text))
            ):
                closing_offer = True
        if mentions >= 2 and closing_offer:
            return span.model_copy(
                update={"start": intro.start, "sources": [*span.sources, "anchored_intro"]}
            )
        break
    return span


def _protect_discussion(span: AdSpan, lines: list[TranscriptSegment]) -> list[AdSpan]:
    """Protect host returns and commentary between matching sponsor credits."""
    block = [s for s in lines if s.end > span.start and s.start < span.end]
    credits = [(i, m) for i, s in enumerate(block) if (m := _FEATURE.match(s.text.strip()))]
    if len(credits) == 2:
        (first, opening), (last, closing) = credits
        if opening[1].lower() == closing[1].lower() and opening[2].lower() == closing[2].lower():
            for line in block[first + 1 : last]:
                if (
                    re.match(
                        r"^(?:I (?:think|thought|asked)|we (?:talked|discussed))\b",
                        line.text.strip(),
                        re.I,
                    )
                    and span.start < line.start <= block[last].start - 10
                ):
                    return [
                        span.model_copy(
                            update={
                                "end": line.start,
                                "sources": [*span.sources, "editorial_return"],
                            }
                        ),
                        span.model_copy(
                            update={
                                "start": block[last].start,
                                "sources": [*span.sources, "sponsor_return"],
                            }
                        ),
                    ]
    # A host returning after a close is stronger evidence than a model's
    # estimated end. Don't strand a subsequent pitch in the same window.
    close = None
    boundary = None
    for line in block:
        text = line.text.strip()
        if _SPONSOR.search(text) or _OFFER.search(text) or ".com" in text.lower():
            close = line.end
            boundary = None
        elif close is not None and boundary is None and 0 <= line.start - close <= 10:
            if _HOST_RESUMES.match(text) and line.start > span.start:
                boundary = line.start
    if boundary is not None:
        return [
            span.model_copy(
                update={"end": boundary, "sources": [*span.sources, "editorial_return"]}
            )
        ]
    return [span]


def weak_keyword_cut(span: AdSpan) -> bool:
    """Identify marginal keyword-only cuts that would otherwise reach the splicer."""
    return span.sources == ["keywords"] and DEFAULT_MIN_CONFIDENCE <= span.confidence < 0.4


def refine_boundaries(
    spans: list[AdSpan], segments: list[TranscriptSegment], *, vetoes: list[AdSpan] | None = None
) -> list[AdSpan]:
    """Apply the second-pass protections to previously reviewed parallel decisions."""
    lines = sorted(segments, key=lambda s: s.start)
    blocked = [*spans, *(vetoes or [])]
    result = []
    for span in spans:
        if span.confidence < DEFAULT_MIN_CONFIDENCE:
            result.append(span)
            continue
        if weak_keyword_cut(span):
            continue
        # A release date and viewing platforms alone are editorial information.
        if span.sources == ["gemini"] and span.end - span.start <= 12:
            text = " ".join(s.text for s in lines if s.start < span.end and s.end > span.start)
            if (
                re.search(r"\bavailable\b.{1,120}\bvideo on demand\b", text, re.I)
                and not (_OFFER.search(text) or _SPONSOR.search(text) or _CTA.search(text))
            ):
                continue
        span = _recover_intro(span, lines, blocked)
        result.extend(_protect_discussion(span, lines))
    return result
