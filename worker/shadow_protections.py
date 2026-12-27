"""Shared Sonnet boundary rules for production and shadow comparisons."""

import re
from itertools import pairwise

from adnihilator.cut_refinement import refine_cuts
from adnihilator.models import AdSpan, DetectionResult, TranscriptSegment
from adnihilator.splice import plan_cuts

VERSION = 6
Plan = list[tuple[float, float]]
HOUSE = re.compile(
    r"\b(?:club|our members|patreon|ad.free versions?|listener survey|support us|"
    r"our (?:premium |paid )?(?:memberships?|subscriptions?)|(?:podcast|show) memberships?|"
    r"(?:member|subscriber)s?.only (?:episodes?|feed)|"
    r"ad.free (?:episodes?|podcast|feed))\b",
    re.IGNORECASE,
)
APPEAL = re.compile(rf"{HOUSE.pattern}|\bmemberships?\b", re.IGNORECASE)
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
DOMAIN = r"[a-z0-9-]+(?:\.| dot )(?:com|net|org|io|co|ai)"
URL = re.compile(rf"\b({DOMAIN})\b", re.IGNORECASE)
SPONSOR = re.compile(
    r"^(?:(?:this|our|today['’]s) (?:episode|podcast|show)(?: is)? )?"
    r"(?:brought to you by|sponsored by|our sponsor|support (?:for .+ )?comes from)\b",
    re.IGNORECASE,
)
CTA = re.compile(
    r"\b(?:visit|go to|check out|sign up|get started|learn more|use code|try|you can get)\b",
    re.IGNORECASE,
)
FREE_MEMBERSHIP = re.compile(
    r"\b(?:free to join|join for free|free membership|no cost to join)\b", re.IGNORECASE
)
CREDIT_TAIL = re.compile(
    r"\b(?:this|our|today['’]s) (?:episode|podcast|show) (?:is )?"
    r"(?:sponsored by|brought to you by) ([a-z0-9 -]+)[.!]?$",
    re.IGNORECASE,
)
APP_INTRO = re.compile(
    r"^(?:if not,? )?(?:you (?:need to|should|can) )?check out ([a-z0-9 -]+)[.!]?$",
    re.IGNORECASE,
)
SLASH = r"(?:\s*/\s*(?:slash\s+)?|\s+slash\s+)"
REFERRAL = re.compile(
    rf"\buse (?:my|our) link (?:at )?((?:[a-z0-9-]+ ){{0,3}}{DOMAIN}){SLASH}"
    r"([a-z0-9-]+(?: [a-z0-9-]+){0,3}?) to (?:get|save|take)\b",
    re.IGNORECASE,
)
# Require the named invitation and the host's path to identify the same product.
JOIN_LINK = re.compile(
    rf"^join ([a-z0-9-]+(?: [a-z0-9-]+){{0,3}}) with (?:my|our) link at "
    rf"((?:[a-z0-9-]+ ){{0,3}}{DOMAIN}){SLASH}\1 for ",
    re.IGNORECASE,
)
GUARANTEE = re.compile(
    r"^(?:the |your )?(?:annual |monthly )?membership (?:comes with|includes) "
    r"a \d+[- ]day (?:risk[- ]free|money[- ]back) guarantee"
    r"(?:,? so there['’]s no reason not to try it)?[.!]?$",
    re.IGNORECASE,
)
# With a named sponsor, the offer may precede the URL or follow its path.
CREDITED_LINK = re.compile(
    rf"\b(?:go to|visit|head to|at) ((?:[a-z0-9-]+ ){{0,3}}{DOMAIN}){SLASH}"
    r"([a-z0-9-]+(?: [a-z0-9-]+){0,3}?)(?= for | to | and get |[.!]?$)",
    re.IGNORECASE,
)
DISCOUNT = (
    r"(?:\$\d+|\d+(?:%| percent)|"
    r"(?:five|ten|fifteen|twenty|twenty[- ]five|thirty|forty|fifty) (?:dollars|percent)) off"
)
REFERRAL_COPY = re.compile(
    r"^(?:(?:so )?sign up\b|(?:it['’]s )?only through (?:my|our) link\b|"
    r"(?:but )?hurry,? (?:the )?(?:sale|offer) ends\b|"
    r"you can['’]t get this deal\b|that covers your membership fee\b)",
    re.IGNORECASE,
)
# Accept short, contiguous continuations of a closing URL, never a later isolated match.
OFFER_COPY = re.compile(
    r"^(?:(?:the |your )?(?:promo |offer |discount |coupon )code (?:is|for)|"
    r"(?:use|enter|apply) (?:the |our )?(?:promo |offer |discount |coupon )?code|"
    r"(?:(?:get|save|take) )?(?:up to )?\d+(?:%| percent) off|"
    r"(?:save|get|take) \$\d+ off|"
    r"(?:offer|promotion|discount|sale|deal) (?:expires|ends|valid|available)|"
    r"make sure to use our (?:url|link)|"
    r"(?:we )?thank(?:s| you)?\b.{0,60}\bfor (?:their support|supporting|sponsoring))\b",
    re.IGNORECASE,
)
LEGAL_COPY = re.compile(
    r"^(?:(?:terms|conditions|restrictions|exclusions)(?: and (?:conditions|limitations))? (?:apply|may apply)|"
    r"(?:these|those) statements? (?:have|has) not been evaluated|"
    r"this product is not intended to|see (?:site|website|store|offer page) for (?:details|terms)|"
    r".{0,30}cards are issued by|"
    r"visit (?:the )?website for (?:full )?terms|"
    r"(?:void where prohibited|results may vary|while supplies last|new customers only|"
    r"not valid with|limited time offer|subject to (?:terms|availability|approval)))\b",
    re.IGNORECASE,
)
REPEAT = re.compile(
    r"^(?:again|one more time|that['’]s|visit|go to|head (?:over )?to|(?:and )?(?:make sure (?:you |to ))?tell them)\b",
    re.IGNORECASE,
)
REMINDER = re.compile(
    r"(?:(?:but |and )?(?:act now|hurry|don't wait|get (?:there|it) now)|"
    r"one more time|again|(?:[a-z]-){2,}[a-z])[.!,]?",
    re.IGNORECASE,
)


def _domains(text: str) -> set[str]:
    return {d.replace(" dot ", ".") for d in URL.findall(text.lower())}


def _repeat_link(text: str, domains: set[str]) -> bool:
    """Recognize short restatements of the same destination."""
    if len(text.split()) <= 18 and REPEAT.match(text) and domains & _domains(text):
        return True
    # ASR may spell out a domain using hyphens or spaces between letters.
    compact = text.lower().replace(" dot ", ".").replace("-", "").replace(" ", "")
    return any(
        re.fullmatch(re.escape(domain.replace("-", "")) + r"(?:(?:slash|/)[\w/]+)?[.!]?", compact)
        for domain in domains
    )


def _after_url(rows: list[TranscriptSegment], index: int, domains: set[str]) -> float:
    """Keep contiguous ad copy inside the proposal and stop at uncertain material."""
    end = rows[index].end
    pending = False
    for i in range(index + 1, len(rows)):
        line = rows[i]
        text = line.text.strip()
        if (
            line.start - rows[i - 1].end > 1
            or line.end - line.start > 12
            or RETURN.search(text)
            or APPEAL.search(text)
            or SURVEY.search(text)
        ):
            break
        repeated_path = (
            len(text.split()) <= 10
            and domains & _domains(text)
            and re.fullmatch(
                rf"(?:[a-z0-9-]+ ){{0,3}}{DOMAIN}{SLASH}[a-z0-9 -]+[.!]?", text, re.IGNORECASE
            )
            and rows[i - 1].text.strip().lower().endswith(text.lower())
        )
        if (
            OFFER_COPY.match(text)
            or LEGAL_COPY.match(text)
            or _repeat_link(text, domains)
            or repeated_path
        ):
            end = line.end
            pending = False
        elif not pending and line.end - line.start <= 3 and REMINDER.fullmatch(text):
            # Include one short reminder only if the following line confirms the read.
            pending = True
        else:
            break
    return end


def _referral_end(
    rows: list[TranscriptSegment], appeal: int, brand: str, setup: bool
) -> float | None:
    """Require a named product, discounted referral and repeated host path."""
    for i in range(appeal, len(rows)):
        text = rows[i].text
        if not re.search(rf"(?<!\w){DISCOUNT}\b", text, re.IGNORECASE):
            continue
        invitation = JOIN_LINK.match(text.strip())
        if invitation:
            product, domain = invitation.groups()
            if re.search(r"\b(?:our|podcast|show|memberships?|support)\b", product, re.IGNORECASE):
                continue
        else:
            link = REFERRAL.search(text)
            if not link and brand:
                link = CREDITED_LINK.search(text)
            if not link:
                continue
            domain, product = link.groups()
        if product.lower() in {"join", "membership", "subscribe", "support", "members"}:
            continue
        if brand:
            if re.sub(r"[ -]", "", product.lower()) != brand:
                continue
        elif not any(
            re.search(rf"\b{re.escape(product)}\b", row.text, re.IGNORECASE)
            for row in rows[: min(i, appeal + 1, 4 if setup else 1)]
            if row.start - rows[0].start <= 12
        ):
            continue
        # Check both the host and the product slug. Other links on the same
        # podcast domain often lead to the show's own subscription page.
        tail = re.compile(
            rf"(?:that['’]s (?:{DISCOUNT} at )?)?{re.escape(domain)}{SLASH}{re.escape(product)}[.!]?",
            re.IGNORECASE,
        )
        end = None
        for row in rows[i + 1 :]:
            if row.end - rows[i].end > 15:
                break
            if brand and GUARANTEE.fullmatch(row.text.strip()):
                continue
            if len(row.text.split()) > 15:
                break
            if tail.fullmatch(row.text.strip()):
                end = row.end
            elif not REFERRAL_COPY.match(row.text.strip()):
                break
        if end is not None:
            return end
    return None


def _spelled_link(text: str, domain: str, closing: str) -> bool:
    """Accept a spelled-out URL with the same campaign and a dropped ASR vowel."""
    match = re.fullmatch(
        r"that['’]s ((?:[a-z][ -]){3,}[a-z])([.][a-z]+)" + SLASH + r"([a-z0-9 ]+)[.!]?",
        closing.strip().lower().replace(" dot ", "."),
        re.IGNORECASE,
    )
    if not match:
        return False
    letters, suffix, path = match.groups()
    spelled = re.sub(r"[ -]", "", letters.lower()) + suffix.lower()
    original = domain.replace("-", "")
    if spelled != original and not any(
        original[:i] + original[i + 1 :] == spelled
        for i, c in enumerate(original.split(".")[0])
        if c in "aeiou"
    ):
        return False
    campaign = re.search(
        re.escape(domain) + SLASH + r"([a-z0-9 ]+)[.!]?$", text.strip(), re.IGNORECASE
    )
    return bool(campaign and campaign[1].lower().replace(" ", "") == path.lower().replace(" ", ""))


def _app_end(rows: list[TranscriptSegment], appeal: int) -> float | None:
    """Match an opening product CTA to app enrollment on the same brand's site."""
    intro = APP_INTRO.search(rows[0].text.strip())
    if not intro:
        return None
    name = intro.group(1)
    brand = re.sub(r"[ -]", "", name.lower())
    if len(brand) < 3:
        return None
    for i in range(appeal, len(rows)):
        text = rows[i].text
        if not re.search(
            rf"\bdownload (?:the )?{re.escape(name)} app\b.*\bjoin\b", text, re.IGNORECASE
        ):
            continue
        for domain in _domains(text):
            if domain.split(".")[0].replace("-", "") not in (brand, "join" + brand):
                continue
            if (
                i + 1 < len(rows)
                and rows[i + 1].start - rows[i].end <= 1
                and rows[i + 1].end - rows[i + 1].start <= 12
                and _spelled_link(text, domain, rows[i + 1].text)
            ):
                return rows[i + 1].end
            return _after_url(rows, i, {domain})
    return None


def _subscription_read(
    block: list[TranscriptSegment], appeal: int, lines: list[TranscriptSegment]
) -> tuple[int, float] | None:
    """Confirm a generic membership inside one advertiser's sales pitch."""
    if HOUSE.search(block[appeal].text):
        return None
    setup = False
    for start in range(appeal, -1, -1):
        text = block[start].text.strip()
        credit = SPONSOR.match(text)
        if credit:
            name = re.sub(r"^(?:today )?is ", "", text[credit.end() :].strip().lower())
            name = re.split(r"[.,!?:]", name)[0]
            break
    else:
        # ASR can append the sponsor credit to a line of host discussion.
        # Use it only as evidence, never move the cut outside the proposal.
        start = 0
        prior = next((row for row in reversed(lines) if row.start < block[0].start), None)
        # Allow a short setup before the product name only after a distinct break.
        setup = prior is None or block[0].start - prior.end > 3
        tail = (
            CREDIT_TAIL.search(prior.text.strip())
            if prior and abs(block[0].start - prior.end) <= 1
            else None
        )
        name = tail.group(1).lower() if tail else ""

    # All supporting evidence must belong to a single uninterrupted read.
    rows = []
    for line in block[start:]:
        if (
            line.end - block[start].start > 180
            or (rows and (SPONSOR.match(line.text.strip()) or line.start - rows[-1].end > 3))
            or HOUSE.search(line.text)
            or SURVEY.search(line.text)
            or RETURN.search(line.text)
        ):
            break
        rows.append(line)
    appeal -= start
    if appeal >= len(rows):
        return None
    brand = re.sub(r"[ -]", "", name)
    referral = _referral_end(rows, appeal, brand, setup)
    if referral is not None:
        return start, referral
    if not name:
        end = _app_end(rows, appeal)
        return (start, end) if end is not None else None

    if not re.fullmatch(r"[a-z0-9]{3,}", brand):
        return None
    end = _credited_end(rows, appeal, brand)
    return (start, end) if end is not None else None


def _credited_end(rows: list[TranscriptSegment], appeal: int, brand: str) -> float | None:
    """Require an offer at a credited sponsor's own destination."""
    # A spoken code can be split from its discount and lose the percent sign.
    # Require the credited product in both the code setup and spoken domain.
    for i in range(appeal, len(rows)):
        setup = rows[i - 1].text.lower() if i else ""
        offer = re.search(
            r"\b\d+(?:%| percent)? off (?:your |a |an )?(?:annual )?membership at "
            r"([a-z0-9-]+(?: [a-z0-9-]+){0,3}?) (?:dot )?(?:com|net|org|io)\b",
            rows[i].text,
            re.IGNORECASE,
        )
        if offer and re.search(r"\buse (?:the |our )?(?:promo )?code\b", setup):
            product = offer[1].lower()
            compact = product.replace(" ", "").replace("-", "")
            if (
                len(compact) >= 3
                and re.search(rf"\b{re.escape(product)}\b", setup)
                and (
                    brand == compact
                    or (
                        re.search(rf"\bby {re.escape(product)}\b", rows[0].text, re.IGNORECASE)
                        and re.search(rf"\b{re.escape(product)} app\b", rows[0].text, re.IGNORECASE)
                    )
                )
            ):
                return rows[i].end
        domains = {d for d in _domains(rows[i].text) if d.split(".")[0].replace("-", "") == brand}
        if not domains:
            continue
        nearby = rows[max(0, i - 1) : i + 1]
        if any(PRICE.search(row.text) for row in nearby):
            return _after_url(rows, i, domains)
        if any(FREE_MEMBERSHIP.search(row.text) for row in nearby) and (
            CTA.search(rows[i].text)
            or re.search(r"\b(?:join|apply)\b", rows[i].text, re.IGNORECASE)
        ):
            # A referral instruction may bridge two statements of the same URL.
            if (
                i + 2 < len(rows)
                and rows[i + 2].end - rows[i].end <= 10
                and re.search(
                    r"\bapply\b.*\b(?:heard about|referred)", rows[i + 1].text, re.IGNORECASE
                )
                and _repeat_link(rows[i + 2].text.strip(), domains)
            ):
                i += 2
            return _after_url(rows, i, domains)
    return None


def _sponsor_end(block: list[TranscriptSegment], appeal: int) -> float | None:
    """Split a complete commercial off a later appeal only with evidence at both ends."""
    before = block[:appeal]
    if (
        not before
        or before[-1].end - before[0].start > 180
        or any(RETURN.search(line.text) or SURVEY.search(line.text) for line in before)
        or any(y.start - x.end > 3 for x, y in pairwise(before))
    ):
        return None
    intro = any(SPONSOR.match(line.text.strip()) for line in before[:2])
    opening = {
        domain for line in before[:3] if CTA.search(line.text) for domain in _domains(line.text)
    }
    for i in range(appeal - 1, 0, -1):
        line = block[i]
        if block[appeal].start - line.end > 12:
            break
        domains = _domains(line.text)
        if line.end > block[appeal].start or line.end - line.start > 12:
            continue
        if intro and OFFER_COPY.match(line.text.strip()):
            return line.end
        if not domains:
            continue
        # A host's own pitch can lack a sponsor credit. Require the same sales
        # destination at both ends in that case, not two casual brand mentions.
        repeated = domains & _domains(block[i - 1].text)
        # A short spelling reminder can separate the two links before the next credit.
        if (
            intro
            and i >= 2
            and block[i - 1].end - block[i - 1].start <= 3
            and re.fullmatch(
                r"(?:that['’]s )?(?:[a-z]-){2,}[a-z][.!]?", block[i - 1].text.strip(), re.IGNORECASE
            )
        ):
            repeated |= domains & _domains(block[i - 2].text)
        if repeated and (intro or opening & repeated) and _repeat_link(line.text, repeated):
            return _after_url(before, i, repeated)
        if intro and CTA.search(line.text):
            return line.end
        if i >= 3 and opening & domains and CTA.search(line.text):
            return line.end
    return None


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
            if not i or len(s.text.split()) > 10:
                continue
            domains = set(URL.findall(s.text.lower())) & set(URL.findall(rows[i - 1].text.lower()))
            if domains:
                end = _after_url(rows, i, {d.replace(" dot ", ".") for d in domains})
                break
        if end - start >= 5:
            output.append((start, end))
    return output


def _union(plan: Plan) -> Plan:
    """Return nonoverlapping windows with gaps preserved."""
    merged = []
    for start, end in sorted(plan):
        # Adjacent ASR timestamps can disagree by floating point roundoff.
        if merged and start <= merged[-1][1] + 1e-9:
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


def _discussion_offer(rows: list[TranscriptSegment]) -> tuple[float, float] | None:
    """In a conversation with a single late sales link, cut only the offer."""
    if not rows or any(SPONSOR.match(row.text.strip()) for row in rows):
        return None
    links = [i for i, row in enumerate(rows) if URL.search(row.text)]
    if len(links) != 1:
        return None
    i = links[0]
    link = rows[i]
    if (
        link.start - rows[0].start < 30
        or not CTA.search(link.text)
        or sum("?" in row.text for row in rows[:i]) < 2
        or not any(
            re.match(r"^(?:yeah|yes|right|exactly|wait)\b", row.text.strip(), re.IGNORECASE)
            for row in rows[:i]
        )
    ):
        return None
    end = link.end
    for row in rows[i + 1 :]:
        if (
            row.start - end > 1
            or row.end - link.end > 18
            or RETURN.search(row.text)
            or SURVEY.search(row.text)
            or not re.search(
                r"\b(?:code|wait ?list|discount|front of the line|appointments?|they gave us)\b",
                row.text,
                re.IGNORECASE,
            )
        ):
            break
        end = row.end
    return (link.start, end) if end > link.end else None


def _card_offer_end(rows: list[TranscriptSegment], appeal: int) -> float | None:
    """Bound an introductory card offer by a disclaimer and the issuer's URL."""
    if appeal > 4 or not re.match(
        r"^enjoy complimentary access\b", rows[0].text.strip(), re.IGNORECASE
    ):
        return None
    opening = " ".join(row.text.strip() for row in rows[: appeal + 1])
    if not re.search(
        r"\bwelcome offer of [\d,]+ points after you spend \$[\d,]+ .{0,60}\bcard "
        r"within your first \w+ months of membership[.!]?$",
        opening,
        re.IGNORECASE,
    ):
        return None
    for i in range(appeal + 2, min(appeal + 6, len(rows))):
        if not re.fullmatch(r"terms apply[.!]?", rows[i - 1].text.strip(), re.IGNORECASE):
            continue
        link = re.fullmatch(rf"learn more at ({DOMAIN})[.!]?", rows[i].text.strip(), re.IGNORECASE)
        if not link:
            return None
        issuer = re.split(r"\.| dot ", link[1].lower())[0].replace("-", "")
        # The issuer must recur as whole words in the opening and card name.
        name = re.split(r"[ .!-]+", rows[appeal + 1].text.strip().lower())
        if len(issuer) < 4 or not any(
            "".join(name[:n]) == issuer
            and re.search(rf"\b{re.escape(' '.join(name[:n]))}\b", opening, re.IGNORECASE)
            for n in range(1, min(len(name), 4) + 1)
        ):
            return None
        if i + 1 < len(rows) and re.fullmatch(
            r"slash [a-z0-9]+(?: dash [a-z0-9]+){0,2}[.!]?", rows[i + 1].text.strip(), re.IGNORECASE
        ):
            i += 1
        return rows[i].end
    return None


def _reward_end(rows: list[TranscriptSegment], appeal: int) -> float | None:
    """Recognize commercial rewards language only with sales and legal copy."""
    reward = re.search(
        r"\b(?:membership rewards|rewards program.{0,90}membership in)\b",
        rows[appeal].text,
        re.IGNORECASE,
    )
    if not reward:
        # A later spot after silence must neither validate nor invalidate the card read.
        stop = next(
            (i for i, (a, b) in enumerate(pairwise(rows), 1) if b.start - a.end > 3),
            len(rows),
        )
        if stop <= appeal:
            return None
        rows = rows[:stop]
    if (
        rows[-1].end - rows[0].start > 120
        or any(b.start - a.end > 3 for a, b in pairwise(rows))
        or any(
            HOUSE.search(row.text)
            or RETURN.search(row.text)
            or SURVEY.search(row.text)
            or (i != appeal and APPEAL.search(row.text))
            for i, row in enumerate(rows)
        )
    ):
        return None
    if not reward:
        return _card_offer_end(rows, appeal)
    if appeal > 2 and not SPONSOR.match(rows[0].text.strip()):
        return None
    linked = False
    for i in range(appeal, min(len(rows), appeal + 8)):
        text = rows[i].text.strip()
        if re.search(r"\b(?:learn more|find your|visit)\b", text, re.IGNORECASE) and re.search(
            rf"\b{DOMAIN}(?:\b|slash\b)", text, re.IGNORECASE
        ):
            linked = True
        if linked and re.match(
            r"^(?:terms\b.*\bapply|warning,? this product contains)\b", text, re.IGNORECASE
        ):
            # A second spot can follow the disclaimer in the same proposal.
            # Retain uncertain trailing discussion unless there's another close.
            for j in range(i + 1, min(len(rows), i + 11)):
                line = rows[j].text
                domains = _domains(line)
                if not domains or not (CTA.search(line) or PRICE.search(line)):
                    continue
                intro = " ".join(row.text for row in rows[i + 1 : min(i + 4, j)])
                if any(
                    re.search(rf"\b{re.escape(d.split('.')[0])}\b", intro, re.IGNORECASE)
                    for d in domains
                ):
                    return _after_url(rows, j, domains)
                break
            return rows[i].end
    return None


def _following_sponsor_end(rows: list[TranscriptSegment]) -> float | None:
    """Require a fresh credit and its own sales destination after a membership."""
    credit = SPONSOR.match(rows[0].text.strip())
    if not credit:
        return None
    name = rows[0].text.strip()[credit.end() :].strip().lower()
    brand = re.sub(r"[ -]", "", re.split(r"[.,!?:]", name)[0])
    for i, row in enumerate(rows):
        if (
            row.end - rows[0].start > 180
            or RETURN.search(row.text)
            or SURVEY.search(row.text)
            or APPEAL.search(row.text)
            or (i and row.start - rows[i - 1].end > 3)
        ):
            return None
        domains = _domains(row.text)
        if not domains or not (
            CTA.search(row.text) or re.search(r"\bapply today\b", row.text, re.IGNORECASE)
        ):
            continue
        # Require the new credit to agree with the domain, or a discount
        # with a repeated destination when ASR renders the brand differently.
        matched = any(d.split(".")[0].replace("-", "") in (brand, "join" + brand) for d in domains)
        contiguous = (
            i + 1 < len(rows)
            and rows[i + 1].start - row.end <= 1
            and rows[i + 1].end - row.end <= 12
        )
        repeated = contiguous and _repeat_link(rows[i + 1].text.strip(), domains)
        if not matched and not (repeated and PRICE.search(row.text)):
            continue
        if contiguous:
            # Speech recognition sometimes inserts a space after "join".
            text = re.sub(r"\bjoin ", "join", row.text.lower())
            if any(_spelled_link(text, d, rows[i + 1].text) for d in _domains(text)):
                i += 1
        return _after_url(rows, i, domains)
    return None


def _appeal_cuts(
    block: list[TranscriptSegment],
    appeal: int,
    lines: list[TranscriptSegment],
    lower: float,
    upper: float,
) -> Plan:
    """Apply the membership rules within a single sponsor's boundaries."""
    cuts: Plan = []
    read = _subscription_read(block, appeal, lines)
    if read is not None and read[1] <= upper:
        start, end = read
        split = _sponsor_end(block, start)
        if split is not None and lower < split <= block[start].start:
            cuts.append((lower, split))
        else:
            cuts.extend(_offers(block[:start], block[start].start))
        cuts.append((block[start].start, end))
        for i, line in enumerate(block):
            if line.start < end:
                continue
            if RETURN.search(line.text) or SURVEY.search(line.text):
                break
            if APPEAL.search(line.text) or SPONSOR.match(line.text.strip()):
                cuts.extend(_offers(block[i:], upper))
                break
        return cuts
    split = _sponsor_end(block, appeal)
    if split is not None and lower < split <= upper:
        cuts.append((lower, split))
        block = block[appeal:]
    cuts.extend(_offers(block, upper))
    return cuts


def _membership_break(
    block: list[TranscriptSegment],
    appeal: int,
    lines: list[TranscriptSegment],
    span: AdSpan,
) -> Plan:
    """Keep a membership cue from narrowing other advertisers in the same proposal."""
    boundaries = [0]
    for i in range(appeal, len(block)):
        text = block[i].text.strip()
        if HOUSE.search(text) or RETURN.search(text) or SURVEY.search(text):
            break
        if i > appeal and SPONSOR.match(text):
            boundaries.append(i)
    cuts: Plan = []
    for a, b in pairwise([*boundaries, len(block)]):
        rows = block[a:b]
        lower = max(span.start, rows[0].start) if a else span.start
        upper = min(span.end, block[b].start) if b < len(block) else span.end
        cue = next((i for i, row in enumerate(rows) if APPEAL.search(row.text)), None)
        if cue is not None:
            part = _appeal_cuts(rows, cue, lines, lower, upper)
        else:
            end = _following_sponsor_end(rows)
            part = [(lower, end)] if end is not None else _offers(rows, upper)
        # Only bridge sub-second silence between consecutive confirmed reads.
        if (
            a
            and cuts
            and part
            and part[0][0] == lower
            and cuts[-1][1] == block[a - 1].end
            and 0 < lower - cuts[-1][1] <= 0.5
        ):
            cuts[-1] = (cuts[-1][0], lower)
        cuts.extend(
            (max(lower, x), min(upper, y)) for x, y in part if max(lower, x) < min(upper, y)
        )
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
        # Preserve transcript order when a later line starts slightly before the
        # opening credit. Only use interior overlaps, never extend the cut.
        indices = [i for i, line in enumerate(lines) if span.start <= line.start < span.end]
        if not indices:
            normal.append(span)
            continue
        block = [
            row
            for row in lines[indices[0] : indices[-1] + 1]
            if row.end > span.start and row.start < span.end
        ]
        appeal = next((i for i, line in enumerate(block) if APPEAL.search(line.text)), None)
        if appeal is None:
            offer = _discussion_offer(block)
            if offer and span.start <= offer[0] < offer[1] <= span.end:
                cuts.append(offer)
            else:
                normal.append(span)
            continue
        reward_end = _reward_end(block, appeal)
        if reward_end is not None:
            # An earlier sign-off may overlap the first sponsor's timestamp.
            start = max(span.start, lines[indices[0] - 1].end) if indices[0] else span.start
            if start < reward_end:
                cuts.append((start, min(reward_end, span.end)))
        else:
            cuts.extend(_membership_break(block, appeal, lines, span))
    cuts.extend((s.start, s.end) for s in plan_cuts(normal, result.duration, lines))
    return [[a, b] for a, b in _trim(_union(cuts), result)]
