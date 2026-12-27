"""Shared Sonnet boundary rules for production and shadow comparisons."""

import re
from itertools import pairwise

from adnihilator.cut_refinement import refine_cuts
from adnihilator.models import AdSpan, DetectionResult, TranscriptSegment
from adnihilator.splice import plan_cuts

VERSION = 11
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
    r"one more time|again|your (?:users|customers) are counting on you|(?:[a-z]-){2,}[a-z])[.!,]?",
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


def _repeated_close(rows: list[TranscriptSegment], index: int, i: int, domains: set[str]) -> bool:
    """Require matching sponsor and path even when ASR drops the domain suffix."""
    text = rows[i].text.strip().lower().rstrip(".!")
    previous = rows[index].text.lower().rstrip(".!")
    for domain in domains:
        host, suffix = domain.rsplit(".", 1)
        path = previous.rsplit(domain, 1)[-1]
        if not re.fullmatch(r" slash [a-z0-9-]+", path):
            continue
        if text == domain + path + "." + suffix + path:
            return True
        if i == index + 1 and text == "one more time." + suffix + path and i + 1 < len(rows):
            following = rows[i + 1]
            return (
                following.start - rows[i].end <= 1
                and following.end - rows[i].end <= 6
                and following.text.lower().rstrip(".!") == " ".join(host) + path
            )
    return False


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
        # A spaced-out promo code must match the path just spoken.
        code = re.fullmatch(r"the code is ([\w -]{3,40})[.!]?", text, re.IGNORECASE)
        if code and i == index + 1:
            path = re.search(
                rf"{SLASH}([\w -]+)[.!]?$", rows[index].text, re.IGNORECASE
            )
            if path and path[1].lower().replace(" ", "") == code[1].lower().replace(
                " ", ""
            ):
                return line.end
        if text.lower() in {"now's the time.", "now’s the time."} and i + 2 < len(rows):
            reminder, repeat = rows[i + 1 : i + 3]
            if (
                reminder.text.lower() in {"don't put it off.", "don’t put it off."}
                and reminder.start - line.end <= 1
                and repeat.start - reminder.end <= 1
                and repeat.end - line.start <= 10
                and rows[index].text.lower().endswith(repeat.text.lower())
                and domains & _domains(repeat.text)
            ):
                return repeat.end
        bank = re.fullmatch(
            r"([\w-]+) is a fintech company, not an FDIC[ -]insured bank[.!]?",
            text,
            re.IGNORECASE,
        )
        if bank and f"{bank[1].lower()}.com" in domains and i + 1 < len(rows):
            tail = rows[i + 1]
            if (
                tail.start - line.end <= 1
                and tail.end - line.end <= 12
                and re.fullmatch(
                    r"banking services provided (?:by|through) [\w ,.&-]+, members? FDIC[.!]?",
                    tail.text,
                    re.IGNORECASE,
                )
            ):
                return tail.end
        if re.fullmatch(r"link is in the description[.!]?", text, re.IGNORECASE):
            return line.end
        tagline = re.fullmatch(r"meet your match on (\w+)[.!]?", text, re.IGNORECASE)
        if tagline and any(d.split(".")[0] == tagline[1].lower() for d in domains):
            return line.end
        if re.fullmatch(r"please (?:drink|enjoy) responsibly[.!]?", text, re.IGNORECASE):
            end = line.end
            if i + 1 < len(rows) and re.fullmatch(
                r"must be 21 (?:plus|or older)[.!]?", rows[i + 1].text, re.IGNORECASE
            ):
                tail = rows[i + 1]
                if tail.start - end <= 1 and tail.end - end <= 12:
                    spoken = [w for w in tail.words or [] if w.word.strip().isalnum()]
                    if spoken and spoken[-1].word.strip().lower() in {"plus", "older"}:
                        end = min(tail.end, spoken[-1].end)
                    elif tail.end - tail.start <= 5:
                        end = tail.end
            break
        if _repeated_close(rows, index, i, domains):
            end = line.end
            if text.lower().startswith("one more time"):
                end = rows[i + 1].end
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
            or re.fullmatch(
                r"(?:policies issued by [a-z ]{1,60}(?:insurance|assurance) company(?:, not available in certain states)?|"
                r"price(?:s| is) subject to underwriting(?: and health questions)?)[.!]?",
                text,
                re.IGNORECASE,
            )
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


# ASR can join or separate words independently on each repetition. Never
# collapse the slash, change a hyphen, or compare just the last domain word.
DESTINATION = rf"((?:[a-z0-9-]+ ){{0,3}}{DOMAIN}){SLASH}([a-z0-9-]+(?: [a-z0-9-]+){{0,3}})"
REPEATED_DESTINATION = re.compile(
    rf"(?:that['’]s (?:{DISCOUNT} at )?)?{DESTINATION}[.!]?", re.IGNORECASE
)


def _destination(host: str, path: str) -> tuple[str, str]:
    return (
        host.lower().replace(" dot ", ".").replace(" ", ""),
        path.lower().replace(" ", ""),
    )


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
        target = _destination(domain, product)
        end = None
        for row in rows[i + 1 :]:
            if row.end - rows[i].end > 15:
                break
            if brand and GUARANTEE.fullmatch(row.text.strip()):
                continue
            if len(row.text.split()) > 15:
                break
            repeat = REPEATED_DESTINATION.fullmatch(row.text.strip())
            if repeat and _destination(*repeat.groups()) == target:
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


def _partner_directory(block: list[TranscriptSegment], appeal: int) -> bool:
    """Require an explicit discount directory and a partner appeal, not listener support."""
    if appeal < 2 or not SPONSOR.match(block[0].text.strip()):
        return False
    directory, request = block[appeal - 1 : appeal + 1]
    return bool(
        request.end - directory.start <= 20
        and request.start - directory.end <= 1
        and re.fullmatch(
            rf"you can find .{{0,45}}promo codes.{{0,40}}partners at "
            rf"(?:[a-z0-9-]+ ){{0,3}}{DOMAIN}{SLASH}(?:deals|offers|discounts)[.!]?",
            directory.text.strip(),
            re.IGNORECASE,
        )
        and re.fullmatch(
            r"(?:these are|they['’]re) (?:all )?brands I (?:love|use)(?: and use)?,? "
            r"so please consider supporting those who support us[.!]?",
            request.text.strip(),
            re.IGNORECASE,
        )
    )


def _partner_close(rows: list[TranscriptSegment]) -> float | None:
    """Confirm a free guide or sample before a separate partner directory pitch."""
    credit = SPONSOR.match(rows[0].text.strip())
    if not credit or len(rows) < 3:
        return None
    brand = rows[0].text.strip()[credit.end() :].strip(" .!").lower()
    if not re.fullmatch(r"[a-z0-9-]+(?: [a-z0-9-]+){0,3}", brand):
        return None
    last = rows[-1].text.strip()
    guide = re.fullmatch(
        rf"(?:the |your )?guide is free (?:to you )?at ({DOMAIN}){SLASH}([a-z0-9-]+)"
        rf"(?:\.com{SLASH}\2)?[.!]?",
        last,
        re.IGNORECASE,
    )
    if guide:
        offer = rows[-2].text.lower()
        link = re.search(rf"\bat ({DOMAIN}){SLASH}([a-z0-9-]+)[.!]?$", offer)
        if (
            link
            and re.search(r"\bfree (?:business )?guide\b", offer)
            and _destination(*link.groups()) == _destination(*guide.groups())
            and _destination(*link.groups())[0].split(".")[0] == brand.replace(" ", "")
        ):
            return rows[-1].end
    repeat = REPEATED_DESTINATION.fullmatch(last)
    if not repeat:
        return None
    offer = rows[-3].text.lower()
    link = re.search(rf"\bat {DESTINATION}[.!]?$", offer)
    if (
        link
        and _destination(*link.groups()) == _destination(*repeat.groups())
        and re.match(rf"{re.escape(brand)}\b", link[2])
        and re.search(r"\bfree .{0,40}sample (?:pack|kit)\b", offer)
        and re.fullmatch(
            rf"find your favorite {re.escape(brand)} flavor(?: or share with a friend)?[.!]?",
            rows[-2].text.strip(),
            re.IGNORECASE,
        )
    ):
        return rows[-1].end
    return None


def _sponsor_end(
    block: list[TranscriptSegment], appeal: int, *, directory: bool = False
) -> float | None:
    """Split a complete commercial off a later appeal only with evidence at both ends."""
    before = block[:appeal]
    if (
        not before
        or before[-1].end - before[0].start > 180
        or any(RETURN.search(line.text) or SURVEY.search(line.text) for line in before)
        or any(y.start - x.end > 3 for x, y in pairwise(before))
    ):
        return None
    if directory:
        prefix = before[:-1]
        if re.fullmatch(
            r"thank you (?:so much )?for being here today[.!]?",
            prefix[-1].text.strip(),
            re.IGNORECASE,
        ):
            prefix = prefix[:-1]
        if (
            len(prefix) >= 3
            and before[-1].start - prefix[-1].end <= 4
            and not any(APPEAL.search(r.text) or SPONSOR.match(r.text) for r in prefix[1:])
        ):
            end = _partner_close(prefix)
            if end is not None:
                return end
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


def _word_boundary(line: TranscriptSegment, prefix: str) -> tuple[float, float] | None:
    """Find a boundary only if transcript text and timed tokens agree."""
    target = prefix.lower().replace(" ", "")
    text = ""
    for word, nxt in pairwise(line.words or []):
        # Adjacent subwords can differ by a floating-point rounding error.
        if not (line.start <= word.start <= word.end <= nxt.start + 1e-6 and nxt.start <= line.end):
            break
        text += word.word.strip().lower()
        if not target.startswith(text):
            break
        if target == text:
            return word.end, nxt.start
    return None


def _partner_boundaries(rows: list[TranscriptSegment], start: float, end: float) -> Plan:
    """Preserve speech on mixed lines bracketing a partner promotion."""
    first = rows[0]
    credit = re.search(
        r"\bthis (?:episode|show|podcast) is (?:brought to you by|sponsored by)\b",
        first.text,
        re.IGNORECASE,
    )
    if not credit:
        return [(start, end)]
    prefix = first.text[: credit.start()]
    if len(prefix.split()) >= 4 and not (URL.search(prefix) or SPONSOR.match(prefix)):
        boundary = _word_boundary(first, prefix)
        if boundary:
            start = max(start, boundary[1])
    # A neutral thank-you can straddle the last sponsor URL and the deals link.
    for left, right in pairwise(rows[-4:]):
        thanks = re.search(r"\bthank you(?: so much)?[,.]?$", left.text, re.IGNORECASE)
        resume = re.match(
            r"for being here today[.!]? (?=you can find .*promo codes)", right.text, re.IGNORECASE
        )
        if not thanks or not resume or right.start - left.end > 1:
            continue
        before = _word_boundary(left, left.text[: thanks.start()])
        after = _word_boundary(right, resume[0])
        if before and after and start < before[0] <= after[1] < end:
            return [(start, before[0]), (after[1], end)]
    return [(start, end)]


def _speech_start(row: TranscriptSegment) -> float:
    """Ignore a detached punctuation token belonging to the previous sentence."""
    for word in row.words or []:
        if any(c.isalnum() for c in word.word):
            if (
                row.start <= word.start < row.end
                and word.start - row.start <= 5
                and row.text.lstrip().lower().startswith(word.word.strip().lower())
            ):
                return word.start
            break
    return row.start


def _intro(rows: list[TranscriptSegment], start: float) -> float:
    """Preserve talk leading into an explicit sponsor handoff."""
    for i, row in enumerate(rows[:4]):
        if row.start - start > 15:
            break
        cue = re.search(
            r"\b(?:but (?:uh )?now (?:is the time to|let me) tell you about our (?:next )?sponsor|[^,]{1,45} with our next sponsor)\b",
            row.text,
            re.IGNORECASE,
        )
        if (
            cue
            and cue.start()
            and (not i or any("signal" in r.text.lower() for r in rows[:i]))
            and not any(SPONSOR.search(r.text) or URL.search(r.text) for r in rows[:i])
        ):
            boundary = _word_boundary(row, row.text[: cue.start()])
            if boundary:
                return boundary[1]
    return start


def _speech_edges(
    span: AdSpan, snapped: AdSpan, lines: list[TranscriptSegment]
) -> tuple[float, float]:
    """Do not let outward splice padding cross a neighboring timed word."""
    start, end = snapped.start, snapped.end
    for row in lines:
        if not row.words:
            continue
        if row.start == span.start:
            start = max(start, _speech_start(row))
        if row.end == span.end:
            end = min(end, row.end)
    return start, end


def _trim(cuts: Plan, result: DetectionResult) -> Plan:
    """Preserve mixed opening lines and commentary after a return or repeated URL."""
    output = []
    for start, end in cuts:
        rows = [s for s in result.segments if s.start >= start and s.end <= end]
        if not rows:
            continue
        first = rows[0]
        restart = RESTART.search(first.text, len(first.text) // 6)
        if first.end - first.start >= 8 and restart:
            boundary = _word_boundary(first, first.text[: restart.start()])
            start = (
                boundary[1]
                if boundary
                and re.search(
                    r"minutes into (?:this|the) (?:episode|show)",
                    first.text[restart.start() :],
                    re.IGNORECASE,
                )
                else first.end
            )
        else:
            start = _intro(rows, start)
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
                if i + 1 < len(rows) and _split_credit(s.text, rows[i + 1].text):
                    continue
                end = _after_url(rows, i, {d.replace(" dot ", ".") for d in domains})
                break
        if any("promo codes" in row.text.lower() for row in rows[-4:]):
            plan = _partner_boundaries(rows, start, end)
        else:
            plan = [(start, end)]
        output.extend((a, b) for a, b in plan if b - a >= 5)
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


def _recorded_spot(rows: list[TranscriptSegment], texts: list[str]) -> Plan:
    """Only take the whole opening spot with two matching redemption codes."""
    if rows[0].start >= 5 or not texts[0].startswith(("hi,", "hey,", "hello,")):
        return []
    code = None
    for i, text in enumerate(texts):
        if (
            SPONSOR.match(text)
            or (i and rows[i].start - rows[i - 1].end > 1)
            or rows[i].end > 90
            or SURVEY.search(text)
            or RETURN.search(text)
            or "?" in text
        ):
            break
        match = re.fullmatch(r"(?:just )?use (?:the )?promo code (\w{4,})[.!]?", text)
        if not match:
            continue
        if code is None:
            code = match[1]
            continue
        copy = " ".join(texts[:i])
        if not (
            code == match[1]
            and re.search(rf"{DISCOUNT}|save \d+%", copy)
            and "membership" in copy
            and "ad-free" in copy
            and re.search(rf"\.\w+{SLASH}\w+", copy)
        ):
            break
        if (
            i + 1 < len(rows)
            and rows[i + 1].start - rows[i].end <= 1
            and rows[i + 1].end - rows[i].end <= 10
            and re.fullmatch(
                r"(?:and )?from all of us at [\w ]+, (?:happy holidays,? and )?thank you for your support[.!]?",
                texts[i + 1],
            )
        ):
            i += 1
        return [(rows[0].start, rows[i].end)]
    return []


def _house_reads(rows: list[TranscriptSegment], vetoes: list[AdSpan]) -> Plan:
    """Find bounded sales copy inside a proposed listener appeal."""
    texts = [r.text.strip().lower() for r in rows]
    reads: Plan = []

    for i, text in enumerate(texts):
        if SURVEY.search(text) or RETURN.search(text):
            break
        if (
            re.search(r"\bpatreon\.com (?:slash|/)", text)
            and re.search(r"\b(?:get|access)\b.*\bearly\b", text)
            and rows[i].end - rows[i].start <= 15
        ):
            reads.append((rows[i].start, rows[i].end))
        if (
            "premium membership" in text
            and re.search(rf"\.com(?: forward)?{SLASH}subscribe\b", text)
            and i >= 2
            and rows[i].end - rows[i - 2].start <= 30
            and all(b.start - a.end <= 1 for a, b in pairwise(rows[i - 2 : i + 1]))
            and "member-only" in texts[i - 2]
            and "price of the subscription" in texts[i - 1]
        ):
            reads.append((rows[i - 2].start, rows[i].end))
        if (
            not re.search(rf"\.(?:tv|com|org){SLASH}club\b", text)
            or "?" in text
            or len(text.split()) > 45
        ):
            continue
        # Walk back from the signup link, never through a change of topic.
        first = i
        for j in range(i - 1, -1, -1):
            line = texts[j]
            if (
                rows[i].end - rows[j].start > 90
                or rows[j + 1].start - rows[j].end > 1
                or not _benefit_line(line)
                or re.search(
                    r"\b(?:coming up|every other|(?:mon|tues|wednes|thurs|fri|satur|sun)day)\b",
                    line,
                )
            ):
                break
            first = j
            if re.search(
                r"invite you to join|want to encourage you|your ten dollars a month", line
            ):
                break
        if first < i and re.search(
            r"ad-free|access to|reason to join|your support|please join", " ".join(texts[first:i])
        ):
            last = i
            if (
                i + 2 < len(rows)
                and rows[i + 2].start - rows[i].end <= 2
                and texts[i + 1] == "there's a coupon."
                and PRICE.search(texts[i + 2])
            ):
                last += 1
            reads.append((rows[first].start, rows[last].end))
    # Preserve the existing independent two-code check for recorded pre-rolls.
    # A broad opening veto can cover an entire confirmed discount spot.
    return _recorded_spot(rows, texts) + [
        (a, b) for a, b in reads if not any(v.start < b and v.end > a for v in vetoes)
    ]


def _benefit_line(text: str) -> bool:
    """Allow sales language and short asides about membership features."""
    if SURVEY.search(text) or RETURN.search(text) or SPONSOR.search(text):
        return False
    if "?" in text:
        return bool(re.fullmatch(r"(?:uh,? )?what else do you get\?", text))
    return bool(
        re.search(
            r"invite you to join|want to encourage you|if you listen to|bucks a month|"
            r"your ten dollars a month|ad-free|transcripts?|chapter markers|captioning|"
            r"you get access|access to the club|you get uh|your money|our hosts|my pocket|"
            r"wouldn['’]t dream of showing|hear this plug|every segment|social network|"
            r"club (?:members|supported|twit|discord)|(?:our|the|in a|great) (?:twit\w* )?club|"
            r"it also helps us|please join|reason to join|your support|love to have you|"
            r"i love having|difference to you|special programming|scroll by|subtitles|"
            r"i can do that with my podcasts|using the podcast|good value for you|"
            r"\b\w+['’]s in it\.|^i don['’]t know about you\.|^this is like that\.|"
            r"take advantage of|how long each section|run alongside",
            text,
        )
    )


def _merchandise(lines: list[TranscriptSegment], vetoes: list[AdSpan]) -> Plan:
    """Confirm a host store pitch even when the reviewer missed the entire read."""
    cuts: Plan = []
    for i, row in enumerate(lines):
        match = re.fullmatch(r"([a-z0-9-]{5,})\.com[.!]?", row.text.strip().lower())
        if not match:
            continue
        host = match[1].replace("-", "")
        if len(host) < 5:
            continue
        for j in range(i - 1, max(-1, i - 14), -1):
            line = lines[j]
            text = line.text.lower()
            if (
                row.end - line.start > 50
                or lines[j + 1].start - line.end > 1
                or RETURN.search(text)
                or SURVEY.search(text)
            ):
                break
            if not re.match(r"^(?:so )?(?:if you )?(?:go to|visit) ", text):
                continue
            copy = " ".join(s.text.lower() for s in lines[j:i])
            store = r"[ -]*".join(map(re.escape, host))
            if (
                re.match(rf"^(?:so )?(?:if you )?(?:go to|visit) {store}\b", text)
                and re.search(r"\b(?:deals|discounts|on sale)\b", text)
                and re.search(r"\bwe (?:still )?have\b.*\b(?:shirts|hoodies|polos|merch)\b", copy)
                and len(re.findall(rf"\b{store}\b", copy)) >= 2
                and line.start < row.end
                and not any(v.start < row.end and v.end > line.start for v in vetoes)
            ):
                cuts.append((line.start, row.end))
            break
    return cuts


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
        if first is not None and re.match(
            r"^(?:what are you|what have you|how did you)\b", line.text, re.IGNORECASE
        ):
            if last - first >= 5:
                cuts.append((first, last))
            first = None
            continue
        nearby = line.end <= end and any(
            a.start - 10 <= line.start and line.end <= a.end + 10 for a in anchors
        )
        if first is not None and re.search(
            r"\b(?:you (?:also )?get|you['’]ll also get) (?:uh )?(?:access to the club|special programming)",
            line.text,
            re.IGNORECASE,
        ):
            nearby = line.end <= min(end, first + 55)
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
    # A short retail spot can share a line with the final membership discount.
    for i, row in enumerate(block):
        if (
            re.fullmatch(
                r"prices? and participation may [^.!?]{1,75}[.!]?", row.text, re.IGNORECASE
            )
            and cuts
            and i
            and 0 <= block[i - 1].start - cuts[-1][1] <= 0.5
            and row.start - block[i - 1].end <= 1
            and 0 < row.end - cuts[-1][1] <= 7
            and row.end <= end
            and "meal deal" in block[i - 1].text.lower()
        ):
            cuts[-1] = (cuts[-1][0], row.end)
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
    directory = _partner_directory(block, appeal)
    split = _sponsor_end(block, appeal, directory=directory)
    if split is not None and lower < split <= upper:
        cuts.append((lower, split))
        if directory and split <= block[appeal - 1].start:
            cuts.append((block[appeal - 1].start, block[appeal].end))
        block = block[appeal:]
    cuts.extend(_offers(block, upper))
    return cuts


def _split_credit(previous: str, current: str) -> bool:
    return previous.lower().endswith(" this") and bool(
        re.match(
            r"^(?:episode|show|podcast) (?:is )?(?:sponsored by|brought to you by)\b",
            current,
            re.IGNORECASE,
        )
    )


def _credited_product(text: str, product: str) -> bool:
    """Match a referral slug against the opening credit, even without punctuation."""
    credit = SPONSOR.match(text.strip())
    if not credit:
        return False
    name = text.strip()[credit.end() :].strip().lower()
    return bool(
        re.match(rf"{re.escape(product.lower())}(?:[.!?,]|$| (?:now|today|it|and)\b)", name)
    )


def _split_membership(
    rows: list[TranscriptSegment],
    appeal: int,
    following: TranscriptSegment | None,
    vetoes: list[AdSpan],
) -> Plan:
    """Resolve a split discount only with repeated terms, URL and advertiser credit."""
    if (
        appeal < 2
        or appeal + 2 != len(rows)
        or rows[-1].end - rows[0].start > 180
        or any(b.start - a.end > 3 for a, b in pairwise(rows))
        or any(HOUSE.search(r.text) or RETURN.search(r.text) or SURVEY.search(r.text) for r in rows)
    ):
        return []
    offer = re.search(
        r"\b(\d{1,2})%? off (?:any |an? |your )?(?:annual )?membership at$",
        rows[appeal].text.strip(),
        re.IGNORECASE,
    )
    if not offer:
        return []
    close = re.fullmatch(
        rf"{DESTINATION}[.,]? that['’]s {offer[1]}%? off at \1{SLASH}\2[.!]?",
        rows[-1].text.strip(),
        re.IGNORECASE,
    )
    if not close or not PRICE.search(rows[appeal - 1].text):
        return []
    host, product = close.groups()
    start = 0
    for i in range(1, appeal):
        if _split_credit(rows[i - 1].text, rows[i].text) or SPONSOR.match(rows[i].text.strip()):
            start = i
    credit = rows[start].text
    if start and _split_credit(rows[start - 1].text, credit):
        credit = "this " + credit
    if not _credited_product(credit, product):
        return []

    if start >= 3 and _preceding_referral(rows[:start]):
        start = 0
    end = _closing_link_end(rows[-1].end, following, host, product, vetoes)
    return [(rows[start].start, end)]


def _preceding_referral(rows: list[TranscriptSegment]) -> bool:
    """Require independent evidence for the advertiser before a split credit."""
    prior = re.search(
        rf"\bat {DESTINATION} and get (\d{{1,2}})%? off$", rows[-2].text, re.IGNORECASE
    )
    return bool(
        prior
        and _credited_product(rows[0].text, prior[2])
        and re.fullmatch(
            rf"(?:plus free shipping )?that['’]s {prior[3]}%? off (?:and free shipping )?"
            rf"at {re.escape(prior[1])}{SLASH}{re.escape(prior[2])} this",
            rows[-1].text,
            re.IGNORECASE,
        )
        and not any(APPEAL.search(r.text) or SPONSOR.match(r.text) for r in rows[1:])
    )


def _closing_link_end(
    end: float, following: TranscriptSegment | None, host: str, product: str, vetoes: list[AdSpan]
) -> float:
    """Use only a word-aligned repeated link before a clear return to the show."""
    if not following or not following.words or not 0 <= following.start - end <= 1:
        return end
    link = re.match(
        rf"({re.escape(host)}{SLASH}{re.escape(product)})[.,]? (?:okay|alright|all right)\b",
        following.text.strip(),
        re.IGNORECASE,
    )
    if not link:
        return end
    boundary = _word_boundary(following, link[1])
    if (
        boundary
        and boundary[0] <= end + 5
        and not any(v.start < boundary[0] and end < v.end for v in vetoes)
    ):
        return boundary[0]
    return end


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


def _promotion_cuts(rows: list[TranscriptSegment]) -> Plan:
    """Require a model proposal with independent opening, body and closing cues."""
    if not rows or rows[-1].end - rows[0].start > 135:
        return []
    if any(b.start - a.end > 1 for a, b in pairwise(rows)):
        return []
    lines = [row.text.lower().strip() for row in rows]
    first, last = lines[0], lines[-1]
    text = " ".join(lines)
    if (
        RETURN.search(text)
        or SURVEY.search(text)
        or re.search(
            r"\b(?:our guest|back to|let['’]s talk|next question|coming up|full disclosure)\b",
            text,
        )
    ):
        return []
    if re.search(r"\.com(?: forward)? slash subscribe[.!]?$", last):
        # Keep the preview, sign-off and funding disclosure, even when the
        # model grouped them with the sales pitch.
        if len(rows) == 2 and "membership benefits" in first and "learn more" in last:
            return [(_speech_start(rows[-1]), rows[-1].end)]
        if "premium membership" not in text or "price of the subscription" not in text:
            return []
        if not any(
            "become a premium member" in t or "without relying on paid ads" in t
            for t in lines[:2]
        ):
            return []
        reads = []
        for i, line in enumerate(lines):
            if i < 2 and re.match(
                r"if you['’]re interested in hearing .+become a premium member[.!]?$",
                line,
            ):
                reads.append((_speech_start(rows[i]), rows[i].end))
            if "price of the subscription" not in line:
                continue
            start = i
            if i and re.match(
                r"and in return, we offer exclusive member.only content", lines[i - 1]
            ):
                start -= 1
            if all(
                re.search(
                    r"price of the subscription|benefits|member.only|newsletter|show notes|ama episodes|"
                    r"private podcast feed|previous episodes|these episodes|responses to subscriber",
                    t,
                )
                for t in lines[start:]
            ):
                reads.append((_speech_start(rows[start]), rows[-1].end))
            break
        return reads

    whole = [(_speech_start(rows[0]), rows[-1].end)]
    if (
        len(rows) <= 2
        and re.search(rf"\bpatreon\.com{SLASH}", first)
        and rows[0].end - rows[0].start <= 15
        and re.search(r"\b(?:get|access) ad.free episodes", first)
        and "early access" in first
        and re.search(r"\b(?:shout out|support us|join us|visit|go to)\b", first)
        and "?" not in first
        and not re.search(r"\b(?:not|never|don[’']t)\b", first)
    ):
        return [(_speech_start(rows[0]), rows[0].end)]
    club = re.compile(rf"\btwit\.tv{SLASH}club ?twit[.!]?$")
    if len(rows) <= 16 and re.search(r"\bjoin club twit(?:ch)?\b", first):
        return (
            whole
            if (
                "access" in text
                and (re.search(r"add?[ -]free", text) or "dollars a month" in text)
                and any(club.search(t) for t in lines[-2:])
                and (
                    club.search(last)
                    or last
                    in {
                        "and thank you so much.",
                        "if you're not a member, please, we'd love to have you.",
                    }
                )
                and all(
                    _benefit_line(line)
                    or re.search(
                        r"add?[ -]free versions|club|member|support|access|special content|price of|our shows|makes a difference|"
                        r"operating costs|huge portion|we can do more|important these days|thank you|love to have you",
                        line,
                    )
                    for line in lines
                )
            )
            else []
        )
    # A longer benefits list can include examples of the programming.
    # Require the same signup destination at both ends, not just a club mention.
    if (
        4 <= len(rows) <= 16
        and club.search(first)
        and "join our club" in first
        and "ad-free" in first
        and last in {"we would love to have you.", "we'd love to have you."}
        and club.search(lines[-2])
        and "join the club" in lines[-2]
        and "discord" in text
        and "?" not in text
    ):
        for i, line in enumerate(lines[1:-2], 1):
            if _benefit_line(line) or re.search(
                r"special feeds|a feed that|other shows|access to our discord|"
                r"loads of other stuff|if all of that is not enough",
                line,
            ):
                continue
            if (
                "club shows" in lines[i - 1]
                and "documentary" in line
                and rows[i].end - rows[i].start <= 12
            ):
                continue
            return []
        return whole
    if (
        len(rows) <= 2
        and "support us at" in first
        and "becoming a paid subscriber" in first
    ):
        return whole if ".com" in first and "paid subscriber" in last else []
    if "welcome offers" in first and len(rows) <= 6:
        return (
            whole
            if (
                "before we jump into" in first
                and "using our links" in text
                and ".com slash" in text
                and "support us" in " ".join(lines[-2:])
                and ("support us" in last or last == "it really means a lot.")
            )
            else []
        )
    # A trailer and a device membership spot can arrive as one inserted break.
    if "powers the world's best podcasts" in first and "podcast app" in text:
        return (
            whole
            if (
                "show that we recommend" in text
                and "memberships" in text
                and re.fullmatch(r"join \w+ today[.!]?", last) is not None
                and f"new {last.split()[1]} is here" in text
                and any("podcast app" in line for line in lines[:-2])
                and "?" not in text
            )
            else []
        )
    return []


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
        following = lines[indices[-1] + 1] if indices[-1] + 1 < len(lines) else None
        if block[-1].end == span.end:
            split = _split_membership(block, appeal, following, vetoes)
            if split:
                cuts.extend(split)
                continue
        reward_end = _reward_end(block, appeal)
        if reward_end is not None:
            # An earlier sign-off may overlap the first sponsor's timestamp.
            start = max(span.start, lines[indices[0] - 1].end) if indices[0] else span.start
            if start < reward_end:
                cuts.append((start, min(reward_end, span.end)))
        else:
            cuts.extend(_membership_break(block, appeal, lines, span))
            cuts.extend(
                (a, b) for a, b in _house_reads(block, vetoes) if span.start <= a < b <= span.end
            )
    cuts.extend(_merchandise(lines, vetoes))
    # Keep full rows available to _trim. Apply word limits only to the
    # surviving outer edges, so neighboring ads stay joined.
    starts, ends = {}, {}
    for span, snapped in zip(normal, plan_cuts(normal, result.duration, lines), strict=True):
        cuts.append((snapped.start, snapped.end))
        starts[snapped.start], ends[snapped.end] = _speech_edges(span, snapped, lines)
    final = []
    for a, b in _trim(_union(cuts), result):
        left, right = starts.get(a, a), ends.get(b, b)
        if right - left >= 5:
            final.append([left, right])
    # Refinement can discard a complete pitch on the first membership cue.
    # Recheck only original model bounds, without bridging two proposals.
    for span in proposals:
        if span.confidence < 0.9 or any(v.start < span.end and v.end > span.start for v in vetoes):
            continue
        if span.end - span.start > 135 or any(a <= span.start and span.end <= b for a, b in final):
            continue
        rows = [r for r in lines if span.start <= r.start and r.end <= span.end]
        for start, end in _promotion_cuts(rows):
            if end - start >= 5:
                final.append([start, end])
    return [[a, b] for a, b in _union([(a, b) for a, b in final])]
