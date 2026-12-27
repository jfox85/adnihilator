"""Sponsor metadata is a lead, never independent permission to remove discussion."""

import json
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from adnihilator.models import AdSpan, DetectionResult, Sponsor, TranscriptSegment
from adnihilator.sponsors import extract_sponsors_with_patterns
from tests.worker.test_shadow import reply
from worker import production_review, shadow, sponsor_review

OFFER = sponsor_review.hints(
    [Sponsor(name="Vuori", offer="Save 20%", url="https://vuori.com/go?private=1", code="SAVE")]
)
READ = [
    "This episode is brought to you by Viori.",
    "Try the new collection.",
    "Visit viori.com for 20% off.",
]
FULL = '{"ads":[{"first":0,"last":2}]}'
EMPTY = '{"ads":[]}'


def _rows(texts: list[str]) -> list[TranscriptSegment]:
    return [
        TranscriptSegment(index=i, start=i * 8, end=(i + 1) * 8, text=t)
        for i, t in enumerate(texts)
    ]


def _result(texts: list[str]) -> DetectionResult:
    return DetectionResult(
        audio_path="",
        segments=_rows(texts),
        duration=300,
        candidates=[],
        ad_spans=[],
        model_info={"transcript_source": "whisper"},
    )


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a local synthetic proxy and an isolated worker slot."""
    monkeypatch.setenv("CLIPROXYAPI_API_KEY", "test")
    monkeypatch.setattr(shadow, "_SLOT", threading.BoundedSemaphore(1))


def test_targeted_recovery() -> None:
    """Pass only suspect excerpts, with the original transcript indices."""
    with patch("httpx.post", side_effect=[reply(EMPTY), reply(FULL)]) as post:
        spans, info = production_review.select_cuts(
            _rows(READ + ["More discussion"] * 25), 300, [], [], offers=OFFER
        )
    assert [(s.start, s.end) for s in spans] == [(0, 24)]
    assert info["recovery_status"] == "expanded"
    assert info["sponsor_coverage"] == {"Vuori": "covered"}
    body = post.call_args.kwargs["json"]["messages"][-1]["content"]
    assert json.loads(body)["listed_offers"] == OFFER
    assert "sound-alikes" in json.loads(body)["task"]
    assert "private" not in body and len(json.loads(body)["transcript"]) < 28


@pytest.mark.parametrize(
    "rows",
    [
        ["We compared Vuori and Acme.", "How did the pants hold up?", "Vuori was fine."],
        [
            "I pay out of pocket for Vuori.",
            "My subscription is $15.",
            "Visit vuori.com for 20% off.",
        ],
        ["Our sponsor is Vuori.", "Back to the show.", "Visit vuori.com for 20% off."],
        ["We built our first house.", "We built the second later.", "We built it ourselves."],
    ],
)
def test_editorial_negative(rows: list[str]) -> None:
    """Even a positive model reply must be independently corroborated."""
    with patch("httpx.post", side_effect=[reply(EMPTY), reply(FULL)]):
        spans, info = production_review.select_cuts(
            _rows(rows),
            300,
            [],
            [],
            offers=OFFER + sponsor_review.hints([Sponsor(name="Bilt Rewards")]),
        )
    assert info["status"] == "applied" and spans == []


def test_repeated_sponsor() -> None:
    """Finding the first read cannot mask an uncovered second occurrence."""
    r = _result(READ + ["Discussion"] * 18 + READ)
    status, windows = sponsor_review.coverage(r, OFFER, [[0, 24]])
    assert status == {"Vuori": "partial"} and len(windows) == 1
    assert windows[0][1] > 0
    assert sponsor_review.restore_reads(r, OFFER, [], [{"first": 0, "last": 2}], windows) == []


def test_member_read_and_veto() -> None:
    """Restore a verified commercial prefix without expanding into a show appeal."""
    r = _result(
        [
            "Learn from experts.",
            "Get a course membership for $10 from Acme.",
            "Visit acme.com for 15% off.",
            "Our membership also includes bonus shows.",
        ]
    )
    offers = sponsor_review.hints([Sponsor(name="Acme")])
    ranges = [{"first": 0, "last": 3}]
    assert sponsor_review.initial_plan(r, offers, ranges, [[8, 24]]) == [[0, 24]]
    r.model_info["review_vetoes"] = [[0, 5]]
    assert sponsor_review.initial_plan(r, offers, ranges, [[8, 24]]) == [[8, 24]]


def test_directory() -> None:
    """Preserve neutral thanks and avoid joining a gap through a veto."""
    r = _result(
        READ
        + [
            "Thank you for being here today.",
            "You can find all the links, promo codes, and discounts from our partners at example.com slash deals.",
            "These are brands I love and use, so please consider supporting those who support us.",
        ]
    )
    assert sponsor_review.initial_plan(r, OFFER, [], [[0, 24]]) == [[0, 24], [32, 48]]
    r.model_info["review_vetoes"] = [[36, 40]]
    assert sponsor_review.initial_plan(r, OFFER, [], [[0, 24]]) == [[0, 24]]


def test_stalled_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """A late optional response cannot replace a completed primary review."""
    wait = threading.Event()
    monkeypatch.setattr(production_review, "DEADLINE", 1.8)

    def stall(*args: object, **kwargs: object) -> object:
        if not wait.is_set():
            wait.set()
            return shadow.ChatCompletion.model_validate(reply(EMPTY).json())
        threading.Event().wait(2)
        raise TimeoutError

    baseline = [AdSpan(start=0, end=10, confidence=1, reason="baseline")]
    with patch("worker.shadow._request", side_effect=stall):
        cuts, info = production_review.select_cuts(_rows(READ), 300, baseline, [], offers=OFFER)
    assert info["status"] == "applied" and info["recovery_status"] == "timeout" and not cuts
    assert shadow._SLOT.acquire(timeout=2)
    shadow._SLOT.release()


def test_shadow_cache(tmp_path: Path) -> None:
    """Reuse targeted replies offline only with matching inputs."""
    path = tmp_path / "episode.json"
    path.write_text(_result(READ).model_dump_json())
    with patch("httpx.post", side_effect=[reply(EMPTY), reply(FULL)]) as post:
        saved = shadow.compare(path, tmp_path, offers=OFFER)
        assert shadow.compare(path, tmp_path, offers=OFFER, cached_only=True) == saved
        with pytest.raises(FileNotFoundError):
            shadow.compare(path, tmp_path, offers=[], cached_only=True)
    assert post.call_count == 2 and saved["conservative"] == [[0, 24]]


def test_partner_deals_html() -> None:
    """Read multiple deals without importing resource links or headlines."""
    raw = """<h3>Partner Deals</h3><p><a href="https://example.com/go">Trust &amp; Will</a>:&nbsp;Use code SAVE</p>
    <p>Wispr Flow: Free trial</p><p>Resources Mentioned</p><p>Guest: our friend</p>"""
    sponsors = extract_sponsors_with_patterns(raw)
    assert [s.name for s in sponsors] == ["Trust & Will", "Wispr Flow"]
    assert sponsors[0].code == "SAVE" and sponsors[0].url == "https://example.com/go"
    assert sponsors[1].offer == "Free trial"


def test_partner_deals_blank_lines() -> None:
    """Blank lines are common between sponsor entries."""
    sponsors = extract_sponsors_with_patterns(
        "Partner Deals\n\nAlpha: First\n\nBeta: More\n\nBeta: Repeated\nFor all deals, go to: site\nGuest: Person"
    )
    assert [s.name for s in sponsors] == ["Alpha", "Beta"]


@pytest.mark.parametrize(
    "name,spoken",
    [
        ("Wispr Flow", "WhisperFlow"),
        ("Bilt Rewards", "Built"),
        ("Trust & Will", "Trust and Will"),
        ("LMNT", "Element"),
    ],
)
def test_credit_alias(name: str, spoken: str) -> None:
    """An explicit credit and offer can restore a trimmed sponsor introduction."""
    result = _result([f"This episode is brought to you by {spoken}.", "Our listeners get 10% off."])
    offers = sponsor_review.hints([Sponsor(name=name)])
    assert sponsor_review.initial_plan(result, offers, [{"first": 0, "last": 1}], [[8, 16]]) == [
        [0, 16]
    ]


def test_partial_coverage() -> None:
    """The opening and closing mentions can hide an uncut middle."""
    status, windows = sponsor_review.coverage(_result(READ), OFFER, [[0, 8], [16, 24]])
    assert status == {"Vuori": "partial"} and windows


def test_no_extra_call_for_covered_sponsor() -> None:
    """A complete read should need only the independent review."""
    with patch("httpx.post", return_value=reply(FULL)) as post:
        cuts, info = production_review.select_cuts(_rows(READ), 300, [], [], offers=OFFER)
    post.assert_called_once()
    assert cuts and info["sponsor_coverage"] == {"Vuori": "covered"}


def test_recovery_failure_keeps_primary() -> None:
    """A malformed response to a follow-up must retain an unrelated commercial."""
    texts = ["Our sponsor today.", "Buy at example.com.", *READ]
    with patch(
        "httpx.post",
        side_effect=[
            reply('{"ads":[{"first":0,"last":1}]}'),
            reply('{"ads":[{"first":0,"last":99}]}'),
        ],
    ):
        cuts, info = production_review.select_cuts(_rows(texts), 300, [], [], offers=OFFER)
    assert info["status"] == "applied" and info["recovery_status"] == "ValueError"
    assert len(cuts) == 1 and cuts[0].end < 17


def test_shared_code_is_only_a_lead() -> None:
    """A podcast's common discount code does not prove advertiser identity."""
    result = _result(["Our sponsor is OtherCo, use code SAVE.", "Visit example.com for 10% off."])
    assert sponsor_review.initial_plan(result, OFFER, [{"first": 0, "last": 1}], []) == []


@pytest.mark.parametrize(
    "brand,credit,offer",
    [
        ("Bilt Rewards", "Built", "Apply today at join built.com slash hacks."),
        ("LMNT", "Element", "Get a free sample pack at example.com slash L-M-N-T."),
    ],
)
def test_spoken_offer(brand: str, credit: str, offer: str) -> None:
    """A spoken name plus an offer and destination can rescue a model read."""
    offers = sponsor_review.hints([Sponsor(name=brand)])
    rows = [
        f"This episode is brought to you by {credit}.",
        offer,
        "Thank you for being here.",
    ]
    result = _result(rows)
    assert sponsor_review.initial_plan(
        result, offers, [{"first": 0, "last": 2}], []
    ) == [[0, 16]]
    result.segments[0].text = "The things we built were made from an element."
    assert (
        sponsor_review.initial_plan(result, offers, [{"first": 0, "last": 2}], []) == []
    )


def test_policy_pause() -> None:
    """Only a tightly bounded insurance disclaimer may follow the longer pause."""
    result = _result(READ + ["Policies issued by Example Life."])
    result.segments[-1].start += 3.2
    ranges = [{"first": 0, "last": 3}]
    assert sponsor_review.initial_plan(result, OFFER, ranges, []) == [[0, 32]]
    result.segments[-1].text = "Let's talk about insurance."
    assert sponsor_review.initial_plan(result, OFFER, ranges, []) == []


def test_referral_line_only() -> None:
    """Do not remove adjacent points advice or cross an explicit veto."""
    result = _result(
        [
            "The spending threshold matters.",
            "I'll put my referral code in the show notes or you can go to example.com slash deal.",
            "That should take $30 off, which could make you ineligible.",
        ]
    )
    assert sponsor_review.initial_plan(result, OFFER, [], []) == [[8, 16]]
    result.model_info["review_vetoes"] = [[11, 12]]
    assert sponsor_review.initial_plan(result, OFFER, [], []) == []


def test_membership_disclosure() -> None:
    """The funding explanation is distinct from the membership offer."""
    rows = [
        "If you're interested in hearing the rest, become a premium member.",
        "We rely on our members to do this without relying on paid ads.",
        "And in return, we offer exclusive member-only content.",
        "Members receive more than the price of the subscription.",
        "For premium membership benefits visit example.com slash subscribe.",
    ]
    with patch("httpx.post", return_value=reply('{"ads":[{"first":0,"last":4}]}')):
        spans, _ = production_review.select_cuts(_rows(rows), 300, [], [])
    assert [(s.start, s.end) for s in spans] == [(0, 8), (16, 40)]


@pytest.mark.parametrize(
    "rows",
    [
        [
            "Join Club Twit.",
            "You get ad-free access.",
            "Visit twit.tv slash club twit.",
        ],
        ["Support us at example.com by becoming a paid subscriber."],
        [
            "Acast powers the world's best podcasts.",
            "Here's a show that we recommend.",
            "Listen in your podcast app.",
            "The new Whoop is here.",
            "Choose from our memberships.",
            "Join Whoop today.",
        ],
    ],
)
def test_confirmed_membership(rows: list[str]) -> None:
    """A confirmed appeal must stop at unrelated content or a veto."""
    from worker.shadow_protections import _promotion_cuts, conservative_cuts

    end = 8 * len(rows)
    assert _promotion_cuts(_rows(rows)) == [(0, end)]
    assert not _promotion_cuts(_rows([*rows[:-1], "Back to the show.", rows[-1]]))
    result = _result(rows)
    result.model_info["review_vetoes"] = [[0, end]]
    span = AdSpan(start=0, end=end, confidence=1, reason="shadow")
    assert not conservative_cuts(result, [span])


def test_recorded_membership_pre_roll() -> None:
    """The established recorded-spot rule still requires two matching codes."""
    from worker.shadow_protections import _house_reads

    rows = _rows(
        [
            "Hi, it's our holiday sale.",
            "Save 10% on a membership for ad-free shows.",
            "Use promo code WINTER.",
            "Visit example.com slash club.",
            "Use promo code WINTER.",
        ]
    )
    vetoes = [AdSpan(start=0, end=120, confidence=0, reason="opening")]
    assert _house_reads(rows, vetoes) == [(0, 40)]
    rows[-1].text = "Use promo code SPRING."
    assert not _house_reads(rows, vetoes)


def test_fora_investor_read() -> None:
    """The investment must match both the opening credit and the final offer."""
    offers = sponsor_review.hints([Sponsor(name="Fora")])
    rows = [
        "This episode is brought to you by Forra.",
        "Full disclosure, I'm also an investor in Forra.",
        "Become a Fora advisor today at foratravel.com slash listeners.",
        "That's F-O-R-A-Travel.com slash listeners.",
        "Thank you for being here today.",
    ]
    ranges = [{"first": 0, "last": 4}]
    assert sponsor_review.initial_plan(_result(rows), offers, ranges, []) == [[0, 32]]
    for index, text in [
        (0, "I've been reading about Fora."),
        (1, "Full disclosure, I'm an investor in a competitor."),
        (1, "Full disclosure, I'm an investor in Fora. Back to the show."),
        (2, "I became a Fora advisor last year."),
        (3, "Here is what I learned."),
    ]:
        changed = rows.copy()
        changed[index] = text
        assert sponsor_review.initial_plan(_result(changed), offers, ranges, []) == []
    result = _result(rows)
    result.model_info["review_vetoes"] = [[10, 11]]
    assert sponsor_review.initial_plan(result, offers, ranges, []) == []


def test_patreon_caveat() -> None:
    """Exclude donation caveats and neutral platform mentions."""
    from worker.shadow_protections import _promotion_cuts

    pitch = "Visit patreon.com/slash show to get ad-free episodes and early access."
    rows = [pitch, "Only donate if you can afford it."]
    assert _promotion_cuts(_rows(rows)) == [(0, 8)]
    assert not _promotion_cuts(_rows(["Don't " + pitch]))
    assert not _promotion_cuts(
        _rows(["We compared Patreon.com/show and other platforms."])
    )


def test_club_signup_confirmation() -> None:
    """Similar sounds need an actual club address and benefits."""
    from worker.shadow_protections import _promotion_cuts

    rows = [
        "Join Club Twitch.",
        "You get ad free versions and access to our Discord.",
        "Find out more at twit.tv slash clubtwit.",
    ]
    assert _promotion_cuts(_rows(rows)) == [(0, 24)]
    rows[-1] = "Find out more on Twitch."
    assert not _promotion_cuts(_rows(rows))


def test_club_programming() -> None:
    """A repeated signup link must not bridge discussion of unrelated news."""
    from worker.shadow_protections import _promotion_cuts

    rows = [
        "For ad-free shows join our club at twit.tv/slash club twit.",
        "Check out our special feeds.",
        "We have a feed that covers our club shows.",
        "You get access to our Discord.",
        "Join the club at twit.tv slash club twit.",
        "We would love to have you.",
    ]
    assert _promotion_cuts(_rows(rows)) == [(0, 48)]
    rows[2] = "The company announced a new product yesterday."
    assert not _promotion_cuts(_rows(rows))


def test_banking_disclaimer() -> None:
    """Require both legal lines and the preceding advertiser's domain."""
    from worker.shadow_protections import _after_url

    rows = _rows(
        [
            "Again, mercury.com.",
            "Mercury is a fintech company, not an FDIC insured bank.",
            "Banking services provided through Example Bank, member FDIC.",
            "I use another bank.",
        ]
    )
    assert _after_url(rows, 0, {"mercury.com"}) == 24
    assert _after_url(rows, 0, {"different.com"}) == 8
    assert _after_url(rows[:2], 0, {"mercury.com"}) == 8


def test_code_matches_destination() -> None:
    """Allow inconsistent spaces only when the advertised code agrees."""
    from worker.shadow_protections import _after_url

    rows = _rows(["Again, example.com slash myshow.", "The code is My Show."])
    assert _after_url(rows, 0, {"example.com"}) == 16
    rows[-1].text = "The code is another show."
    assert _after_url(rows, 0, {"example.com"}) == 8
