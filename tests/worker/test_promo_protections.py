"""Regression cases for spoken offers and sponsor transitions."""

import pytest

from adnihilator.models import AdSpan, DetectionResult, TranscriptSegment, WordTimestamp
from worker.shadow_protections import conservative_cuts


def _review(
    texts: list[str],
    *,
    proposed: bool = True,
    veto: bool = False,
    words: list[tuple[str, float, float]] | None = None,
) -> list[list[float]]:
    rows = [
        TranscriptSegment(index=i, text=t, start=i * 3, end=i * 3 + 3) for i, t in enumerate(texts)
    ]
    if words:
        rows[0].words = [WordTimestamp(word=w, start=a, end=b, probability=1) for w, a, b in words]
    duration = rows[-1].end
    result = DetectionResult(
        audio_path="",
        duration=duration,
        segments=rows,
        candidates=[],
        ad_spans=[],
        model_info={"review_vetoes": [[3, 5]] if veto else []},
    )
    spans = [AdSpan(start=0, end=duration, reason="review", confidence=1, sources=["shadow"])]
    return conservative_cuts(result, spans if proposed else [])


@pytest.mark.parametrize("discount", ["Save 10% on", "Take 20% off"])
def test_recorded_spot(discount: str) -> None:
    """Match repeated codes, leaving the subsequent introduction intact."""
    lines = [
        "Hi, this is Alex.",
        f"{discount} your annual membership.",
        "Use the promo code SPRING.",
        "Get all the shows ad-free.",
        "Visit example.tv slash subscribers.",
        "Use the promo code SPRING.",
        "Our guest today is a science writer.",
    ]
    assert _review(lines) == [[0, 18]]
    lines[5] = "Use the promo code FALL."
    assert _review(lines) != [[0, 18]]
    lines[5] = lines[2]
    lines[4] = "Listener survey"
    assert _review(lines) != [[0, 18]]


def test_club_discussion() -> None:
    """Do not absorb financial news, questions, replies or surveys."""
    lines = [
        "Our revenue fell last year.",
        "I invite you to join our club.",
        "You get ad-free versions of our shows.",
        "You get access to the club Discord.",
        "Visit example.tv slash club today.",
        "What are you building?",
        "I made a new deck.",
        "Take our listener survey.",
    ]
    assert _review(lines) == [[3, 15]]
    assert (
        _review(
            ["Thanks to our members.", "Our revenue increased.", "Visit example.tv slash club."]
        )
        == []
    )


@pytest.mark.parametrize("path", [" slash ", " forward slash ", "/"])
def test_member_perks(path: str) -> None:
    """Keep the funding disclosure and program announcement between appeals."""
    assert _review(
        [
            "Our members support this show.",
            "We provide member-only content.",
            "You get more than the price of the subscription.",
            f"For premium membership visit example.com{path}subscribe.",
            "We publish this Friday.",
            "Go to Patreon.com slash example to get the review early.",
            "The review will be public soon.",
        ]
    ) == [[3, 12]]


@pytest.mark.parametrize(
    "closing,expected",
    [
        (["One more time.com slash tech.", "A C M E slash tech."], 18),
        (["One more time.com slash tech.", "A C M E slash other."], 12),
        (["Acme.com slash tech.com slash tech."], 15),
        (["Please enjoy responsibly.", "Must be 21 plus."], 18),
        (["Your users are counting on you.", "Acme.com."], 18),
        (["Your users are counting on you.", "Another topic."], 12),
    ],
)
def test_short_sponsor_close(closing: list[str], expected: int) -> None:
    """Extend only through supported copy, with a bounded closing line."""
    assert _review(
        [
            "Our sponsor is Acme.",
            "Try the product.",
            "Visit acme.com slash tech.",
            "Acme.com slash tech.",
            *closing,
            "This is my personal opinion.",
        ]
    ) == [[0, expected]]


def test_detached_punctuation() -> None:
    """A stray period should not erase the end of the preceding sentence."""
    lines = ["Our sponsor today.", "Visit Acme today.", "Save on every order."]
    assert _review(lines, words=[(".", 0, 0.1), (" Our", 2, 2.3)]) == [[2, 9]]
    assert _review(lines, words=[(".", 0, 0.1), (" Mismatch", 2, 2.3)]) == [[0, 9]]


def test_merchandise() -> None:
    """An independent store cut requires a matched offer without vetoes."""
    lines = [
        "A listener sent a picture.",
        "Go to North Bay for holiday deals.",
        "We have shirts and hoodies at North Bay.",
        "NorthBay.com.",
        "On to the news.",
    ]
    assert _review(lines, proposed=False) == [[3, 12]]
    assert _review(lines, proposed=False, veto=True) == []
    lines[3] = "Example.com."
    assert _review(lines, proposed=False) == []
    lines[3] = "NorthBay.com."
    lines.insert(2, "Back to the show.")
    assert _review(lines, proposed=False) == []


def test_mixed_handoff() -> None:
    """Respect a verified word boundary even with floating point noise."""
    lines = [
        "First the news, but now let me tell you about our sponsor.",
        "We recommend Acme.",
        "Visit acme.com.",
    ]
    words = [
        ("First", 0, 0.3),
        (" the", 0.3, 0.6),
        (" news", 0.6, 0.9),
        (",", 0.9, 1.00000000001),
        (" but", 1, 1.1),
    ]
    assert _review(lines, words=words) == [[1, 9]]
    words[-1] = (" but", 0.8, 1.1)
    assert _review(lines, words=words) == [[0, 9]]
