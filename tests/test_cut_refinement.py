"""Regression tests for transcript evidence after parallel detection."""

from adnihilator.cut_refinement import refine_cuts
from adnihilator.models import AdSpan, TranscriptSegment


def segment(start: float, text: str, length: float = 5) -> TranscriptSegment:
    """Build one timed line."""
    return TranscriptSegment(index=int(start), start=start, end=start + length, text=text)


def cut(start: float, end: float) -> AdSpan:
    """Build an approved cut."""
    return AdSpan(start=start, end=end, confidence=0.95, reason="pitch", sources=["gemini"])


class TestEditorialReturn:
    """Protect the first line after a commercial."""

    def test_stop_at_host_return(self) -> None:
        """A guest's own URL cannot extend a preceding commercial."""
        for line in ("Hello, everyone, and welcome to The Show.",
                     "Sam, before we get to our review of this book...",
                     "All right, guys, we're running a little long.",
                     "Many, many thanks to our guest today."):
            original = cut(0, 80)
            result = refine_cuts([original], [
                segment(0, "Today's show is brought to you by Example."),
                segment(35, "Get started at example.com"),
                segment(40, line),
                segment(50, "Read my stories at mysite.com"),
            ])
            assert result[0].end == 40
            assert original.end == 80

    def test_no_cut_change_without_pitch_or_inside_ad(self) -> None:
        """Greeting alone and sponsor thanks are weak evidence."""
        spans = [cut(0, 70)]
        assert refine_cuts(spans, [segment(25, "Hello and welcome to my shop")]) == spans
        assert refine_cuts(spans, [
            segment(20, "Visit example.com"),
            segment(25, "Many thanks to our sponsor Example."),
        ]) == spans
