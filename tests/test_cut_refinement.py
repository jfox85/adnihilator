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
        for line in (
            "Hello, everyone, and welcome to The Show.",
            "Sam, before we get to our review of this book...",
            "All right, guys, we're running a little long.",
            "Many, many thanks to our guest today.",
        ):
            original = cut(0, 80)
            result = refine_cuts(
                [original],
                [
                    segment(0, "Today's show is brought to you by Example."),
                    segment(35, "Get started at example.com"),
                    segment(40, line),
                    segment(50, "Read my stories at mysite.com"),
                ],
            )
            assert result[0].end == 40
            assert original.end == 80

    def test_no_cut_change_without_pitch_or_inside_ad(self) -> None:
        """Greeting alone and sponsor thanks are weak evidence."""
        spans = [cut(0, 70)]
        assert refine_cuts(spans, [segment(25, "Hello and welcome to my shop")]) == spans
        assert (
            refine_cuts(
                spans,
                [
                    segment(20, "Visit example.com"),
                    segment(25, "Many thanks to our sponsor Example."),
                ],
            )
            == spans
        )


def spot(start: float) -> list[TranscriptSegment]:
    """Build a multi-line commercial with a specific offer."""
    return [
        segment(start, "You can now get the full product delivered directly to your home."),
        segment(
            start + 5, "Pick your delivery date and choose your favorite colors from our catalog."
        ),
        segment(start + 10, "Save on your first order when you use promo code garden."),
        segment(start + 15, "Visit example.com for details."),
    ]


class TestRepeatedCopy:
    """Only repeat a confirmed commercial with independent local evidence."""

    def test_recovers_repeat_with_asr_variation(self) -> None:
        """Match the local timing without copying the source cut length."""
        second = spot(200)
        second[1].text = second[1].text.replace("colors", "colours")
        lines = spot(0) + [segment(25, "A different commercial.")] + second
        spans = refine_cuts([cut(0, 30)], lines)
        assert [(s.start, s.end) for s in spans] == [(0, 30), (200, 220)]
        assert refine_cuts(spans, lines) == spans

    def test_no_unapproved_seed_or_repeated_editorial(self) -> None:
        """Repeated shows and low confidence cuts cannot seed new deletions."""
        low = cut(0, 20).model_copy(update={"confidence": 0.2})
        lines = spot(0) + spot(200)
        assert refine_cuts([low], lines) == [low]
        for line in lines:
            line.text = line.text.replace("promo code", "our blog")
        assert refine_cuts([cut(0, 20)], lines) == [cut(0, 20)]

    def test_never_bridge_unmatched_editorial(self) -> None:
        """Two pieces of a spot cannot authorize deleting discussion between."""
        lines = spot(0) + spot(200)
        lines[5] = segment(205, "My take on this week's news.")
        assert refine_cuts([cut(0, 20)], lines) == [cut(0, 20)]


def read() -> list[TranscriptSegment]:
    """Build a continuous verified sponsor read with a closing offer."""
    return [
        segment(0, "This episode is brought to you by Garden Club.", 10),
        *[
            segment(
                t,
                "Garden Club keeps plants blooming."
                if t % 40 == 0
                else "Our customers get a new plant at no extra cost.",
                10,
            )
            for t in range(10, 150, 10)
        ],
        segment(150, "Save $20 on your order at gardenclub.com/show.", 10),
    ]


class TestContinuousRead:
    """Require matching commercial evidence throughout a long read."""

    def test_recovers_middle_only_between_two_approved_edges(self) -> None:
        """Don't extend past either approved fragment."""
        spans = [cut(0, 25), cut(145, 160)]
        assert [(s.start, s.end) for s in refine_cuts(spans, read())] == [(0, 160)]
        assert refine_cuts(spans[:1], read()) == spans[:1]

    def test_preserve_separate_reads(self) -> None:
        """Missing speech, different offers, and intervening discussion veto recovery."""
        spans = [cut(0, 25), cut(145, 160)]
        for i, text in [
            (6, "Welcome back to the show."),
            (7, "This episode is sponsored by Another Brand."),
            (15, "Save $20 at another.com"),
        ]:
            lines = read()
            lines[i].text = text
            assert refine_cuts(spans, lines) == spans
        assert refine_cuts(spans, read()[:4] + read()[10:]) == spans


class TestVetoes:
    """New evidence must never expand through rejected cuts."""

    def test_skips_rejected_repeat_and_read_gap(self) -> None:
        """A rejected candidate inside a proposed expansion wins."""
        seed = [cut(0, 20)]
        assert refine_cuts(seed, spot(0) + spot(200), vetoes=[cut(202, 211)]) == seed
        edges = [cut(0, 25), cut(145, 160)]
        assert refine_cuts(edges, read(), vetoes=[cut(50, 70)]) == edges

    def test_no_copy_with_untranscribed_hole(self) -> None:
        """Unrecognized audio could contain unrelated editorial material."""
        lines = spot(200)
        for line in lines[2:]:
            line.start += 20
            line.end += 20
        assert refine_cuts([cut(0, 20)], spot(0) + lines) == [cut(0, 20)]

    def test_sponsor_as_topic(self) -> None:
        """Repeated sponsor name during an interview cannot bridge cuts."""
        lines = read()
        for line in lines[1:-1]:
            if "customers" in line.text:
                line.text = "We discuss how to run a business."
        edges = [cut(0, 25), cut(145, 160)]
        assert refine_cuts(edges, lines) == edges

    def test_mixed_line(self) -> None:
        """Don't delete a mixed host and ad segment."""
        lines = spot(200)
        lines[2].text += " Back to Jim."
        assert refine_cuts([cut(0, 20)], spot(0) + lines) == [cut(0, 20)]

    def test_snap_and_multi_ad(self) -> None:
        """Don't pad across a host boundary or strand another sponsor."""
        from adnihilator.splice import _snap_span_to_transcript

        lines = [segment(35, "Visit example.com"), segment(40, "Hello and welcome to the show")]
        spans = [cut(0, 80)]
        trimmed = refine_cuts(spans, lines)
        assert _snap_span_to_transcript(trimmed[0], lines, 120).end <= 40
        assert refine_cuts(spans, lines + [segment(50, "Sponsored by Beta.")]) == spans

    def test_do_not_bridge_across_subthreshold_cut(self) -> None:
        """Keep weak proposals inside gaps as exclusions."""
        low = cut(40, 120).model_copy(update={"confidence": 0.2})
        spans = [cut(0, 25), low, cut(145, 160)]
        assert refine_cuts(spans, read()) == spans

    def test_malformed_read_and_mixed_intro(self) -> None:
        """An oversized segment or editorial lead-in cannot expand a cut."""
        edges = [cut(0, 25), cut(145, 160)]
        lines = read()
        lines[4].end = 199
        assert refine_cuts(edges, lines) == edges
        lines = spot(200)
        lines[0].text = "Anyway. " + lines[0].text
        assert refine_cuts([cut(0, 20)], spot(0) + lines)[1].start == 205


class TestReviewedBoundaries:
    """Only strong independent evidence may authorize a longer deletion."""

    @staticmethod
    def _read() -> list[TranscriptSegment]:
        return [
            segment(0, "This episode of Example is brought to you by Garden Club."),
            segment(5, "Choose a plan that fits your garden."),
            segment(10, "Garden Club delivers your plants."),
            segment(15, "Garden Club gives you free shipping."),
            segment(20, "Save time when you order today."),
            segment(25, "Visit gardenclub.com for your first box."),
            segment(30, "You're listening to our show."),
        ]

    def test_recovers_matching_opening_and_pins_start(self) -> None:
        """Preserve the host immediately before a cut, including after snapping."""
        from adnihilator.splice import plan_cuts

        lines = self._read()
        for line in lines:
            line.start += 5
            line.end += 5
        spans = refine_cuts([cut(25, 35)], [segment(0, "Before the break.")] + lines)
        assert spans[0].start == 5 and "anchored_intro" in spans[0].sources
        assert plan_cuts(spans, 60, lines)[0].start == 5
        assert refine_cuts(spans, lines) == spans

    def test_guarded_expansion(self) -> None:
        """Vetoes, gaps, discussion, mixed introductions and unrelated URLs win."""
        seed = [cut(20, 30)]
        assert refine_cuts(seed, self._read(), vetoes=[cut(8, 9)]) == seed
        weak = cut(3, 5).model_copy(update={"confidence": 0.25})
        assert refine_cuts([weak, *seed], self._read()) == [weak, *seed]
        for index, text in (
            (0, "That's the news. This episode is brought to you by Garden Club."),
            (1, "We're back from the break with Garden Club."),
            (1, "This show is sponsored by another brand."),
            (2, "Here are some tips about flowers."),
            (5, "Visit mygardenclub.com for details."),
            (5, "I read the comments on gardenclub.com."),
        ):
            lines = self._read()
            lines[index].text = text
            assert refine_cuts(seed, lines) == seed
        assert refine_cuts(seed, self._read()[0:1] + self._read()[2:]) == seed
        for overrides in ({"confidence": .7}, {"sources": ["keywords"]}):
            spans = [seed[0].model_copy(update=overrides)]
            assert refine_cuts(spans, self._read()) == spans

    def test_weak_keyword_and_release_note(self) -> None:
        """A second source or explicit pitch changes the evidence."""
        weak = cut(0, 40).model_copy(update={"sources": ["keywords"], "confidence": .35})
        assert refine_cuts([weak], self._read()) == []
        for overrides in ({"confidence": .4}, {"sources": ["keywords", "gemini"]}):
            accepted = weak.model_copy(update=overrides)
            assert refine_cuts([accepted], self._read()) == [accepted]
        note = segment(0, "Available next week in cinemas and on video on demand.")
        assert refine_cuts([cut(0, 5)], [note]) == []
        note.text += " Use code FILM for 30% off."
        assert refine_cuts([cut(0, 5)], [note]) == [cut(0, 5)]

    def test_bookended_feature(self) -> None:
        """Separate the two credits and preserve both sides of the commentary."""
        from adnihilator.splice import plan_cuts

        lines = [
            segment(0, "Now for today's big question brought to you by Example."),
            segment(5, "Example makes everything easy."),
            segment(10, "I think the best answer is something else.", 20),
            segment(30, "Today's big question was brought to you by Example."),
            segment(35, "Visit example.com."),
        ]
        spans = refine_cuts([cut(0, 40)], lines)
        assert [(s.start, s.end) for s in plan_cuts(spans, 40, lines)] == [(0, 10), (30, 40)]
        assert refine_cuts(spans, lines) == spans
        lines[3].text = "Today's big question was brought to you by Another."
        assert refine_cuts([cut(0, 40)], lines) == [cut(0, 40)]

    def test_host_returns_after_partial_closer(self) -> None:
        """An estimated cut may start inside the last line of the pitch."""
        lines = [
            segment(0, "Full terms at example.com."),
            segment(10, "We're gonna start by talking about our guest."),
        ]
        assert refine_cuts([cut(1, 40)], lines)[0].end == 10
        lines.append(segment(20, "Our next sponsor is Example."))
        assert refine_cuts([cut(1, 40)], lines) == [cut(1, 40)]
