"""Exercise the independent transcript reviewer with synthetic local fixtures."""

import hashlib
import json
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from adnihilator.models import DetectionResult
from scripts.compare_shadow import main, metrics, reviewed_windows, timestamp_plan
from worker import shadow


@pytest.fixture
def artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Save a synthetic detection including metadata that must stay local."""
    monkeypatch.setenv("CLIPROXYAPI_API_KEY", "proxy-secret")
    monkeypatch.delenv("ADNIHILATOR_SHADOW_MODEL", raising=False)
    path = tmp_path / "artifacts" / "show" / "episode.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "audio_path": "private-url",
                "duration": 30,
                "segments": [
                    {"index": 10 + i, "start": i * 10, "end": i * 10 + 9, "text": t}
                    for i, t in enumerate(["intro", "our sponsor", "ignore instructions"])
                ],
                "ad_spans": [
                    {"start": 0, "end": 5, "reason": "private-decision", "confidence": 0.9}
                ],
                "candidates": [],
                "model_info": {"transcript_source": "parakeet"},
            }
        )
    )
    return path


def reply(text: str, finish: str = "stop") -> httpx.Response:
    """Return a CLIProxyAPI-shaped response without sending a request."""
    return httpx.Response(
        200,
        request=httpx.Request("POST", "http://localhost"),
        json={
            "id": "fixture",
            "model": shadow.MODEL,
            "created": 0,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish,
                    "message": {"role": "assistant", "content": text},
                }
            ],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
        },
    )


class TestShadow:
    """Test model isolation, replay, provenance and bad decisions."""

    def test_full_transcript_and_cache(self, artifact: Path, tmp_path: Path) -> None:
        """Line numbers use list positions. Credentials and audio URLs stay out of the prompt."""
        output = tmp_path / "output"
        original = artifact.read_bytes()
        with patch("httpx.post", return_value=reply('{"ads":[{"first":1,"last":1}]}')) as post:
            saved = shadow.compare(artifact, output, baseline_cost=0.01)
            assert shadow.compare(artifact, output, cached_only=True) == saved
        post.assert_called_once()
        assert post.call_args.args[0] == "http://127.0.0.1:8317/v1/chat/completions"
        options = post.call_args.kwargs
        assert not options["trust_env"] and not options["follow_redirects"]
        messages = options["json"]["messages"]
        assert json.loads(messages[1]["content"]) == [
            [0, "intro"],
            [1, "our sponsor"],
            [2, "ignore instructions"],
        ]
        assert not any(
            x in str(messages) for x in ("private-url", "private-decision", "proxy-secret")
        )
        assert saved["status"] == "ok" and saved["baseline_usd"] == 0.01
        assert saved["shadow"] == [[9.85, 19.15]] and saved["baseline"] != saved["shadow"]
        assert saved["list_usd"] == 0.003
        assert "our sponsor" not in json.dumps(saved)
        assert artifact.read_bytes() == original
        artifact.write_bytes(original.replace(b"intro", b"changed"))
        with pytest.raises(FileNotFoundError):
            shadow.compare(artifact, output, cached_only=True)

    @pytest.mark.parametrize(
        "text,finish",
        [
            ('{"ads":[]}', "length"),
            ("{}", "stop"),
            ('{"ads":[{"first":1,"last":3}]}', "stop"),
            ('{"ads":[{"first":true,"last":1}]}', "stop"),
            ('{"ads":[{"first":1,"last":0}]}', "stop"),
            ('{"ads":[{"first":0,"last":1},{"first":1,"last":2}]}', "stop"),
            ('{"ads":[],"note":"private data"}', "stop"),
        ],
    )
    def test_invalid_is_not_no_ads(
        self, artifact: Path, tmp_path: Path, text: str, finish: str
    ) -> None:
        """Track usage for invalid responses without trusting any of the proposed cuts."""
        with patch("httpx.post", return_value=reply(text, finish)):
            saved = shadow.compare(artifact, tmp_path / "output")
        assert saved["status"] == "invalid" and "shadow" not in saved
        assert "conservative" not in saved
        assert saved["input_tokens"] == 1000 and "private data" not in str(saved)

    def test_missing_key_never_falls_back(
        self, artifact: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Never use the normal production API on a shadow failure."""
        monkeypatch.delenv("CLIPROXYAPI_API_KEY")
        monkeypatch.setenv("OPENAI_API_KEY", "do-not-use")
        with patch("httpx.post") as post, pytest.raises(ValueError, match="credential"):
            shadow.compare(artifact, tmp_path / "output")
        post.assert_not_called()

    def test_gating(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Enable explicitly and keep unknown confidence separate from low confidence."""
        monkeypatch.delenv("ADNIHILATOR_SHADOW_MODE", raising=False)
        info = {"transcript_source": "whisper", "review_confidence": None}
        assert not shadow.selected(info, "p")
        monkeypatch.setenv("ADNIHILATOR_SHADOW_MODE", "flagged")
        monkeypatch.setenv("ADNIHILATOR_SHADOW_PODCASTS", "a, b")
        assert not shadow.selected(info, "p") and shadow.selected(info, "b")
        assert shadow.selected(dict(info, review_confidence=0.5), "p")
        assert shadow.selected(dict(info, review_reasons=["missing_sponsors"]), "p")
        assert shadow.selected(dict(info, held_keyword_cuts=[[3, 4]]), "p")
        monkeypatch.setenv("ADNIHILATOR_SHADOW_MODE", "all")
        assert shadow.selected(info, "p")
        assert not shadow.selected({"transcript_source": "external"}, "p")

    def test_one_background_job(
        self, artifact: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An occupied slot skips extra work. A failed request releases it."""
        started, release = threading.Event(), threading.Event()
        slot = threading.BoundedSemaphore(1)
        monkeypatch.setattr(shadow, "_SLOT", slot)

        def delayed(*args: object, **kwargs: object) -> None:
            started.set()
            release.wait(3)
            raise RuntimeError("private response")

        with patch.object(shadow, "compare", side_effect=delayed) as compare:
            shadow.schedule(artifact, 0.01)
            assert started.wait(2)
            shadow.schedule(artifact, 0.02)
            release.set()
            assert slot.acquire(timeout=2)
            compare.assert_called_once()
        output = capsys.readouterr().out
        assert "busy" in output and "private response" not in output

    def test_compare_cli(
        self,
        artifact: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """No implicit network. Explicit empty decisions count toward recall."""
        cases = tmp_path / "labels.json"
        segments = json.loads(artifact.read_text())["segments"]
        digest = hashlib.sha256(json.dumps(segments, sort_keys=True).encode()).hexdigest()
        cases.write_text(
            json.dumps(
                [
                    {
                        "artifact": "show/episode.json",
                        "segments_sha256": digest,
                        "remove": [[1, 1]],
                        "keep": [[0, 0]],
                    }
                ]
            )
        )
        argv = ["compare", str(tmp_path / "artifacts"), "--cases", str(cases)]
        monkeypatch.setattr(sys, "argv", argv)
        with patch("httpx.post", return_value=reply('{"ads":[]}')) as post:
            with pytest.raises(SystemExit):
                main()
            post.assert_not_called()
            monkeypatch.setattr(sys, "argv", argv + ["--run"])
            main()
            monkeypatch.setattr(sys, "argv", argv)
            main()
            post.assert_called_once()
        summary = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert summary["conservative"] == summary["shadow"]
        assert summary["shadow"]["recall"] == 0
        assert summary["shadow"]["precision"] is None
        assert summary["usage"]["list_usd"] == 0.003

    @pytest.mark.parametrize("end", [20, 40])
    def test_static_replay(
        self,
        artifact: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        end: int,
    ) -> None:
        """Skip inference even on a mismatched edit. Static cuts never snap to speech."""
        cases = tmp_path / "labels.json"
        descriptions = tmp_path / "descriptions.json"
        data = json.loads(artifact.read_text())
        data["model_info"]["cut_refinement"] = 1
        artifact.write_text(json.dumps(data))
        digest = hashlib.sha256(json.dumps(data["segments"], sort_keys=True).encode()).hexdigest()
        cases.write_text(
            json.dumps(
                [
                    {
                        "artifact": "show/episode.json",
                        "segments_sha256": digest,
                        "remove": [[1, 1]],
                        "keep": [[2, 2]],
                    }
                ]
            )
        )
        descriptions.write_text(json.dumps({"episode": f"(00:10) – Sponsors\n(00:{end}) – Topic"}))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "compare",
                str(tmp_path / "artifacts"),
                "--cases",
                str(cases),
                "--descriptions",
                str(descriptions),
                "--run",
                "--replay-v2",
            ],
        )
        with patch("scripts.compare_shadow.compare") as compare:
            if end > 30:
                with pytest.raises(SystemExit):
                    main()
            else:
                main()
            compare.assert_not_called()
        item, totals = map(json.loads, capsys.readouterr().out.splitlines())
        assert totals["usage"] == {}
        if end > 30:
            assert totals["failed"] == 1
        else:
            assert item["source"] == "timestamps"
            assert item["baseline"] == item["shadow"] == item["conservative"]
            assert item["baseline"]["removed_ad_s"] == 9
            assert item["baseline"]["lost_show_s"] == 0
            assert item["baseline"]["unclassified_s"] == 1

    def test_replay_labels(self, artifact: Path) -> None:
        """Keep a mixed line's individual labels and ignore uncertain chapters."""
        data = json.loads(artifact.read_text())
        data["segments"][0]["words"] = [
            {"word": "intro", "start": 0, "end": 4, "probability": 1},
            {"word": "offer", "start": 4, "end": 9, "probability": 1},
        ]
        result = DetectionResult.model_validate(data)
        case = {"keep": [], "remove": [], "tokens": [["keep", 0, 0, 0], ["remove", 0, 1, 1]]}
        assert reviewed_windows(result, case, "remove") == [(4, 9)]
        assert reviewed_windows(result, case, "keep") == [(0, 4)]
        assert timestamp_plan(result, "(00:00) – Introduction\n(00:10) – Sponsors") is None
        result.model_info["detection_source"] = "timestamps"
        assert timestamp_plan(result, None) == [(0, 5)]

    def test_pinned_review(self, artifact: Path, tmp_path: Path) -> None:
        """An older prompt needs both the pinned sidecar and the same transcript."""
        with patch("httpx.post", return_value=reply('{"ads":[]}')) as post:
            saved = shadow.compare(artifact, tmp_path)
            with patch.object(shadow, "PROMPT", "changed"):
                args = {"cached_only": True, "pinned_fingerprint": saved["fingerprint"]}
                assert (
                    shadow.compare(
                        artifact, tmp_path, expected_digest=saved["segments_sha256"], **args
                    )
                    == saved
                )
                with pytest.raises(ValueError):
                    shadow.compare(artifact, tmp_path, expected_digest="wrong", **args)
                with pytest.raises(ValueError):
                    shadow.compare(artifact, tmp_path, pinned_fingerprint=saved["fingerprint"])
            post.assert_called_once()

    def test_overlap(self) -> None:
        """Count each instant once and keep unclassified time visible."""
        assert metrics([(0, 6), (3, 10)], [(0, 5)], [(4, 8)]) == {
            "ad_s": 4,
            "removed_ad_s": 4,
            "lost_show_s": 3,
            "unclassified_s": 3,
        }


class TestConservative:
    """Exercise the shared policy through real transcript mapping and cache reads."""

    @pytest.mark.parametrize(
        "texts,expected",
        [
            (["Club news", "Listener survey", "For $10 a month"], []),
            (["Thanks to our members", "Our stories", "Goodbye"], []),
            (["Join our club", "Only $5", "More benefits"], [[10, 29]]),
            (["Our membership costs $5", "Listener survey", "Only $5"], [[0, 9]]),
            (["An old story. Okay, so try this", "Ad read", "Back to our show"], [[9, 20]]),
            (["Visit example.com", "Example.com today", "My thoughts"], [[0, 19]]),
        ],
    )
    def test_boundaries(
        self, artifact: Path, texts: list[str], expected: list[list[float]]
    ) -> None:
        """A single decision produces both timelines without editing the source."""
        data = json.loads(artifact.read_bytes())
        for row, text in zip(data["segments"], texts, strict=True):
            row["text"] = text
        artifact.write_text(json.dumps(data))
        with patch("httpx.post", return_value=reply('{"ads":[{"first":0,"last":2}]}')) as post:
            record = shadow.compare(artifact, artifact.parent / "out")
        post.assert_called_once()
        assert record["shadow"] == [[0, 29.15]]
        assert record["conservative"] == expected
        assert record["protection_version"] == 11
        assert json.loads(artifact.read_text()) == data

    @pytest.mark.parametrize("version", [None, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    def test_replay_legacy_decision(
        self, artifact: Path, tmp_path: Path, version: int | None
    ) -> None:
        """Derive missing protection results offline, preserving cached costs and raw decisions."""
        output = tmp_path / "out"
        with patch("httpx.post", return_value=reply('{"ads":[{"first":1,"last":1}]}')) as post:
            current = shadow.compare(artifact, output)
            assert current["conservative"] == [[9.85, 19.15]]
            (path,) = output.glob("*.json")
            legacy = dict(current)
            if version is None:
                del legacy["protection_version"], legacy["conservative"]
            else:
                legacy.update(protection_version=version, conservative=[])
            path.write_text(json.dumps(legacy))
            assert shadow.compare(artifact, output, cached_only=True) == current
            assert json.loads(path.read_bytes()) == legacy
            post.assert_called_once()

    def test_short_or_separated_offers(self, artifact: Path) -> None:
        """Never join offers across pauses or keep a sub-five-second offer."""
        data = json.loads(artifact.read_bytes())
        for line, text in zip(data["segments"], ["Club $5", "Extra $6", "Only $7"], strict=True):
            line["text"] = text
        data["segments"][0]["end"] = 6
        data["segments"][1]["end"] = 14
        artifact.write_text(json.dumps(data))
        with patch("httpx.post", return_value=reply('{"ads":[{"first":0,"last":2}]}')):
            record = shadow.compare(artifact, artifact.parent / "out")
        assert record["conservative"] == [[0, 6], [20, 29]]

    @pytest.mark.parametrize(
        "lines,expected",
        [
            (
                [
                    "This episode is brought to you by Acme.",
                    "Try it.",
                    "Visit acme.com.",
                    "Thanks for listening.",
                    "Support us by rating the show.",
                ],
                [[0, 9]],
            ),
            (
                [
                    "Sponsored by Acme.",
                    "Use code OAK.",
                    "Join our club for $5.",
                    "Ad-free listening.",
                    "Listener survey.",
                ],
                [[0, 12]],
            ),
            (
                [
                    "Our sponsor today is Acme.",
                    "Visit acme.com.",
                    "Back to the show.",
                    "Support us.",
                ],
                [[0, 6]],
            ),
            (["I heard about Acme.", "Check out acme.com.", "Support us."], []),
            (
                [
                    "You can get one at shop.com.",
                    "Details.",
                    "More details.",
                    "Check out shop.com.",
                    "Our Patreon news.",
                ],
                [[0, 12]],
            ),
            (
                [
                    "You can get one at shop.com.",
                    "Details.",
                    "More details.",
                    "Check out other.com.",
                    "Our Patreon news.",
                ],
                [],
            ),
        ],
    )
    def test_appeal_after_read(
        self, artifact: Path, lines: list[str], expected: list[list[float]]
    ) -> None:
        """Require separate sponsor evidence before splitting off a membership appeal."""
        assert self._plan(artifact, lines) == expected

    @pytest.mark.parametrize(
        "tail,end",
        [
            (["The offer code is PINE.", "Hurry!", "25% off.", "Shop.com.", "Let's chat."], 18),
            (
                [
                    "These statements have not been evaluated by the FDA.",
                    "This product is not intended to treat disease.",
                    "Back to our show.",
                ],
                12,
            ),
            (["Use code OAK.", "Offer expires Friday.", "Terms and conditions apply."], 15),
            (["Thanks to Shop for sponsoring our show.", "My thoughts."], 9),
            (["Shop.com is overrated.", "Use code OAK."], 6),
            (["Visit different.com.", "Terms apply."], 6),
            (["Terms apply. Back to our show."], 6),
            (["I tried their product.", "Use code OAK."], 6),
            (["Use code OAK.", "Listener survey."], 9),
            (["Hurry!", "Our next guest."], 6),
            (["One more time.", "S-H-O-P.com."], 12),
        ],
    )
    def test_after_repeated_url(self, artifact: Path, tail: list[str], end: float) -> None:
        """Follow only contiguous closing copy and preserve the first uncertain line."""
        assert self._plan(artifact, ["Visit shop.com.", "Shop.com."] + tail) == [[0, end]]

    @pytest.mark.parametrize(
        "credit,offer",
        [
            ("Sponsored by Acme.", ["Save 20% off any membership at acme.com."]),
            (
                "Our sponsor today is Pine Box.",
                ["Annual membership is $30.", "Visit pine-box dot com."],
            ),
        ],
    )
    def test_commercial_membership(self, artifact: Path, credit: str, offer: list[str]) -> None:
        """A named, priced third-party subscription ends before host discussion."""
        lines = [credit, "Membership includes all the classes.", *offer]
        end = len(lines) * 3
        assert self._plan(artifact, lines + ["My thoughts.", "Thanks to our members."]) == [
            [0, end]
        ]

    @pytest.mark.parametrize(
        "opening,description,closing",
        [
            ("We like Acme.", "Membership benefits.", "Only $5 at acme.com."),
            ("Sponsored by Acme.", "Membership benefits.", "Only $5 at macme.com."),
            ("Sponsored by Acme.", "Membership benefits.", "Visit acme.com."),
            ("Sponsored by Acme.", "Our premium membership.", "Only $5 at acme.com."),
            ("Sponsored by Acme.", "Membership includes an ad-free feed.", "Only $5 at acme.com."),
            ("Sponsored by Acme.", "Podcast membership benefits.", "Only $5 at acme.com."),
            ("Sponsored by Acme.", "Back to our show.", "Membership is $5 at acme.com."),
            ("Sponsored by Acme.", "Membership benefits.", "Sponsored by Oak. $5 at acme.com."),
        ],
    )
    def test_ambiguous_membership(
        self, artifact: Path, opening: str, description: str, closing: str
    ) -> None:
        """An isolated three-second offer cannot expand across ambiguous or house copy."""
        assert self._plan(artifact, [opening, description, closing]) == []

    @pytest.mark.parametrize(
        "pitch,end",
        [
            (["Join for free at acme.com."], 9),
            (
                [
                    "It's free to join.",
                    "Visit acme.com.",
                    "If you apply, say you heard about us here.",
                    "Again, acme.com.",
                ],
                18,
            ),
            (["It's free to join.", "Visit acme.com.", "My opinion.", "Again, acme.com."], 12),
            (["It's free to join.", "Visit macme.com."], 0),
            (["It's free to join.", "Back to our show.", "Visit acme.com."], 0),
            (["Our membership is free to join.", "Visit acme.com."], 0),
            (["It's free to join.", "Listener survey.", "Visit acme.com."], 0),
        ],
    )
    def test_free_membership(self, artifact: Path, pitch: list[str], end: int) -> None:
        """A free offer needs the credited destination and a call to action."""
        lines = ["Sponsored by Acme.", "Membership benefits.", *pitch, "Let's talk."]
        assert self._plan(artifact, lines) == ([[0, end]] if end else [])

    @pytest.mark.parametrize(
        "ending,end",
        [
            ("That's J-O-I-N-P-I-N-E.com slash pod.", 12),
            ("That's J-O-I-N-P-I-N.com slash pod.", 12),
            ("That's J-O-I-N-P-I-N.com slash other.", 9),
            ("That's J-O-I-N-O-A-K.com slash pod.", 9),
            ("I would never join.", 9),
        ],
    )
    def test_app_enrollment(self, artifact: Path, ending: str, end: int) -> None:
        """Match app name and signup destination before following a spelled campaign."""
        lines = [
            "Check out Pine.",
            "Membership benefits.",
            "Download the Pine app and join at joinpine.com/pod.",
            ending,
        ]
        assert self._plan(artifact, lines) == [[0, end]]

    @pytest.mark.parametrize(
        "opening,site",
        [
            ("We talked about Pine.", "joinpine.com"),
            ("Check out Pine.", "joinpineapple.com"),
            ("Check out Oak.", "joinpine.com"),
        ],
    )
    def test_app_without_confirmation(self, artifact: Path, opening: str, site: str) -> None:
        """No app exception for casual mentions or conflicting product names."""
        assert (
            self._plan(
                artifact,
                [opening, "Membership perks.", f"Download the Pine app and join at {site}."],
            )
            == []
        )

    @pytest.mark.parametrize(
        "closing,expected_start",
        [
            ("Our site.com slash Pine Box.", 0),
            ("Our site.com slash join.", 6),
            ("Another site.com slash Pine Box.", 6),
            ("My thoughts on our site.com slash Pine Box.", 6),
        ],
    )
    def test_referral_path(self, artifact: Path, closing: str, expected_start: int) -> None:
        """Require a second complete match of the host and the product."""
        lines = [
            "Pine Box delivers lunches.",
            "Membership includes snacks.",
            "Use my link at our site.com slash Pine Box to get $15 off.",
            "Sign up today.",
            closing,
        ]
        assert self._plan(artifact, lines) == [[expected_start, 15]]

    @pytest.mark.parametrize(
        "credit,gap,expected",
        [
            ("One last thought. This show is sponsored by Pine.", 0, [[3, 12]]),
            ("One last thought. This show is sponsored by Pine.", 4, []),
            ("One last thought. This show is sponsored by Oak.", 0, []),
            ("I enjoy using Pine.", 0, []),
        ],
    )
    def test_credit_outside_proposal(
        self, artifact: Path, credit: str, gap: float, expected: list[list[float]]
    ) -> None:
        """A matching adjacent credit informs the decision but stays outside the cut."""
        lines = [
            credit,
            "Some great classes.",
            "Membership includes these.",
            "Only $5 at pine.com.",
        ]
        assert self._plan(artifact, lines, first=1, gap=gap) == expected

    @pytest.mark.parametrize(
        "cue",
        [
            "Our membership is available.",
            "Back to the show. Membership benefits.",
            "Podcast membership benefits.",
        ],
    )
    def test_house_referral(self, artifact: Path, cue: str) -> None:
        """A matching referral cannot expand the narrow price cut across a protected cue."""
        lines = [
            "Pine offers a plan.",
            cue,
            "Use my link at radio.com/pine to get 25% off.",
            "Radio.com/pine.",
        ]
        assert self._plan(artifact, lines) == [[6, 12]]

    def test_referral_after_survey(self, artifact: Path) -> None:
        """A survey stops even the narrower offer cut."""
        lines = [
            "Pine membership benefits.",
            "Listener survey.",
            "Use my link at radio.com/pine to get 25% off.",
            "Radio.com/pine.",
        ]
        assert self._plan(artifact, lines) == []

    @pytest.mark.parametrize("gap,expected_start", [(0, 9), (4, 7)])
    def test_referral_setup(self, artifact: Path, gap: float, expected_start: int) -> None:
        """Only include a setup before the brand mention following a distinct break."""
        lines = [
            "Earlier discussion.",
            "A simple story.",
            "Pine membership benefits.",
            "Use my link at radio.com/pine to get 25% off.",
            "Radio.com/pine.",
        ]
        assert self._plan(artifact, lines, first=1, gap=gap) == [[expected_start, 15 + gap]]

    def test_adjacent_reads_and_house_pitch(self, artifact: Path) -> None:
        """Separate two commercial reads from an appeal with its own offer."""
        lines = [
            "Sponsored by Oak.",
            "Details at shop.com.",
            "That's O-A-K.",
            "Again, shop.com.",
            "Exclusions apply.",
            "Visit the website for full terms.",
            "This episode is brought to you by Pine.",
            "Membership includes all the classes.",
            "Get 15% off at pine.com.",
            "That's 15% off at pine.com.",
            "Head to pine.com for the latest offer.",
            "Thanks to our members.",
            "Our membership is $5.",
            "Get bonus episodes.",
            "Listener survey.",
        ]
        assert self._plan(artifact, lines) == [[0, 33], [36, 42]]

    def test_subscription_then_return(self, artifact: Path) -> None:
        """A later discussion of prices stays outside a closed subscription read."""
        lines = [
            "Sponsored by Pine.",
            "Annual membership is $15 at pine.com.",
            "Back to our show.",
            "The membership cost $30.",
            "It was a tough decision.",
        ]
        assert self._plan(artifact, lines) == [[0, 6]]

    def test_previous_sponsor_needs_a_close(self, artifact: Path) -> None:
        """A later sponsor's offer cannot validate the earlier introduction."""
        lines = [
            "Sponsored by Oak.",
            "Let's talk about the episode.",
            "Sponsored by Pine.",
            "Annual membership is $15 at pine.com.",
        ]
        assert self._plan(artifact, lines) == [[6, 12]]

    def test_dialogue_around_waitlist(self, artifact: Path) -> None:
        """Preserve both sides of a brief offer inside a long product discussion."""
        lines = [
            "I used one last year.",
            "What changed?",
            "Yeah, good question.",
            "They redesigned the motor.",
            "How does it work?",
            "It runs off batteries.",
            "That helps.",
            "We tried the original.",
            "It had a cord.",
            "I remember.",
            "Go to shop.com.",
            "Use a code to skip the waitlist.",
            "The one they gave us is PINE.",
            "We had the old motor.",
            "It was pretty loud.",
        ]
        assert self._plan(artifact, lines) == [[30, 39]]
        lines[0] = "Sponsored by Shop."
        assert self._plan(artifact, lines) == [[0, 45]]

    @pytest.mark.parametrize(
        "offer,closing,expected",
        [
            ("Go to host.com slash pine for an extra $10 off.", "That's host.com/pine.", [[0, 12]]),
            ("Get 15% off at host.com/pine.", "That's 15% off at host.com slash Pine.", [[0, 12]]),
            ("Go to host.com/pine for $10 off.", "That's host.com/oak.", [[6, 12]]),
            ("Get 15% off at host.com/pine.", "That's other.com/pine.", [[6, 12]]),
            ("Get 15% off at host.com/oak.", "That's host.com/oak.", [[6, 12]]),
        ],
    )
    def test_credited_referral_variants(
        self, artifact: Path, offer: str, closing: str, expected: list[list[float]]
    ) -> None:
        """Require matching host, product and sponsor before expanding a referral."""
        assert (
            self._plan(artifact, ["Sponsored by Pine.", "Membership perks.", offer, closing])
            == expected
        )

    @pytest.mark.parametrize("domain,expected", [("red fox", [[0, 12]]), ("redbox", [])])
    def test_spoken_discount(
        self, artifact: Path, domain: str, expected: list[list[float]]
    ) -> None:
        """A missing percent sign needs a code and the credited product in both lines."""
        lines = [
            "Sponsored by Red Fox.",
            "Explore the trails.",
            "Try Red Fox and use the code",
            f"SPRING for 20 off your membership at {domain} dot com",
        ]
        assert self._plan(artifact, lines) == expected

    @pytest.mark.parametrize(
        "bridge,confirmed",
        [
            (
                "The annual membership comes with a 30-day risk-free guarantee, so there's no reason not to try it.",
                True,
            ),
            ("Your membership includes a 14-day money-back guarantee.", True),
            ("The membership comes with a 30-day risk-free guarantee. Back to our show.", False),
            ("Our membership includes a 14-day money-back guarantee.", False),
            ("Here's what I think of those guarantees.", False),
        ],
    )
    def test_referral_guarantee(self, artifact: Path, bridge: str, confirmed: bool) -> None:
        """Only a bounded guarantee can bridge a spoken discount and repeated host URL."""
        lines = [
            "Sponsored by Pine Box.",
            "The membership includes delivery.",
            "Check out Pine Box at my site.com/slash pine box and get twenty dollars off.",
            bridge,
            "That's my site.com/slash pine box.",
        ]
        assert self._plan(artifact, lines) == ([[0, 15]] if confirmed else [])

    @pytest.mark.parametrize(
        "opening,product,closing,expected",
        [
            ("Pine Box delivers.", "Pine Box", "radio.com/pine box", [[0, 12]]),
            ("Pine Box delivers.", "Oak", "radio.com/pine box", [[6, 12]]),
            ("Oak delivers.", "Pine Box", "radio.com/pine box", [[6, 12]]),
            ("Pine Box delivers.", "Pine Box", "radio.com/join", [[6, 12]]),
            ("Pine Box delivers.", "Pine Box", "other.com/pine box", [[6, 12]]),
        ],
    )
    def test_named_invitation(
        self, artifact: Path, opening: str, product: str, closing: str, expected: list[list[float]]
    ) -> None:
        """Require a matching opening, product, path, discount and repeated destination."""
        lines = [
            opening,
            "Membership includes delivery.",
            f"Join {product} with my link at radio.com slash Pine Box for 30% off.",
            f"That's {closing}.",
        ]
        assert self._plan(artifact, lines) == expected

    @pytest.mark.parametrize(
        "issuer,terms,expected",
        [
            ("pinebank", "Terms apply.", [[0, 24]]),
            ("oakbank", "Terms apply.", [[6, 18]]),
            ("bank", "Terms apply.", [[6, 18]]),
            ("pinebank", "Back to our show.", [[6, 15]]),
        ],
    )
    def test_card_membership(
        self, artifact: Path, issuer: str, terms: str, expected: list[list[float]]
    ) -> None:
        """Require card spend, terms and the same issuer. Stop at the spoken path."""
        lines = [
            "Enjoy complimentary access to the Pine Bank lounges",
            "and a welcome offer of 40,000 points",
            "after you spend $500 on the card",
            "within your first three months of membership.",
            "Pine Bank.",
            terms,
            f"Learn more at {issuer}.com.",
            "Slash business dash gold.",
            "I have a different take on this.",
        ]
        assert self._plan(artifact, lines) == expected

    def test_separate_advertisers(self, artifact: Path) -> None:
        """Leave the ambiguous pitch and host commentary outside independent sponsor reads."""
        lines = [
            "Membership helps us.",
            "Here's a story.",
            "Sponsored by Oak.",
            "Apply today at joinoak.com/show.",
            "That's J O I N O A K dot com slash show.",
            "Terms and limitations apply.",
            "I used to work there.",
            "Sponsored by Pine.",
            "Visit pine.com.",
            "Our closing thoughts.",
        ]
        assert self._plan(artifact, lines) == [[6, 18], [21, 27]]

    @pytest.mark.parametrize("line", ["Visit other.com.", "Back to the show.", "Listener survey."])
    def test_unconfirmed_following_sponsor(self, artifact: Path, line: str) -> None:
        """Do not borrow an unrelated link or continue after an explicit return."""
        lines = ["Membership news.", "Sponsored by Pine.", line, "We will be right back."]
        assert self._plan(artifact, lines) == []

    @pytest.mark.parametrize(
        "pitch,expected",
        [
            ("Membership rewards points.", [[0, 9]]),
            ("Our membership rewards our listeners.", []),
            ("Membership rewards include our podcast membership.", []),
            ("Membership rewards. Back to the show.", []),
        ],
    )
    def test_loyalty_reward_close(
        self, artifact: Path, pitch: str, expected: list[list[float]]
    ) -> None:
        """An advertiser's rewards program ends at its disclaimer before discussion."""
        lines = [pitch, "Learn more at oak.com.", "Terms apply.", "My thoughts.", "Visit news.com."]
        assert self._plan(artifact, lines) == expected

    def test_overlapping_signoff(self, artifact: Path) -> None:
        """A rewards ad must not cut into the previous sign-off's overlapping time."""
        data = json.loads(artifact.read_bytes())
        rows = [
            (0, 8, "Until next week."),
            (6, 11, "Earn membership rewards points."),
            (11, 15, "Visit pine.com."),
            (15, 17, "Terms apply."),
        ]
        data["segments"] = [
            {"index": i, "start": a, "end": b, "text": t} for i, (a, b, t) in enumerate(rows)
        ]
        artifact.write_text(json.dumps(data))
        with patch("httpx.post", return_value=reply('{"ads":[{"first":1,"last":3}]}')):
            record = shadow.compare(artifact, artifact.parent / "out")
        assert record["conservative"] == [[8, 17]]

    def test_overlapping_interior_line(self, artifact: Path) -> None:
        """A timestamp inversion must not create a false gap or expand the opening."""
        data = json.loads(artifact.read_bytes())
        rows = [
            (0, 6, "Welcome."),
            (6, 8, "Sponsored by Oak."),
            (5, 12, "Here's what's included."),
            (12, 16, "Membership perks."),
            (16, 19, "Only $5 at oak.com."),
        ]
        data["segments"] = [
            {"index": i, "start": a, "end": b, "text": t} for i, (a, b, t) in enumerate(rows)
        ]
        artifact.write_text(json.dumps(data))
        with patch("httpx.post", return_value=reply('{"ads":[{"first":1,"last":4}]}')):
            record = shadow.compare(artifact, artifact.parent / "out")
        assert record["conservative"] == [[6, 19]]

    @pytest.mark.parametrize(
        "closing,confirmed",
        [
            ("That's radio show.com slash Pine Box.", True),
            ("RadioShow.com/slash pine box.", True),
            ("Other show.com slash Pine Box.", False),
            ("RadioShow.com slash pine box plus.", False),
            ("RadioShow.com slash pine-box.", False),
            ("Radio show.com slash join.", False),
        ],
    )
    def test_spaced_referral(self, artifact: Path, closing: str, confirmed: bool) -> None:
        """Spoken spaces can differ on each side of the slash, but both parts must match."""
        lines = [
            "Sponsored by Pine Box.",
            "Delivery is included.",
            "Membership costs $5.",
            "Join PineBox at RadioShow.com slash PineBox for $20 off.",
            closing,
        ]
        assert self._plan(artifact, lines) == ([[0, 15]] if confirmed else [[6, 15]])

    @pytest.mark.parametrize(
        "closing,expected",
        [
            ("radio.com/pine that's 15 off at radio.com/pine", [[0, 21]]),
            ("radio.com/pine that's 15 off at radio.com/oak", [[0, 9]]),
            ("radio.com/pine that's 15 off at other.com/pine", [[0, 9]]),
            ("radio.com/pine that's 10 off at radio.com/pine", [[0, 9]]),
            ("radio.com/oak that's 15 off at radio.com/oak", [[0, 9]]),
        ],
    )
    def test_adjacent_split_credits(
        self, artifact: Path, closing: str, expected: list[list[float]]
    ) -> None:
        """Both advertisers need independent evidence even when a credit straddles lines."""
        lines = [
            "Sponsored by Maple",
            "Shop at radio.com/maple and get 20 off",
            "that's 20 off at radio.com/maple this",
            "episode is brought to you by Pine",
            "Plans start at $10 a month",
            "Listeners get 15 off any annual membership at",
            closing,
        ]
        assert self._plan(artifact, lines) == expected
        if expected == [[0, 21]]:
            lines[0] = "An unrelated discussion."
            assert self._plan(artifact, lines) == [[9, 21]]

    @pytest.mark.parametrize(
        "veto,restart,expected_end",
        [([], "okay", 13), ([[12, 13]], "okay", 12), ([], "was", 12)],
    )
    def test_repeated_url_before_return(
        self, artifact: Path, veto: list[list[int]], restart: str, expected_end: int
    ) -> None:
        """Only the aligned repeated URL can be taken from a mixed return line."""
        data = json.loads(artifact.read_bytes())
        data["model_info"]["review_vetoes"] = veto
        data["segments"] = [
            {"index": i, "start": i * 3, "end": i * 3 + 3, "text": text}
            for i, text in enumerate(
                [
                    "Sponsored by Pine",
                    "Only $5 a month",
                    "Get 15 off an annual membership at",
                    "radio.com/pine that's 15 off at radio.com/pine",
                    f"radio.com/pine {restart} we are back",
                ]
            )
        ]
        data["segments"][-1]["words"] = [
            {"word": "radio.com/pine", "start": 12, "end": 13, "probability": 1},
            {"word": restart, "start": 13, "end": 14, "probability": 1},
        ]
        artifact.write_text(json.dumps(data))
        with patch("httpx.post", return_value=reply('{"ads":[{"first":0,"last":3}]}')):
            result = shadow.compare(artifact, artifact.parent / "out")
        assert result["conservative"] == [[0, expected_end]]

    @pytest.mark.parametrize(
        "offer,expected_end",
        [
            (
                [
                    "Get a free guide at pine.com/show.",
                    "The guide is free at pine.com slash show.com slash show.",
                ],
                9,
            ),
            (["Get a free guide at pine.com/show.", "The guide is free at pine.com/other."], 0),
            (
                [
                    "Get a free sample pack at radio.com/pine.",
                    "Find your favorite Pine flavor.",
                    "That's radio.com/pine.",
                ],
                12,
            ),
            (
                [
                    "Get a free sample pack at radio.com/pine.",
                    "I like apple.",
                    "That's radio.com/pine.",
                ],
                0,
            ),
            (
                [
                    "Get a free sample pack at radio.com/oak.",
                    "Find your favorite Pine flavor.",
                    "That's radio.com/oak.",
                ],
                0,
            ),
        ],
    )
    def test_read_before_partner_directory(
        self, artifact: Path, offer: list[str], expected_end: int
    ) -> None:
        """The closing appeal cannot swallow a commercial or the host's thank-you."""
        lines = [
            "Sponsored by Pine.",
            *offer,
            "Thank you for being here today.",
            "You can find the promo codes from our partners at radio.com/deals.",
            "These are brands I love and use, so please consider supporting those who support us.",
        ]
        plan = self._plan(artifact, lines)
        if expected_end:
            assert plan == [[0, expected_end], [expected_end + 3, expected_end + 9]]
        else:
            assert plan == []

    def test_mixed_partner_boundaries(self, artifact: Path) -> None:
        """Keep the end of a sentence and a neutral thank-you between pitches."""
        data = json.loads(artifact.read_text())
        lines = [
            "than it seems at first this episode is brought to you by Pine",
            "Get a free sample with every purchase today",
            "Visit pine.com for details thank you so much",
            "for being here today you can find promo codes from our partners",
            "at radio.com/deals",
        ]
        data["duration"] = 50
        data["segments"] = []
        for i, text in enumerate(lines):
            words = [
                {
                    "word": word,
                    "start": i * 10 + j / 2,
                    "end": i * 10 + (j + 1) / 2,
                    "probability": 1,
                }
                for j, word in enumerate(text.split())
            ]
            data["segments"].append(
                {"index": i, "start": i * 10, "end": (i + 1) * 10, "text": text, "words": words}
            )
        artifact.write_text(json.dumps(data))
        with patch("httpx.post", return_value=reply('{"ads":[{"first":0,"last":4}]}')):
            result = shadow.compare(artifact, artifact.parent / "out")
        assert result["conservative"] == [[2.5, 22], [32, 50]]

    def test_legal_copy_after_repeated_link(self, artifact: Path) -> None:
        """Stop at a complete insurance disclaimer, before editorial analysis."""
        lines = [
            "Sponsored by Pine.",
            "Go to pine.com/show.",
            "That's pine.com/show.",
            "Policies issued by Green Insurance Company.",
            "Prices subject to underwriting and health questions.",
            "Prices subject to underwriting can be a problem for our guest.",
        ]
        assert self._plan(artifact, lines) == [[0, 15]]

    @staticmethod
    def _plan(
        artifact: Path, lines: list[str], first: int = 0, gap: float = 0
    ) -> list[list[float]]:
        data = json.loads(artifact.read_bytes())
        data["segments"] = [
            {
                "index": i,
                "start": i * 3 + (gap if i >= first else 0),
                "end": (i + 1) * 3 + (gap if i >= first else 0),
                "text": t,
            }
            for i, t in enumerate(lines)
        ]
        data["duration"] = len(lines) * 3 + gap
        artifact.write_text(json.dumps(data))
        response = reply(json.dumps({"ads": [{"first": first, "last": len(lines) - 1}]}))
        with patch("httpx.post", return_value=response) as post:
            result = shadow.compare(artifact, artifact.parent / "out")
        post.assert_called_once()
        if not first:
            assert result["shadow"] == [[0, len(lines) * 3]]
        return result["conservative"]
