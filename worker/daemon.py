"""Worker daemon for processing podcast episodes."""

import json
import math
import os
import re
import subprocess
import tempfile
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx

from adnihilator.ad_keywords import find_ad_candidates
from adnihilator.ad_llm import create_llm_client, OpenAIClient
from adnihilator.ad_timestamps import extract_ad_timestamps
from adnihilator.chapters import remap_description_timestamps
from adnihilator.audio import get_duration
from adnihilator.config import load_config
from adnihilator.cut_refinement import refine_cuts, weak_keyword_cut
from adnihilator.external_transcript import fetch_external_transcript
from adnihilator.models import AdSpan, DetectionResult, FinalAdReview, TranscriptAdDetection, TranscriptSegment
from adnihilator.provider_errors import redact_secrets
from adnihilator.provider_responses import completed_openai_text
from adnihilator.splice import splice_audio
from adnihilator.sponsors import extract_sponsors
from adnihilator.transcribe import transcribe_audio, transcribe_audio_parakeet
from adnihilator.two_pass import two_pass_detect
from adnihilator.transcript_document import DURATION_TOLERANCE_SECONDS, TranscriptDocument

from .client import WorkerClient, EpisodeJob
from .memory import job_memory
from .r2 import R2Client
from .transcripts import stage, flush
from .recovery import download_audio as download_recovery_audio, fetch_external as fetch_recovery_external, renew_lease

# Ad spans longer than this (seconds) are treated as "long": they get
# evidence-cluster verification and are a signal for the final LLM review.
LONG_AD_SPAN_THRESHOLD = 240.0  # 4 minutes

# A single span longer than this (seconds) is implausible as one continuous ad
# read. Even long TWiT-style host reads top out around 7-8 minutes, so a span
# this large is almost always keyword over-detection that swept up real content
# (recurring sponsor mentions across normal conversation). These get a targeted
# LLM boundary-refine pass. Set comfortably above any real host read so genuine
# long reads are never refined.
MEGA_AD_SPAN_THRESHOLD = 600.0  # 10 minutes

# Hard cap on mega-span refine LLM calls per episode. Mega spans are rare
# (~1-2 on the few episodes that have any), but a pathological keyword
# over-detection could produce many. Cap the fan-out so one bad episode cannot
# fan out into an unbounded number of sequential OpenAI calls; spans beyond the
# cap keep their original (conservative over-removal we already had).
MEGA_REFINE_MAX_CALLS_PER_EPISODE = 4

# Max characters of mega-span transcript sent to the refine LLM. A mega span
# can be very long; sending head-only could hide a late ad. When over budget we
# send head + tail so ad copy at either end still reaches the model.
MEGA_REFINE_TRANSCRIPT_BUDGET = 8000

# Gemini's audio timestamps are estimates. A candidate is considered materially
# misaligned when its transcript-localized boundary differs by more than this.
GEMINI_MAX_BOUNDARY_DRIFT_SECONDS = 15.0

# Reported and transcript-localized durations may differ slightly because the
# transcript omits silence/music. Larger ratios indicate unreliable boundaries.
GEMINI_MAX_DURATION_RATIO = 2.5


def _usable_external(
    segments: list[TranscriptSegment] | None, duration: float,
) -> list[TranscriptSegment] | None:
    """Reject invalid source timing before using it for detection or recovery."""
    if not segments or not any(s.text.strip() for s in segments):
        return None
    if any(not 0 <= s.start <= s.end <= duration + DURATION_TOLERANCE_SECONDS for s in segments):
        print("    External transcript outside audio bounds, ignoring source timestamps")
        return None
    return segments


class DetectionSafetyError(RuntimeError):
    """Raised when required ad-detection safety checks cannot run."""


class WorkerDaemon:
    """Daemon that processes podcast episodes."""

    def __init__(
        self,
        api_url: str,
        api_key: str,
        r2_access_key: str,
        r2_secret_key: str,
        r2_bucket: str,
        r2_endpoint: str,
        whisper_model: str = "small",
        device: str = "cpu",
        engine: str = "parakeet",
        artifacts_dir: Optional[str] = None,
    ):
        """Initialize the worker daemon."""
        self.api_client = WorkerClient(api_url, api_key)
        self.r2_client = R2Client(
            r2_access_key, r2_secret_key, r2_bucket, r2_endpoint
        )
        self.whisper_model = whisper_model
        self.device = device
        self.engine = engine

        # Load config from adnihilator.toml if it exists, otherwise use defaults
        config_path = Path("adnihilator.toml")
        self.config = load_config(str(config_path)) if config_path.exists() else load_config()

        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else None
        self.transcripts_dir = (self.artifacts_dir or Path("data")) / "transcripts"
        self._audio_since_recovery = 0
        self._validate_runtime_dependencies()

    def _validate_runtime_dependencies(self) -> None:
        """Fail at startup when a required detection runtime is unavailable.

        The worker must not silently process episodes with a cross-architecture
        OpenAI installation because merge/review failures can publish unsafe
        cuts. Gemini is also required when enabled because transcript-only
        processing would silently reduce detection coverage.
        """
        if self.config.llm.provider == "openai":
            if not self.config.llm.api_key:
                raise DetectionSafetyError(
                    "OPENAI_API_KEY is required; refusing to start worker"
                )

            try:
                from openai import OpenAI

                OpenAI(api_key=self.config.llm.api_key)
            except Exception as e:
                raise DetectionSafetyError(
                    f"OpenAI runtime is unavailable; refusing to start worker: {redact_secrets(str(e), extra_secrets=[self.config.llm.api_key])}"
                ) from None

        if self.config.gemini.enabled:
            if not self.config.gemini.api_key:
                raise DetectionSafetyError(
                    "GEMINI_API_KEY is required when Gemini detection is enabled; "
                    "refusing to start worker"
                )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    from google import genai  # noqa: F401
            except Exception as e:
                raise DetectionSafetyError(
                    f"Gemini runtime is unavailable; refusing to start worker: {redact_secrets(str(e), extra_secrets=[self.config.gemini.api_key])}"
                ) from None

    @staticmethod
    def _ensure_required_transcript(segments: list[TranscriptSegment] | None) -> None:
        """A required text lane must supply actual transcript evidence."""
        if not segments or not any(segment.text.strip() for segment in segments):
            raise DetectionSafetyError(
                "Required transcript detection has no transcript; refusing to splice episode"
            )

    @staticmethod
    def _ensure_parallel_detection_succeeded(
        gemini_error: str | None,
        transcript_error: str | None,
    ) -> None:
        """Reject an episode when either required detection lane fails."""
        if gemini_error:
            raise DetectionSafetyError(
                "Required Gemini detection failed; refusing to splice episode: "
                f"{gemini_error}"
            )
        if transcript_error:
            raise DetectionSafetyError(
                "Required transcript/keyword detection failed; refusing to splice "
                f"episode: {transcript_error}"
            )

    def _get_openai_client(self):
        """Get OpenAI client for sponsor extraction LLM fallback."""
        try:
            from openai import OpenAI
            api_key = self.config.llm.api_key
            if api_key:
                return OpenAI(api_key=api_key)
        except ImportError:
            pass
        return None

    def _get_gemini_client(self, duration: float = 0.0):
        """Get Gemini client for audio-based ad detection.

        Uses chunked detection for long episodes (> chunked_threshold).
        Returns None if Gemini is not enabled or library not installed.

        Args:
            duration: Audio duration in seconds. If > chunked_threshold,
                     uses GeminiChunkedClient for more reliable detection.
        """
        if not self.config.gemini.enabled:
            return None

        api_key = self.config.gemini.api_key
        if not api_key:
            print("  Warning: Gemini enabled but GEMINI_API_KEY not set")
            return None

        gemini = self.config.gemini
        try:
            # Use chunked client for long episodes
            if duration > gemini.chunked_threshold:
                from adnihilator.gemini_chunked import GeminiChunkedClient
                print(f"    Using chunked detection (episode > {gemini.chunked_threshold}s)")
                return GeminiChunkedClient(
                    api_key=api_key, model=gemini.model, thinking_level=gemini.thinking_level
                )
            else:
                from adnihilator.gemini_audio import GeminiAudioClient
                return GeminiAudioClient(
                    api_key=api_key, model=gemini.model, thinking_level=gemini.thinking_level
                )
        except ImportError:
            print("  Warning: google-genai not installed, Gemini disabled")
            return None

    def _calculate_llm_cost(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        audio_duration_seconds: float = 0.0,
    ) -> float:
        """Calculate LLM cost in USD based on provider pricing.

        Args:
            provider: LLM provider (openai, gemini)
            model: Model name
            input_tokens: Text input tokens
            output_tokens: Text output tokens
            audio_duration_seconds: Audio duration for Gemini audio models

        Returns:
            Total cost in USD
        """
        # Gemini 3.5 Flash-Lite bills audio as input tokens (no per-second rate);
        # output price includes thinking tokens.
        gemini_35_flash_lite = {
            "input": 0.30 / 1_000_000,
            "output": 2.50 / 1_000_000,
        }

        # Pricing table (OpenAI/Gemini 2.5 as of Dec 2024; Gemini 3.5 Flash-Lite Nov 2026)
        PRICING = {
            "openai": {
                "gpt-4o-mini": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
                "gpt-4.1-mini": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
                "gpt-4o": {"input": 2.50 / 1_000_000, "output": 10.00 / 1_000_000},
            },
            "gemini": {
                "gemini-3.5-flash-lite": gemini_35_flash_lite,
                "gemini-2.5-flash": {
                    "input": 0.15 / 1_000_000,
                    "output": 0.60 / 1_000_000,
                    "audio": 0.000025,  # Per second of audio
                },
            },
            # Chunked Gemini uses same model pricing
            "gemini_chunked": {
                "gemini-3.5-flash-lite": gemini_35_flash_lite,
                "gemini-2.5-flash": {
                    "input": 0.15 / 1_000_000,
                    "output": 0.60 / 1_000_000,
                    "audio": 0.000025,  # Per second of audio
                },
            },
        }

        pricing = PRICING.get(provider, {}).get(model.removeprefix("models/"))
        if not pricing:
            return 0.0

        # Text token costs
        input_cost = input_tokens * pricing.get("input", 0)
        output_cost = output_tokens * pricing.get("output", 0)

        # Audio costs (Gemini only)
        audio_cost = 0.0
        if "audio" in pricing and audio_duration_seconds > 0:
            audio_cost = audio_duration_seconds * pricing["audio"]

        return input_cost + output_cost + audio_cost

    def _extract_gemini_brand_terms(self, candidate: dict) -> list[str]:
        """Extract likely advertiser/product terms from a Gemini reason string."""
        reason = candidate.get("reason", "")
        match = re.search(r":\s*(.*?)(?:\s*\([a-z]{2}\)|\s*-\s*|$)", reason, re.IGNORECASE)
        raw = match.group(1) if match else reason
        raw = re.sub(r"^Gemini\s+chunked:\s*", "", raw, flags=re.IGNORECASE)

        terms = []
        for part in re.split(r"[/,;&+]", raw):
            part = part.strip(" .:-_\t\n")
            if not part:
                continue
            lowered = part.lower()
            if lowered in {"gemini", "chunked", "host read", "host_read", "dynamic insertion"}:
                continue
            terms.append(part)
            # Include the first content word as a fallback for phrases such as
            # "Walmart Business" matching "business.walmart.com" in transcript.
            first_word = re.sub(r"[^A-Za-z0-9]", "", part.split()[0]) if part.split() else ""
            if len(first_word) >= 4 and first_word.lower() != lowered:
                terms.append(first_word)

        # De-duplicate while preserving order.
        seen = set()
        result = []
        for term in terms:
            key = term.lower()
            if key not in seen:
                seen.add(key)
                result.append(term)
        return result

    def _contains_term(self, text: str, term: str) -> bool:
        """Case-insensitive standalone term match for transcript validation."""
        term = term.strip().lower()
        if not term:
            return False
        text = text.lower()
        if not (term[0].isalnum() and term[-1].isalnum()):
            return term in text
        return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None

    def _rescue_misaligned_gemini_candidate(
        self,
        candidate: dict,
        segments: list,
        sponsor_keywords: set[str],
        duration: float,
        search_before_seconds: float = 120.0,
        search_after_seconds: float = 90.0,
        max_gap_seconds: float = 30.0,
    ) -> dict | None:
        """Shift a Gemini candidate to nearby transcript ad evidence.

        Gemini is good at identifying that a dynamic insertion exists, but on
        chunked audio it can be late/early by tens of seconds. Scan a bounded
        nearby window for the advertiser terms Gemini named plus strong CTA/URL
        evidence and return a corrected candidate around the contiguous
        evidence block. Host reads need this too: Gemini frequently identifies
        the correct sponsor but places the read near the wrong part of a chunk.
        """
        ad_type = candidate.get("ad_type", "unknown")
        if ad_type not in {"dynamic_insertion", "network_bumper", "host_read"}:
            return None

        start = candidate.get("start", 0.0)
        end = candidate.get("end", 0.0)
        window_start = max(0.0, start - search_before_seconds)
        window_end = min(duration or float("inf"), end + search_after_seconds)

        brand_terms = {t.lower() for t in self._extract_gemini_brand_terms(candidate)}
        brand_terms.update(sponsor_keywords)
        if not brand_terms:
            return None

        strong_ad_phrases = {
            "learn more", "terms apply", "free delivery", "free trial",
            "get started", "sign up", "visit", "go to", "dot com", ".com",
            "promo code", "use code", "discount", "wherever you buy",
            "click the link", "link in the description", "scan the qr",
        }

        evidence_segments = []
        for seg in segments:
            if seg.end < window_start or seg.start > window_end:
                continue
            text = seg.text.lower()
            has_brand = any(self._contains_term(text, term) for term in brand_terms)
            has_cta = any(phrase in text for phrase in strong_ad_phrases)
            # Require brand evidence, or a CTA directly adjacent to an already
            # branded product pitch. This avoids generic show-content CTAs.
            if has_brand or has_cta:
                evidence_segments.append((seg, has_brand))

        if not evidence_segments:
            return None

        # Choose the contiguous evidence cluster nearest the original Gemini
        # candidate. Merge brief gaps so multi-ad dynamic blocks remain intact.
        clusters = []
        current = [evidence_segments[0]]
        for item in evidence_segments[1:]:
            previous_seg = current[-1][0]
            seg = item[0]
            if seg.start - previous_seg.end <= max_gap_seconds:
                current.append(item)
            else:
                clusters.append(current)
                current = [item]
        clusters.append(current)

        branded_clusters = [cluster for cluster in clusters if any(has_brand for _, has_brand in cluster)]
        if not branded_clusters:
            return None

        def cluster_distance(cluster: list[tuple[object, bool]]) -> float:
            cluster_start = cluster[0][0].start
            cluster_end = cluster[-1][0].end
            if cluster_end < start:
                return start - cluster_end
            if cluster_start > end:
                return cluster_start - end
            return 0.0

        cluster = min(branded_clusters, key=cluster_distance)
        cluster_start = cluster[0][0].start
        cluster_end = cluster[-1][0].end

        # Include a nearby explicit intro or transition. Brand evidence often
        # starts several seconds after "let's take a quick break", while the CTA
        # may be followed by "back to the show".
        intro_phrases = {
            "brought to you by", "sponsored by", "thanks to our",
            "thank you to our", "let's take a quick break",
            "let us take a quick break", "today's podcast is brought",
            "i want to tell you about",
        }
        end_phrases = {
            "back to the show", "now back to the show",
            "wherever you get your podcasts", "terms apply",
            "members fdic",
        }
        nearby_segments = [
            seg for seg in segments
            if seg.end >= window_start and seg.start <= window_end
        ]

        for seg in reversed(nearby_segments):
            if seg.end > cluster_start or cluster_start - seg.end > 45.0:
                continue
            if any(phrase in seg.text.lower() for phrase in intro_phrases):
                cluster_start = seg.start
                break

        for seg in nearby_segments:
            if seg.start < cluster_end or seg.start - cluster_end > 30.0:
                continue
            if any(phrase in seg.text.lower() for phrase in end_phrases):
                cluster_end = seg.end
                break

        reported_duration = max(0.0, end - start)
        localized_duration = max(0.0, cluster_end - cluster_start)
        duration_note = ""
        if reported_duration > 0 and localized_duration > 0:
            duration_ratio = max(
                reported_duration / localized_duration,
                localized_duration / reported_duration,
            )
            # Surface moderate length disagreement for auditability even when
            # boundary drift/overlap is the condition that forces relocation.
            if duration_ratio > 1.5:
                duration_note = (
                    f"; duration mismatch {reported_duration:.0f}s reported/"
                    f"{localized_duration:.0f}s localized"
                )

        corrected = candidate.copy()
        corrected["start"] = max(0.0, cluster_start - 1.0)
        corrected["end"] = min(duration or cluster_end, cluster_end + 1.0)
        corrected["reason"] = (
            f"{candidate.get('reason', 'Gemini candidate')} "
            f"(timestamp rescued from transcript{duration_note})"
        )
        corrected["source"] = candidate.get("source", "gemini")
        return corrected

    @staticmethod
    def _candidate_alignment_is_unsafe(
        candidate: dict,
        localized: dict,
    ) -> bool:
        """Return whether Gemini and transcript-localized boundaries disagree."""
        start = float(candidate.get("start", 0.0))
        end = float(candidate.get("end", 0.0))
        localized_start = float(localized.get("start", 0.0))
        localized_end = float(localized.get("end", 0.0))

        reported_duration = max(0.0, end - start)
        localized_duration = max(0.0, localized_end - localized_start)
        if reported_duration <= 0 or localized_duration <= 0:
            return True

        overlap = max(0.0, min(end, localized_end) - max(start, localized_start))
        overlap_ratio = overlap / min(reported_duration, localized_duration)
        boundary_drift = max(
            abs(start - localized_start),
            abs(end - localized_end),
        )
        duration_ratio = max(
            reported_duration / localized_duration,
            localized_duration / reported_duration,
        )

        return bool(
            overlap_ratio < 0.5
            or boundary_drift > GEMINI_MAX_BOUNDARY_DRIFT_SECONDS
            or duration_ratio > GEMINI_MAX_DURATION_RATIO
        )

    def _find_explicit_transcript_ad_spans(
        self,
        segments: list,
        duration: float,
        max_ad_duration: float = 120.0,
    ) -> list[AdSpan]:
        """Find ads with both an explicit intro and CTA/legal ending.

        This deterministic lane preserves recall when Gemini omits an ad and
        keeps boundaries narrow enough to be safe. A transition alone is not
        sufficient; the following block must also contain promotional or legal
        ending evidence.
        """
        intro_phrases = {
            "brought to you by", "sponsored by", "thanks to our sponsor",
            "our sponsor today", "today's sponsor", "today's podcast is brought",
            "let's take a quick break", "let us take a quick break",
            "i want to tell you about",
        }
        ending_phrases = {
            ".com", "promo code", "use code", "learn more", "sign up",
            "click the link", "link in the description", "scan the qr",
            "members fdic", "terms apply", "back to the show",
            "wherever you get your podcasts",
        }
        sorted_segments = sorted(segments, key=lambda seg: seg.start)
        spans = []

        for intro in sorted_segments:
            intro_text = intro.text.lower()
            matched_intro = next(
                (phrase for phrase in intro_phrases if phrase in intro_text),
                None,
            )
            if not matched_intro:
                continue

            window_end = min(duration, intro.start + max_ad_duration)
            evidence_segments = [
                seg for seg in sorted_segments
                if seg.start >= intro.start and seg.start <= window_end
                and any(phrase in seg.text.lower() for phrase in ending_phrases)
                and (
                    seg is not intro
                    or any(
                        phrase in seg.text.lower()
                        for phrase in ending_phrases - {".com"}
                    )
                )
            ]
            if not evidence_segments:
                continue

            end_segment = evidence_segments[-1]
            spans.append(AdSpan(
                start=max(0.0, intro.start - 0.5),
                end=min(duration, end_segment.end + 0.5),
                confidence=0.9,
                reason=(
                    f"Explicit transcript ad: {matched_intro}; "
                    "promotional/legal ending"
                ),
                candidate_indices=[],
                sources=["transcript_explicit"],
                ad_type="host_read",
            ))

        return self._merge_overlapping_spans(spans)

    @staticmethod
    def _apply_explicit_transcript_spans(
        ad_spans: list[AdSpan],
        explicit_spans: list[AdSpan],
    ) -> list[AdSpan]:
        """Replace broader overlapping guesses with exact explicit spans."""
        result = list(ad_spans)
        for explicit in explicit_spans:
            overlapping = [
                span for span in result
                if min(span.end, explicit.end) > max(span.start, explicit.start)
            ]
            result = [span for span in result if span not in overlapping]

            sources = list(explicit.sources)
            for span in overlapping:
                for source in span.sources:
                    if source not in sources:
                        sources.append(source)

            result.append(AdSpan(
                start=explicit.start,
                end=explicit.end,
                confidence=max(
                    [explicit.confidence] + [span.confidence for span in overlapping]
                ),
                reason=explicit.reason,
                candidate_indices=[],
                sources=sources,
                ad_type=explicit.ad_type,
            ))

        return sorted(result, key=lambda span: span.start)

    def _validate_gemini_candidates(
        self,
        gemini_candidates: list[dict],
        segments: list,
        sponsors: list[str],
        buffer_seconds: float = 30.0,
        duration: float = 0.0,
    ) -> tuple[list[dict], list[dict]]:
        """Validate Gemini candidates against transcript.

        Gemini detects ads via audio characteristics (different voices, music, production).
        This is reliable for dynamic insertion ads in pre/post-roll positions.
        However, Gemini sometimes hallucinates mid-roll timestamps.

        Validation strategy:
        - PRE-ROLL (first 120s): Trust dynamic ads - these are reliable
        - POST-ROLL (last 180s): Trust dynamic ads - these are reliable
        - MID-ROLL: Validate against transcript keywords (hallucinations more likely)

        Args:
            gemini_candidates: List of Gemini candidate dicts
            segments: Transcript segments
            sponsors: List of sponsor names
            buffer_seconds: Buffer around candidate to search
            duration: Total audio duration for post-roll detection

        Returns:
            Tuple of (validated_candidates, rejected_candidates)
        """
        if not gemini_candidates or not segments:
            return gemini_candidates, []

        # Pre-roll and post-roll boundaries
        PRE_ROLL_END = 120.0  # First 2 minutes
        POST_ROLL_START = max(0, duration - 180.0)  # Last 3 minutes

        # Build keyword set for mid-roll validation
        ad_keywords = {
            "sponsor", "sponsored", "brought to you", "thanks to",
            "promo code", "use code", "discount", "% off", "percent off",
            ".com/", ".com slash", "check out", "sign up", "free trial",
            "go to", "visit", "head to",
        }
        sponsor_keywords = {s.lower() for s in sponsors}

        validated = []
        rejected = []

        for candidate in gemini_candidates:
            start = candidate.get("start", 0)
            end = candidate.get("end", 0)
            ad_type = candidate.get("ad_type", "unknown")

            # Pre-roll dynamic ads: TRUST them - Gemini is very reliable here
            # Dynamic insertion ads have distinct audio (different voice, music, production)
            is_pre_roll = start < PRE_ROLL_END
            is_post_roll = duration > 0 and start >= POST_ROLL_START
            is_dynamic = ad_type in ("dynamic_insertion", "network_bumper")

            if is_dynamic and (is_pre_roll or is_post_roll):
                # Trust Gemini's audio-based detection for pre/post-roll dynamic ads
                validated.append(candidate)
                continue

            # Independently localize named-brand evidence even when the original
            # candidate happens to contain a generic CTA. Validation alone used
            # to accept shifted spans such as a Hampton ad reported one minute
            # late because "check out" appeared inside the ±30s buffer.
            localized = self._rescue_misaligned_gemini_candidate(
                candidate,
                segments,
                sponsor_keywords,
                duration,
            )
            if localized and self._candidate_alignment_is_unsafe(candidate, localized):
                validated.append(localized)
                print(
                    f"    Relocated unsafe Gemini candidate {start:.0f}-{end:.0f}s "
                    f"-> {localized['start']:.0f}-{localized['end']:.0f}s "
                    f"after boundary/length check"
                )
                continue

            # Mid-roll ads need transcript validation (Gemini hallucinates these more)
            context_start = max(0, start - buffer_seconds)
            context_end = end + buffer_seconds

            context_text = ""
            for seg in segments:
                if seg.end >= context_start and seg.start <= context_end:
                    context_text += " " + seg.text

            context_lower = context_text.lower()

            # Check for any sponsor name in context
            has_sponsor = any(s in context_lower for s in sponsor_keywords)

            # Check for ad keywords in context
            has_ad_keyword = any(kw in context_lower for kw in ad_keywords)

            # Also check for Gemini's detected sponsor name in context
            gemini_sponsor = candidate.get("sponsor", "").lower()
            has_gemini_sponsor = gemini_sponsor and gemini_sponsor in context_lower

            if has_sponsor or has_ad_keyword or has_gemini_sponsor:
                validated.append(candidate)
            else:
                rescued = self._rescue_misaligned_gemini_candidate(
                    candidate,
                    segments,
                    sponsor_keywords,
                    duration,
                )
                if rescued:
                    validated.append(rescued)
                    print(
                        f"    Rescued Gemini candidate {start:.0f}-{end:.0f}s "
                        f"-> {rescued['start']:.0f}-{rescued['end']:.0f}s via transcript evidence"
                    )
                else:
                    rejected.append(candidate)
                    print(f"    Rejected Gemini candidate {start:.0f}-{end:.0f}s: no ad evidence in transcript")

        return validated, rejected

    def _get_combined_transcript_context(
        self,
        segments: list,
        candidates: list[dict],
        buffer_seconds: float = 30.0,
        max_chars: int = 15000,
    ) -> str:
        """Extract candidate-centered transcript blocks without losing the tail.

        A single min/max window can span an entire long episode. Head-only
        truncation then hides late candidates such as post-roll ads. Build one
        bounded block per candidate and, if necessary, divide the character
        budget across blocks so every candidate remains represented.
        """
        if not candidates or not segments:
            return ""

        blocks = []
        for index, candidate in enumerate(sorted(candidates, key=lambda c: c["start"])):
            context_start = max(0.0, candidate["start"] - buffer_seconds)
            context_end = candidate["end"] + buffer_seconds
            parts = [
                f"[{seg.start:.0f}s] {seg.text}"
                for seg in segments
                if seg.end >= context_start and seg.start <= context_end
            ]
            if parts:
                blocks.append(
                    f"--- Candidate {index + 1}: "
                    f"{candidate['start']:.0f}-{candidate['end']:.0f}s ---\n"
                    + "\n".join(parts)
                )

        if not blocks:
            return ""

        result = "\n\n".join(blocks)
        if len(result) <= max_chars:
            return result

        separator_budget = max(0, (len(blocks) - 1) * 2)
        per_block_budget = max(1, (max_chars - separator_budget) // len(blocks))
        marker = "\n[...candidate context truncated...]\n"
        truncated_blocks = []
        for block in blocks:
            if len(block) <= per_block_budget:
                truncated_blocks.append(block)
                continue
            if per_block_budget <= len(marker):
                truncated_blocks.append(block[:per_block_budget])
                continue
            side_budget = (per_block_budget - len(marker)) // 2
            tail_budget = per_block_budget - len(marker) - side_budget
            truncated_blocks.append(
                block[:side_budget] + marker + block[-tail_budget:]
            )

        return "\n\n".join(truncated_blocks)

    def _simple_merge_candidates(
        self,
        gemini_candidates: list[dict],
        keyword_candidates: list[dict],
    ) -> list[AdSpan]:
        """Simple merge fallback: union of candidates, merge overlapping.

        Preserves source tracking.
        """
        # Generic pre/outro regions are discovery hints, not verified ads. If a
        # Gemini candidate overlaps one, omit the generic region so it cannot
        # inherit Gemini's confidence and expand a short ad into a two-minute
        # destructive cut.
        filtered_keyword_candidates = []
        for candidate in keyword_candidates:
            matched = set(candidate.get("matched_keywords", []))
            reason = candidate.get("reason", "")
            is_positional_only = bool(
                matched.intersection({"pre_roll_region", "outro_region"})
                or "pre_roll_region" in reason
                or "outro_region" in reason
            )
            overlaps_gemini = any(
                min(candidate["end"], gemini["end"])
                > max(candidate["start"], gemini["start"])
                for gemini in gemini_candidates
            )
            if is_positional_only and overlaps_gemini:
                continue
            filtered_keyword_candidates.append(candidate)

        all_candidates = gemini_candidates + filtered_keyword_candidates
        if not all_candidates:
            return []

        # Sort by start time
        sorted_candidates = sorted(all_candidates, key=lambda c: c["start"])

        merged = []
        current = sorted_candidates[0].copy()
        current["sources"] = [current.get("source", "unknown")]

        for c in sorted_candidates[1:]:
            if c["start"] <= current["end"] + 5:  # Merge if within 5 seconds
                current["end"] = max(current["end"], c["end"])
                current["confidence"] = max(current["confidence"], c["confidence"])
                # Track all sources
                source = c.get("source", "unknown")
                if source not in current["sources"]:
                    current["sources"].append(source)
                # Combine reasons
                current["reason"] = f"{current.get('reason', '')}; {c.get('reason', '')}"
                # Preserve ad_type (prefer existing or Gemini's type)
                if not current.get("ad_type") and c.get("ad_type"):
                    current["ad_type"] = c["ad_type"]
            else:
                merged.append(current)
                current = c.copy()
                current["sources"] = [current.get("source", "unknown")]

        merged.append(current)

        return [
            AdSpan(
                start=c["start"],
                end=c["end"],
                confidence=c["confidence"],
                reason=c["reason"][:200],  # Truncate long reasons
                candidate_indices=[],
                sources=c["sources"],
                ad_type=c.get("ad_type"),
            )
            for c in merged
        ]

    def _verify_long_ad_spans(
        self,
        ad_spans: list[AdSpan],
        segments: list,
        sponsors,
        threshold: float = LONG_AD_SPAN_THRESHOLD,
        buffer: float = 15.0,  # Buffer around detected boundaries
        max_evidence_gap: float = 60.0,  # Max evidence-free gap before splitting
        gemini_candidates: list[dict] | None = None,
    ) -> list[AdSpan]:
        """Verify and trim ad spans that exceed the threshold duration.

        Long ad spans from LLM merge are often over-expanded. This verifies
        them against the transcript by looking for actual sponsor mentions.

        Earlier versions anchored on the first and last segments with ad
        evidence and kept everything between, so two scattered sponsor mentions
        separated by minutes of ordinary conversation would bridge into one
        huge span of real content. Instead, group evidence into contiguous
        clusters (allowing brief evidence-free gaps for natural ad pacing) and
        emit one trimmed sub-span per cluster.

        Args:
            ad_spans: List of AdSpan objects from LLM merge
            segments: Transcript segments
            sponsors: SponsorInfo object
            threshold: Duration threshold in seconds (spans longer get verified)
            buffer: Buffer to add around detected boundaries
            max_evidence_gap: Maximum evidence-free gap (seconds) tolerated
                within a single ad cluster before the span is split

        Returns:
            List of verified/trimmed AdSpan objects
        """
        if not segments:
            return ad_spans

        # Build sponsor keywords set
        sponsor_keywords = set()
        if sponsors and sponsors.sponsors:
            for s in sponsors.sponsors:
                sponsor_keywords.add(s.name.lower())
                # Also add common variations
                if s.url:
                    # Extract domain from URL
                    domain = s.url.replace("https://", "").replace("http://", "").split("/")[0]
                    sponsor_keywords.add(domain.lower())

        # Strong standalone ad phrases - these are specific enough to indicate an ad by themselves
        standalone_ad_phrases = {
            "brought to you by", "sponsored by", "our sponsor", "our sponsors",
            "promo code", "use code", "discount code",
        }
        # Weaker intro phrases - these need a sponsor name nearby to count
        # "thanks to" alone matches things like "thanks to you guys in the Club"
        weak_intro_phrases = {
            "thanks to", "thank you to", "want to thank", "like to thank",
        }

        verified_spans = []

        for ad in ad_spans:
            duration = ad.end - ad.start

            # Short ads pass through unchanged
            if duration <= threshold:
                verified_spans.append(ad)
                continue

            # A long span a Gemini host_read independently vouches for is a
            # genuine continuous read (e.g. a TWiT host read). Protect it from
            # trimming/splitting so the host-read guardrail holds end-to-end,
            # not just at the mega-refine stage.
            if self._gemini_vouches_long_read(ad, gemini_candidates):
                print(f"    Keeping long span {ad.start:.0f}-{ad.end:.0f}s (Gemini host_read vouched)")
                verified_spans.append(ad)
                continue

            # Long ad - verify against transcript
            print(f"    Verifying long ad span: {ad.start:.0f}-{ad.end:.0f}s ({duration:.0f}s)")

            # Find all segments within the ad span
            span_segments = [
                seg for seg in segments
                if seg.start >= ad.start and seg.end <= ad.end
            ]

            if not span_segments:
                # No transcript segments - keep original but flag
                print(f"      No transcript segments found, keeping original")
                verified_spans.append(ad)
                continue

            # First pass: identify segments with sponsor keywords
            # This is used to validate weak intro phrases
            segments_with_sponsor = set()
            for i, seg in enumerate(span_segments):
                text_lower = seg.text.lower()
                if any(kw in text_lower for kw in sponsor_keywords):
                    segments_with_sponsor.add(i)

            # Collect every segment that carries ad evidence (start, end)
            evidence_intervals: list[tuple[float, float]] = []
            for i, seg in enumerate(span_segments):
                text_lower = seg.text.lower()

                # Check for sponsor keywords (most reliable)
                has_sponsor = any(kw in text_lower for kw in sponsor_keywords)

                # Check for strong standalone phrases
                has_standalone = any(phrase in text_lower for phrase in standalone_ad_phrases)

                # Check for weak intro phrases (need sponsor nearby)
                has_weak_intro = any(phrase in text_lower for phrase in weak_intro_phrases)

                # Weak intro is only valid if there's a sponsor within 3 segments
                weak_intro_valid = False
                if has_weak_intro:
                    for j in range(max(0, i - 3), min(len(span_segments), i + 4)):
                        if j in segments_with_sponsor:
                            weak_intro_valid = True
                            break

                # Count as ad evidence if:
                # - Has sponsor name directly, OR
                # - Has strong standalone phrase, OR
                # - Has weak intro phrase WITH sponsor nearby
                if has_sponsor or has_standalone or weak_intro_valid:
                    evidence_intervals.append((seg.start, seg.end))

            if not evidence_intervals:
                # No ad evidence found - reject this span
                print(f"      No sponsor/ad evidence found, rejecting span")
                continue

            # Group evidence into contiguous clusters. A gap larger than
            # max_evidence_gap means the span bridged into unrelated content,
            # so we split rather than keep the conversation between mentions.
            clusters: list[list[tuple[float, float]]] = [[evidence_intervals[0]]]
            for interval in evidence_intervals[1:]:
                if interval[0] - clusters[-1][-1][1] <= max_evidence_gap:
                    clusters[-1].append(interval)
                else:
                    clusters.append([interval])

            if len(clusters) > 1:
                print(f"      Split into {len(clusters)} ad clusters (evidence gaps > {max_evidence_gap:.0f}s)")

            for cluster in clusters:
                cluster_start = cluster[0][0]
                cluster_end = cluster[-1][1]
                new_start = max(ad.start, cluster_start - buffer)
                new_end = min(ad.end, cluster_end + buffer)
                if new_end <= new_start:
                    continue
                new_duration = new_end - new_start

                if new_duration < duration * 0.5:
                    # Significant trim - report it
                    print(f"      Trimmed from {duration:.0f}s to {new_duration:.0f}s ({new_start:.0f}-{new_end:.0f}s)")

                verified_spans.append(AdSpan(
                    start=new_start,
                    end=new_end,
                    confidence=ad.confidence,
                    reason=ad.reason + " (verified)",
                    candidate_indices=ad.candidate_indices,
                    sources=ad.sources,
                    ad_type=ad.ad_type,
                ))

        # Splitting/trimming can create adjacent or overlapping sub-spans; merge
        # any that now touch so downstream consumers see clean spans.
        return self._merge_overlapping_spans(verified_spans)

    def _merge_overlapping_spans(
        self,
        ad_spans: list[AdSpan],
        gap: float = 1.0,
    ) -> list[AdSpan]:
        """Merge ad spans that overlap or sit within ``gap`` seconds.

        Also drops degenerate (zero/negative-length) spans so the post-
        processing pipeline never hands an invalid cut to the splicer.
        """
        valid = [s for s in ad_spans if s.end > s.start]
        if not valid:
            return []

        ordered = sorted(valid, key=lambda s: s.start)
        merged = [ordered[0]]
        for span in ordered[1:]:
            current = merged[-1]
            if span.start <= current.end + gap:
                merged[-1] = AdSpan(
                    start=current.start,
                    end=max(current.end, span.end),
                    confidence=max(current.confidence, span.confidence),
                    reason=current.reason,
                    # Union provenance so merging never silently drops a
                    # source (e.g. "gemini") or ad_type from a later span.
                    candidate_indices=list(dict.fromkeys(current.candidate_indices + span.candidate_indices)),
                    sources=list(dict.fromkeys(current.sources + span.sources)),
                    ad_type=current.ad_type or span.ad_type,
                )
            else:
                merged.append(span)
        return merged

    def _validate_sponsor_coverage(
        self,
        ad_spans: list[AdSpan],
        segments: list,
        sponsors,
        duration: float,
    ) -> tuple[list[str], list[str], dict]:
        """Validate that detected ads cover all sponsors from description.

        Automated validation step that:
        1. Checks which sponsors are covered by detected ads
        2. Identifies missing sponsors
        3. Flags anomalies (e.g., way more ads than sponsors)

        Args:
            ad_spans: List of detected ad spans
            segments: Transcript segments
            sponsors: SponsorInfo object from description
            duration: Total audio duration

        Returns:
            Tuple of (covered_sponsors, missing_sponsors, validation_info)
        """
        if not sponsors or not sponsors.sponsors:
            return [], [], {"no_sponsors_in_description": True}

        sponsor_names = [s.name for s in sponsors.sponsors]
        covered_sponsors: list[str] = []
        missing_sponsors: list[str] = []

        from adnihilator.sponsors import generate_sponsor_keywords
        sponsor_keywords: dict[str, list[str]] = {}
        for sponsor in sponsors.sponsors:
            sponsor_keywords[sponsor.name] = generate_sponsor_keywords(sponsor)

        ad_texts: list[str] = []
        for ad in ad_spans:
            ad_text = ""
            for seg in segments:
                if seg.end >= ad.start and seg.start <= ad.end:
                    ad_text += " " + seg.text
            ad_texts.append(ad_text.lower())

        for sponsor_name, keywords in sponsor_keywords.items():
            found = False
            for ad_text_lower in ad_texts:
                for kw in keywords:
                    if re.search(r'\b' + re.escape(kw) + r'\b', ad_text_lower):
                        found = True
                        break
                if found:
                    break

            if found:
                covered_sponsors.append(sponsor_name)
            else:
                missing_sponsors.append(sponsor_name)

        validation_info = {
            "total_sponsors": len(sponsor_names),
            "covered_count": len(covered_sponsors),
            "missing_count": len(missing_sponsors),
            "ad_count": len(ad_spans),
            "covered_sponsors": covered_sponsors,
            "missing_sponsors": missing_sponsors,
        }

        if len(ad_spans) > len(sponsor_names) * 2 and len(sponsor_names) > 0:
            validation_info["anomaly"] = "more_ads_than_expected"
            print(f"    Warning: {len(ad_spans)} ads detected but only {len(sponsor_names)} sponsors in description")

        if missing_sponsors:
            print(f"    Missing sponsors: {', '.join(missing_sponsors)}")

        return covered_sponsors, missing_sponsors, validation_info

    def _hunt_missing_sponsors(
        self,
        segments: list,
        ad_spans: list[AdSpan],
        missing_sponsors: list[str],
        sponsors,
        duration: float,
    ) -> tuple[list[AdSpan], dict | None]:
        """Search for missing sponsors in gaps between detected ads.

        Args:
            segments: Transcript segments
            ad_spans: Currently detected ad spans
            missing_sponsors: List of sponsor names not yet found
            sponsors: Full SponsorInfo object
            duration: Total audio duration

        Returns:
            Tuple of (new_ad_spans, llm_usage) for any newly discovered ads
        """
        if not missing_sponsors or not segments:
            return [], None

        MIN_GAP_SECONDS = 300
        MAX_GAPS_TO_SEARCH = 3

        gaps: list[tuple[float, float]] = []
        sorted_spans = sorted(ad_spans, key=lambda s: s.start)

        prev_end = 0.0
        for span in sorted_spans:
            if span.start - prev_end > MIN_GAP_SECONDS:
                gaps.append((prev_end, span.start))
            prev_end = max(prev_end, span.end)

        if duration - prev_end > MIN_GAP_SECONDS:
            gaps.append((prev_end, duration))

        if not gaps:
            return [], None

        from adnihilator.sponsors import generate_sponsor_keywords
        missing_keywords: dict[str, list[str]] = {}
        for sponsor in sponsors.sponsors:
            if sponsor.name in missing_sponsors:
                missing_keywords[sponsor.name] = generate_sponsor_keywords(sponsor)

        new_spans: list[AdSpan] = []
        total_usage: dict | None = None
        found_sponsors: set[str] = set()

        for gap_start, gap_end in gaps[:MAX_GAPS_TO_SEARCH]:
            gap_segments = [
                seg for seg in segments
                if seg.end >= gap_start and seg.start <= gap_end
            ]

            if not gap_segments:
                continue

            gap_text = " ".join(seg.text for seg in gap_segments).lower()

            for sponsor_name, keywords in missing_keywords.items():
                if sponsor_name in found_sponsors:
                    continue

                for kw in keywords:
                    if re.search(r'\b' + re.escape(kw) + r'\b', gap_text):
                        print(f"    Found potential {sponsor_name} ad in gap {gap_start:.0f}-{gap_end:.0f}s")

                        hunt_spans, usage = self._llm_hunt_in_window(
                            segments, sponsor_name, gap_start, gap_end, duration
                        )

                        new_spans.extend(hunt_spans)
                        if usage:
                            if total_usage is None:
                                total_usage = usage.copy()
                            else:
                                total_usage["input_tokens"] = total_usage.get("input_tokens", 0) + usage.get("input_tokens", 0)
                                total_usage["output_tokens"] = total_usage.get("output_tokens", 0) + usage.get("output_tokens", 0)

                        if hunt_spans:
                            found_sponsors.add(sponsor_name)
                        break

        return new_spans, total_usage

    def _llm_hunt_in_window(
        self,
        segments: list,
        sponsor_name: str,
        window_start: float,
        window_end: float,
        duration: float,
    ) -> tuple[list[AdSpan], dict | None]:
        """Use LLM to find exact ad boundaries for a sponsor in a window.

        Args:
            segments: All transcript segments
            sponsor_name: Name of sponsor to hunt for
            window_start: Start of search window (seconds)
            window_end: End of search window (seconds)
            duration: Total audio duration

        Returns:
            Tuple of (ad_spans, usage_dict)
        """
        llm_client = create_llm_client(self.config)
        if not isinstance(llm_client, OpenAIClient):
            return [], None

        window_segments = [
            seg for seg in segments
            if seg.end >= window_start and seg.start <= window_end
        ]

        if not window_segments:
            return [], None

        MAX_HUNT_TRANSCRIPT_CHARS = 8000

        transcript_lines = []
        for seg in window_segments:
            transcript_lines.append(f"[{seg.start:.0f}s] {seg.text}")

        transcript_text = "\n".join(transcript_lines)
        if len(transcript_text) > MAX_HUNT_TRANSCRIPT_CHARS:
            transcript_text = transcript_text[:MAX_HUNT_TRANSCRIPT_CHARS] + "\n[...truncated...]"

        try:
            from openai import OpenAI
            client = OpenAI(api_key=llm_client.api_key, base_url=llm_client.base_url)

            prompt = f"""Find the exact boundaries of the ad for "{sponsor_name}" in this transcript.

Transcript (window {window_start:.0f}s - {window_end:.0f}s):
{transcript_text}

Look for:
- Sponsor introduction ("brought to you by", "thanks to", etc.)
- Product pitch and benefits
- Call to action (URL, promo code)
- Transition back to main content

Return JSON:
{{
    "found": true/false,
    "ad_start": <seconds>,
    "ad_end": <seconds>,
    "confidence": 0.0-1.0,
    "reason": "<brief explanation>"
}}"""

            response = client.chat.completions.create(
                model=self.config.llm.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"},
            )

            import json
            result = json.loads(completed_openai_text(response))

            usage = {
                "provider": "openai",
                "model": self.config.llm.model,
                "input_tokens": response.usage.prompt_tokens if response.usage else 0,
                "output_tokens": response.usage.completion_tokens if response.usage else 0,
            }

            if result.get("found") is True:
                decision = TranscriptAdDetection.model_validate(result)
                start = max(window_start, decision.ad_start)
                end = min(window_end, decision.ad_end)

                if start < end:
                    return [AdSpan(
                        start=start,
                        end=end,
                        confidence=decision.confidence,
                        reason=f"hunt_mode: {decision.reason if 'reason' in decision.model_fields_set else 'found ' + sponsor_name}",
                        sources=["hunt"],
                        candidate_indices=[],
                    )], usage

            return [], usage

        except Exception as e:
            print(f"    Hunt LLM failed: {redact_secrets(str(e), extra_secrets=[llm_client.api_key])}")
            return [], None

    def _final_llm_review(
        self,
        ad_spans: list[AdSpan],
        segments: list,
        sponsors,
        duration: float,
        validation_info: dict,
    ) -> tuple[list[AdSpan], dict | None]:
        """Final LLM review pass to holistically validate all detected ads.

        This is the last sanity check before splicing. The LLM reviews:
        1. All detected ads and their timestamps
        2. Sponsor coverage
        3. Any anomalies flagged by automated validation
        4. Overall coherence of the detection results

        Args:
            ad_spans: All detected ad spans
            segments: Transcript segments
            sponsors: SponsorInfo object
            duration: Total audio duration
            validation_info: Results from _validate_sponsor_coverage()

        Returns:
            Tuple of (validated_ad_spans, usage_dict)
        """
        llm_client = create_llm_client(self.config)
        if not isinstance(llm_client, OpenAIClient):
            return ad_spans, None

        if not ad_spans:
            return ad_spans, None

        ads_summary = []
        for i, ad in enumerate(ad_spans):
            ad_text = ""
            for seg in segments:
                if seg.end >= ad.start and seg.start <= ad.end:
                    ad_text += seg.text + " "

            ads_summary.append({
                "index": i,
                "start": ad.start,
                "end": ad.end,
                "duration": ad.end - ad.start,
                "confidence": ad.confidence,
                "sources": ad.sources if hasattr(ad, 'sources') else [],
                "reason": ad.reason,
                "transcript_snippet": ad_text[:1200] + "..." if len(ad_text) > 1200 else ad_text,
            })

        sponsor_names = [s.name for s in sponsors.sponsors] if sponsors and sponsors.sponsors else []

        try:
            from openai import OpenAI
            import json

            client = OpenAI(api_key=llm_client.api_key, base_url=llm_client.base_url)

            prompt = f"""Final review of ad detection results before splicing.

EPISODE INFO:
- Duration: {duration:.0f} seconds ({duration/60:.1f} minutes)
- Sponsors from description: {sponsor_names}

VALIDATION RESULTS:
- Sponsors covered: {validation_info.get('covered_sponsors', [])}
- Sponsors missing: {validation_info.get('missing_sponsors', [])}
- Total ads detected: {len(ad_spans)}
- Anomalies: {validation_info.get('anomaly', 'none')}

DETECTED ADS:
{json.dumps(ads_summary, indent=2)}

REVIEW TASKS:
1. Verify each ad looks legitimate (has sponsor content, not false positive)
2. Check if any ads should be REJECTED (e.g., clearly not an ad, wrong boundaries)
3. Check if overlapping or touching ads should be MERGED. Never merge separated
   reads, even for the same sponsor: merging cuts all audio between them.
4. Flag any concerns about the detection quality

Return JSON in this exact format:
{{
    "approved_ads": [<list of ad indices to KEEP>],
    "rejected_ads": [
        {{"index": <int>, "reason": "<why rejected>"}}
    ],
    "merge_suggestions": [
        {{"indices": [<list of indices to merge>], "reason": "<why>"}}
    ],
    "overall_confidence": 0.0-1.0,
    "concerns": ["<any concerns about detection quality>"]
}}

Be CONSERVATIVE - only reject ads if you're confident they're false positives.
If in doubt, reject the cut: preserving podcast content is safer than removing
a questionable segment. A missed ad can be corrected on reprocessing; deleted
content cannot be recovered from the processed file."""

            response = client.chat.completions.create(
                model=self.config.llm.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"},
            )

            usage = {
                "provider": "openai",
                "model": self.config.llm.model,
                "input_tokens": response.usage.prompt_tokens if response.usage else 0,
                "output_tokens": response.usage.completion_tokens if response.usage else 0,
            }

            content = completed_openai_text(response)
            result = FinalAdReview.model_validate_json(content)
            original_count = len(ad_spans)
            referenced_indices = (
                result.approved_ads
                + [rejection.index for rejection in result.rejected_ads]
                + [index for merge in result.merge_suggestions for index in merge.indices]
            )
            if any(index >= original_count for index in referenced_indices):
                raise ValueError("Final review index is outside the supplied ads")

            approved_indices = set(result.approved_ads)
            rejected = result.rejected_ads
            merge_suggestions = result.merge_suggestions
            concerns = result.concerns

            if concerns:
                for concern in concerns:
                    print(f"    Review concern: {concern}")

            for rej in rejected:
                idx = rej.index
                reason = rej.reason
                if idx is not None and 0 <= idx < len(ad_spans):
                    ad = ad_spans[idx]
                    if "transcript_explicit" in ad.sources:
                        print(
                            f"    Keeping ad {idx} ({ad.start:.0f}-{ad.end:.0f}s): "
                            "explicit transcript intro + ending evidence"
                        )
                        continue
                    print(f"    Rejecting ad {idx} ({ad.start:.0f}-{ad.end:.0f}s): {reason}")
                    approved_indices.discard(idx)

            for merge in merge_suggestions:
                indices = merge.indices
                valid_indices = [i for i in indices if 0 <= i < len(ad_spans) and i in approved_indices]
                if len(valid_indices) >= 2:
                    to_merge = sorted(
                        (ad_spans[i] for i in valid_indices), key=lambda span: span.start
                    )
                    # A review can consolidate existing cuts, but cannot authorize
                    # removing new audio in the gaps between separate ad reads.
                    covered_end = to_merge[0].end
                    has_gap = False
                    for span in to_merge[1:]:
                        if span.start > covered_end:
                            has_gap = True
                            print(
                                f"    Ignoring unsafe merge {valid_indices}: "
                                "separated ad spans; keeping individual cuts"
                            )
                            break
                        covered_end = max(covered_end, span.end)
                    if has_gap:
                        continue
                    print(f"    Merging ads {valid_indices}: {merge.reason}")
                    merged = AdSpan(
                        start=min(s.start for s in to_merge),
                        end=max(s.end for s in to_merge),
                        confidence=max(s.confidence for s in to_merge),
                        reason="merged: " + to_merge[0].reason,
                        sources=list(set(s for span in to_merge for s in (span.sources if hasattr(span, 'sources') else []))),
                        candidate_indices=[],
                    )
                    for i in valid_indices:
                        approved_indices.discard(i)
                    ad_spans.append(merged)
                    approved_indices.add(len(ad_spans) - 1)

            final_spans = [ad_spans[i] for i in sorted(approved_indices) if i < len(ad_spans)]
            final_spans.sort(key=lambda x: x.start)

            overall_confidence = result.overall_confidence
            usage["overall_confidence"] = overall_confidence
            if overall_confidence is None:
                print("    Final review confidence: not provided")
            else:
                print(f"    Final review confidence: {overall_confidence:.0%}")

            return final_spans, usage

        except Exception as e:
            raise DetectionSafetyError(
                f"Required final LLM review failed; refusing to splice episode: {redact_secrets(str(e), extra_secrets=[llm_client.api_key])}"
            ) from None

    def _llm_merge_candidates(
        self,
        gemini_candidates: list[dict],
        keyword_candidates: list[dict],
        segments: list,
        sponsors,
        duration: float,
    ) -> tuple[list[AdSpan], dict | None]:
        """Use LLM to merge candidates from both detection methods.

        Returns:
            Tuple of (ad_spans, llm_usage_dict or None)
            Always returns usage if LLM was called (even on error/empty result)
        """
        all_candidates = gemini_candidates + keyword_candidates

        # Short-circuit if no candidates
        if not all_candidates:
            return [], None

        # Build efficient context
        transcript_context = self._get_combined_transcript_context(segments, all_candidates)

        prompt_data = {
            "gemini_candidates": gemini_candidates,
            "keyword_candidates": keyword_candidates,
            "transcript_context": transcript_context,
            "sponsors": [s.name for s in sponsors.sponsors] if sponsors and sponsors.sponsors else [],
            "duration": duration,
        }

        llm_client = create_llm_client(self.config)
        usage = None

        if isinstance(llm_client, OpenAIClient):
            try:
                spans, usage = llm_client.merge_and_refine(prompt_data, self.config)
                # Empty result = LLM says "no ads" - this is valid, NOT a failure
                # Only fallback on actual exception (parse error, API error, etc.)
                return spans, usage
            except Exception as e:
                raise DetectionSafetyError(
                    f"Required LLM merge failed; refusing to splice episode: {redact_secrets(str(e), extra_secrets=[llm_client.api_key])}"
                ) from None

        # No LLM client available - use simple merge
        return self._simple_merge_candidates(gemini_candidates, keyword_candidates), None

    def _apply_gemini_boundaries(
        self,
        ad_spans: list[AdSpan],
        gemini_candidates: list[dict],
        min_overlap: float = 0.25,
    ) -> list[AdSpan]:
        """Tighten merged spans toward an overlapping Gemini candidate's edges.

        Gemini detects ads from audio characteristics (distinct voice, music,
        production) and produces tighter, more reliable boundaries than the
        keyword heuristic, which over-extends from scattered trigger words. When
        a merged span overlaps a Gemini candidate, shrink the merged span inward
        toward the overlap region. Keywords still drive recall (which regions
        are worth removing); Gemini drives the precise cut points.

        This is deliberately **shrink-only**: a boundary only moves inward, never
        outward. That keeps the change a boundary *correction* (trimming
        keyword over-extension) rather than a recall change that could remove
        more audio, and it guarantees the result stays within the original
        span's range (so timestamps remain non-negative and in-range, and two
        spans sharing one wide Gemini candidate cannot collapse into one).

        The Gemini candidate must overlap at least ``min_overlap`` of the merged
        span to count as "the same ad".

        A long span a Gemini ``host_read`` already vouches for is left untouched
        (see ``_gemini_vouches_long_read``): Gemini's own boundaries are what we
        would snap to anyway, and skipping it keeps the long-host-read guardrail
        truly end-to-end (never shortened by any post-processing stage).
        """
        if not ad_spans or not gemini_candidates:
            return ad_spans

        adjusted: list[AdSpan] = []
        for span in ad_spans:
            span_len = span.end - span.start
            if span_len <= 0:
                adjusted.append(span)
                continue

            if self._gemini_vouches_long_read(span, gemini_candidates):
                adjusted.append(span)
                continue

            best = None
            best_overlap = 0.0
            for cand in gemini_candidates:
                c_start = cand.get("start", 0.0)
                c_end = cand.get("end", 0.0)
                overlap = min(span.end, c_end) - max(span.start, c_start)
                if overlap <= 0:
                    continue
                if overlap / span_len >= min_overlap and overlap > best_overlap:
                    best = cand
                    best_overlap = overlap

            if best is None:
                adjusted.append(span)
                continue

            # Shrink-only: clamp each boundary inward to the Gemini candidate.
            new_start = max(span.start, best.get("start", span.start))
            new_end = min(span.end, best.get("end", span.end))

            if new_end <= new_start:
                adjusted.append(span)
                continue

            sources = list(span.sources)
            if "gemini" not in sources:
                sources.append("gemini")
            adjusted.append(AdSpan(
                start=new_start,
                end=new_end,
                confidence=span.confidence,
                reason=span.reason,
                candidate_indices=span.candidate_indices,
                sources=sources,
                ad_type=span.ad_type or best.get("ad_type"),
            ))

        return adjusted

    @staticmethod
    def _needs_final_review(
        ad_spans: list[AdSpan],
        missing_sponsors: list[str],
        hunt_added: bool,
        validation_info: dict,
    ) -> bool:
        """Decide whether the expensive final LLM review pass is warranted.

        A clean result (all sponsors covered, no anomaly, no hunt additions, no
        remaining long spans, and sponsor coverage was actually checkable) is
        already high-confidence, so the review pass would add cost without
        improving accuracy. Review only when a concrete signal remains.
        """
        return bool(WorkerDaemon._review_reasons(
            ad_spans, missing_sponsors, hunt_added, validation_info
        ))

    @staticmethod
    def _review_reasons(
        ad_spans: list[AdSpan], missing_sponsors: list[str], hunt_added: bool, validation_info: dict,
    ) -> list[str]:
        """Record why snippet review is warranted, separately from its confidence."""
        signals = {
            "missing_sponsors": bool(missing_sponsors),
            "hunt_added": hunt_added,
            "anomaly": validation_info.get("anomaly"),
            "unknown_sponsors": validation_info.get("no_sponsors_in_description"),
            "long_span": any(s.end - s.start > LONG_AD_SPAN_THRESHOLD for s in ad_spans),
        }
        return [name for name, present in signals.items() if present]

    @staticmethod
    def _clamp_spans_to_duration(
        ad_spans: list[AdSpan],
        duration: float,
    ) -> list[AdSpan]:
        """Clamp every span to ``[0, duration]`` and drop degenerate ones.

        Detection sources (notably Gemini) occasionally emit timestamps past the
        end of the file or below zero. Splicing those verbatim removes audio
        that does not exist or over-cuts a short episode. This is a final,
        no-inference safety net: clamp boundaries into range and drop any span
        that starts at/after the end or collapses to non-positive length.
        """
        if duration <= 0:
            return ad_spans

        clamped: list[AdSpan] = []
        for span in ad_spans:
            new_start = max(0.0, span.start)
            new_end = min(duration, span.end)
            if new_end <= new_start:
                continue
            if new_start == span.start and new_end == span.end:
                clamped.append(span)
                continue
            clamped.append(span.model_copy(update={"start": new_start, "end": new_end}))
        return clamped

    @staticmethod
    def _gemini_vouches_long_read(
        span: AdSpan,
        gemini_candidates: list[dict],
        coverage: float = 0.8,
    ) -> bool:
        """True if a Gemini ``host_read`` independently covers most of ``span``.

        When Gemini (audio-based) saw a single continuous host read spanning
        ``coverage`` of this span, the span is treated as a genuine long read
        (e.g. a TWiT host read) and is protected from any shortening. This is
        the guardrail that keeps real long reads intact end-to-end.
        """
        span_len = span.end - span.start
        if span_len <= 0:
            return False
        for c in gemini_candidates or []:
            if c.get("ad_type") != "host_read":
                continue
            overlap = min(span.end, c.get("end", 0.0)) - max(span.start, c.get("start", 0.0))
            c_len = c.get("end", 0.0) - c.get("start", 0.0)
            if overlap >= coverage * span_len and c_len >= coverage * span_len:
                return True
        return False

    @staticmethod
    def _truncate_transcript_head_tail(transcript: str, budget: int) -> str:
        """Fit ``transcript`` in ``budget`` chars, keeping both ends.

        A mega span can contain an early ad, a long stretch of normal talk, and
        a late ad. Head-only truncation would drop the late ad before the model
        ever sees it. When over budget, keep the first and last halves of the
        budget with an elision marker between them so ad copy at either end is
        preserved. Whole lines are kept where possible so timestamps stay valid.
        """
        if len(transcript) <= budget:
            return transcript
        marker = "\n[... middle of span omitted for length ...]\n"
        if budget < len(marker):
            # Budget too small to fit the elision marker; degrade to a plain
            # head truncation so the result still respects the budget.
            return transcript[:budget]
        # Reserve room for the marker so the result stays within budget.
        avail = budget - len(marker)
        head_len = avail // 2
        tail_len = avail - head_len
        head = transcript[:head_len]
        tail = transcript[-tail_len:] if tail_len else ""
        # Trim partial lines at the cut points so timestamps aren't mangled.
        if "\n" in head:
            head = head[: head.rfind("\n")]
        if "\n" in tail:
            tail = tail[tail.find("\n") + 1:]
        return f"{head}{marker}{tail}"

    def _refine_mega_spans(
        self,
        ad_spans: list[AdSpan],
        segments: list,
        sponsors,
        gemini_candidates: list[dict] | None = None,
        threshold: float = MEGA_AD_SPAN_THRESHOLD,
    ) -> tuple[list[AdSpan], dict | None]:
        """Targeted LLM refine for implausibly long ("mega") ad spans.

        A span longer than ``threshold`` (~10 min) is almost never one real ad
        read; it is keyword over-detection that swept up ordinary conversation
        between recurring sponsor mentions. Evidence clustering alone keeps too
        much of it because the mentions recur throughout. Ask the LLM to return
        the true ad sub-range(s) inside each mega span using the transcript.

        This is tightly gated so it costs almost nothing:
        - Only mega spans are sent (a tiny fraction of episodes have any).
        - A mega span a long Gemini host_read already vouches for is left alone
          (see ``_gemini_vouches_long_read``), so real long reads are never
          shortened.

        Conservative by construction: on any failure, empty/malformed response,
        or a model that isn't OpenAI, the original span is kept unchanged. If
        the LLM returns a partially malformed ``ad_ranges`` list, the whole
        original span is kept rather than risk dropping part of a real ad.

        Returns ``(ad_spans, usage_or_None)``.
        """
        gemini_candidates = gemini_candidates or []
        target_idx = {
            i for i, s in enumerate(ad_spans)
            if (s.end - s.start) > threshold
            and not self._gemini_vouches_long_read(s, gemini_candidates)
        }
        if not target_idx or not segments:
            return ad_spans, None

        llm_client = create_llm_client(self.config)
        if not isinstance(llm_client, OpenAIClient):
            return ad_spans, None

        sponsor_names = [s.name for s in sponsors.sponsors] if sponsors and sponsors.sponsors else []

        usage_total = {
            "provider": "openai",
            "model": self.config.llm.model,
            "input_tokens": 0,
            "output_tokens": 0,
        }
        called = False
        calls_made = 0
        refined: list[AdSpan] = []

        for idx, span in enumerate(ad_spans):
            if idx not in target_idx:
                refined.append(span)
                continue

            if calls_made >= MEGA_REFINE_MAX_CALLS_PER_EPISODE:
                # Cap reached: keep the original span (conservative). Avoids
                # unbounded fan-out on pathological over-detection.
                print(
                    f"    Mega-span {span.start:.0f}-{span.end:.0f}s: refine cap "
                    f"({MEGA_REFINE_MAX_CALLS_PER_EPISODE}) reached, keeping original"
                )
                refined.append(span)
                continue

            span_segments = [
                seg for seg in segments
                if seg.end >= span.start and seg.start <= span.end
            ]
            transcript = "\n".join(
                f"[{seg.start:.0f}-{seg.end:.0f}] {seg.text}" for seg in span_segments
            )
            if not transcript.strip():
                refined.append(span)
                continue

            prompt = f"""This is a single "ad" region detected by keyword heuristics, but it is
{span.end - span.start:.0f} seconds long ({(span.end - span.start)/60:.1f} min) - far too long for one
continuous ad read. It almost certainly swept up ordinary show content between
sponsor mentions. Identify ONLY the actual advertisement sub-range(s) inside it.

SPAN: {span.start:.0f}s to {span.end:.0f}s
KNOWN SPONSORS: {sponsor_names}

TRANSCRIPT (timestamps in seconds):
{self._truncate_transcript_head_tail(transcript, MEGA_REFINE_TRANSCRIPT_BUDGET)}

Return the true ad sub-ranges. Each must be a tight window around actual ad/
sponsor copy (host read, promo code, "brought to you by", URL/CTA). Do NOT
include normal discussion, interviews, or banter even if a sponsor is mentioned
in passing.

OUTPUT JSON:
{{"ad_ranges": [{{"start": <sec>, "end": <sec>, "reason": "<short>"}}]}}

If the entire span really is one continuous ad, return it unchanged as a single
range. If you cannot find any clear ad copy, return an empty list."""

            # Import/client construction is inside the try so any failure
            # (missing openai, bad creds, API error, parse error) falls back to
            # keeping the original span rather than aborting the job.
            try:
                from openai import OpenAI
                import json

                client = OpenAI(api_key=llm_client.api_key, base_url=llm_client.base_url)
                # Count the attempt before the call so the cap bounds API
                # attempts even when calls fail (timeout/5xx/auth), not just
                # successful responses.
                called = True
                calls_made += 1
                response = client.chat.completions.create(
                    model=self.config.llm.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    response_format={"type": "json_object"},
                )
                if response.usage:
                    usage_total["input_tokens"] += response.usage.prompt_tokens
                    usage_total["output_tokens"] += response.usage.completion_tokens
                result = json.loads(completed_openai_text(response))
            except Exception as e:
                print(f"    Mega-span refine failed ({redact_secrets(str(e), extra_secrets=[llm_client.api_key])}), keeping original span")
                refined.append(span)
                continue

            # A JSON-object response is expected, but an OpenAI-compatible
            # backend that ignores response_format could return a valid
            # non-object (list/str/number). Guard so .get cannot raise outside
            # the fallback and fail the whole job.
            ranges = result.get("ad_ranges") if isinstance(result, dict) else None
            if not isinstance(ranges, list):
                # Malformed response: keep the original rather than guess.
                refined.append(span)
                continue

            sub_spans: list[AdSpan] = []
            malformed = False
            for r in ranges:
                try:
                    raw_start = float(r["start"])
                    raw_end = float(r["end"])
                    if (isinstance(r["start"], bool) or isinstance(r["end"], bool)
                            or not math.isfinite(raw_start) or not math.isfinite(raw_end)
                            or raw_end <= raw_start):
                        malformed = True
                        break
                    rs = max(span.start, raw_start)
                    re_ = min(span.end, raw_end)
                except (KeyError, TypeError, ValueError):
                    # A malformed entry could be half of a real multi-part ad.
                    # Bail to the conservative original-span fallback rather
                    # than keep only the entries that happened to parse.
                    malformed = True
                    break
                if re_ <= rs:
                    malformed = True
                    break
                sub_spans.append(AdSpan(
                    start=rs,
                    end=re_,
                    confidence=span.confidence,
                    reason=f"mega-refine: {r.get('reason', span.reason)}"[:200],
                    candidate_indices=span.candidate_indices,
                    sources=list(dict.fromkeys((span.sources or []) + ["llm_refine"])),
                    ad_type=span.ad_type,
                ))

            if malformed:
                print(f"    Mega-span {span.start:.0f}-{span.end:.0f}s: malformed range entry, keeping original")
                refined.append(span)
                continue

            if not sub_spans:
                # Empty list means "no clear ad copy found". Removing the whole
                # span risks leaving a real ad in, so keep the original
                # (conservative: prefer over-removal we already had).
                refined.append(span)
                print(f"    Mega-span {span.start:.0f}-{span.end:.0f}s: no sub-ranges returned, keeping original")
                continue

            removed = (span.end - span.start) - sum(s.end - s.start for s in sub_spans)
            print(
                f"    Mega-span {span.start:.0f}-{span.end:.0f}s refined into "
                f"{len(sub_spans)} sub-span(s), freed {removed:.0f}s"
            )
            refined.extend(sub_spans)

        usage = usage_total if called else None
        return self._merge_overlapping_spans(refined), usage

    def process_job(self, job: EpisodeJob) -> None:
        """Process a single episode job.

        Args:
            job: The episode job to process
        """
        print(f"Processing: {job.title or job.guid}")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # Track LLM usage for this job
            llm_usage = None  # Will be populated if LLM is used
            detection_source = None  # Track which method detected ads
            transcript_detection_pending = False
            raw_gemini_candidates = []  # Store raw Gemini candidates for debugging

            # Extract sponsors from description
            print("  Extracting sponsors...")
            sponsor_info = extract_sponsors(
                job.description or "",
                llm_client=self._get_openai_client() if self.config.llm.provider == "openai" else None,
            )
            if sponsor_info.sponsors:
                print(f"    Found {len(sponsor_info.sponsors)} sponsors via {sponsor_info.extraction_method}")

            # TIER 1: Check for ad timestamps in description (FREE)
            ad_timestamps = extract_ad_timestamps(job.description or "")
            high_confidence_timestamps = [t for t in ad_timestamps if t.confidence >= 0.85]

            if high_confidence_timestamps:
                print(f"  Found {len(high_confidence_timestamps)} high-confidence ad timestamps in description")
                detection_source = "timestamps"

                # Convert timestamps to AdSpan format
                ad_spans = [
                    AdSpan(
                        start=t.start,
                        end=t.end,
                        confidence=t.confidence,
                        reason=f"From description: {t.label or 'Ad'} ({t.extraction_method})",
                        candidate_indices=[],
                    )
                    for t in high_confidence_timestamps
                ]

                # Download audio for splicing (still need it)
                print("  Downloading audio...")
                self.api_client.update_progress(job.id, "downloading")
                audio_path = tmpdir_path / "episode.mp3"
                self._download_audio(job.original_audio_url, audio_path)

                # Get duration
                duration = get_duration(str(audio_path))
                print(f"  Duration: {duration:.0f}s")

                # Description times describe a specific edit of the episode. If
                # they reach past this audio, it isn't that edit (e.g. different
                # dynamic ads), so cutting by them could remove real content.
                latest = max(t.end for t in high_confidence_timestamps)
                if latest > duration:
                    raise DetectionSafetyError(
                        f"Description timestamps reach {latest:.0f}s but audio is {duration:.0f}s; "
                        "refusing to cut by mismatched timestamps"
                    )

                # Skip directly to splicing (no transcription needed)
                segments = []
                candidates = []
                transcript_source = "none"

            else:
                # No timestamp-based detection, continue with other methods

                # Download audio
                print("  Downloading audio...")
                self.api_client.update_progress(job.id, "downloading")
                audio_path = tmpdir_path / "episode.mp3"
                self._download_audio(job.original_audio_url, audio_path)

                # Get duration
                duration = get_duration(str(audio_path))
                print(f"  Duration: {duration:.0f}s")

                # Initialize detection state
                segments = None
                ad_spans = []
                candidates = []
                transcript_source = self.engine

                # TIER 2a: Try external transcript first (FREE - if source_url available)
                if job.source_url:
                    print("  Checking for external transcript...")
                    external_segments = fetch_external_transcript(job.source_url)
                    segments = _usable_external(external_segments, duration)
                    if segments:
                        # Determine source based on URL
                        if 'lexfridman.com' in job.source_url:
                            transcript_source = "lexfridman"
                        elif 'substack' in job.source_url:
                            transcript_source = "substack"
                        else:
                            transcript_source = "external"
                        detection_source = "external"
                        transcript_detection_pending = True
                        print(f"    Found external transcript ({transcript_source}): {len(segments)} segments")

                # Check if parallel mode enabled
                if self.config.detection.parallel_enabled:
                    transcript_detection_pending = False
                    # PARALLEL DETECTION MODE
                    import concurrent.futures

                    gemini_candidates = []
                    keyword_candidates = []
                    gemini_usage = None
                    gemini_error = None
                    whisper_error = None
                    gemini_attempted = False  # Track if Gemini ran (vs failed to run)

                    def run_gemini():
                        nonlocal gemini_candidates, gemini_usage, gemini_error, gemini_attempted
                        try:
                            gemini_client = self._get_gemini_client(duration=duration)
                            if gemini_client:
                                gemini_attempted = True  # Mark as attempted BEFORE call
                                spans, usage = gemini_client.detect_ads(
                                    audio_path,
                                    podcast_title=job.podcast_title,
                                    duration=duration,
                                    sponsors=sponsor_info,
                                )
                                gemini_candidates = [
                                    {
                                        "start": s.start,
                                        "end": s.end,
                                        "confidence": s.confidence,
                                        "reason": s.reason,
                                        "source": "gemini",
                                        "ad_type": s.ad_type,
                                    }
                                    for s in spans
                                ]
                                gemini_usage = usage
                        except Exception as e:
                            gemini_error = redact_secrets(str(e))

                    def run_transcript_keywords():
                        nonlocal keyword_candidates, segments, whisper_error, transcript_source, candidates
                        try:
                            # Use existing external transcript if available
                            if segments is None:
                                def on_transcribe_progress(percent: int) -> None:
                                    self.api_client.update_progress(job.id, "transcribing", percent)

                                if self.engine == "parakeet":
                                    print("    Transcribing with Parakeet (MLX)...")
                                    segments = transcribe_audio_parakeet(
                                        str(audio_path),
                                        duration=duration,
                                        progress_callback=on_transcribe_progress,
                                    )
                                else:
                                    print("    Transcribing with Whisper...")
                                    segments = transcribe_audio(
                                        str(audio_path),
                                        model_name=self.whisper_model,
                                        device=self.device,
                                        duration=duration,
                                        progress_callback=on_transcribe_progress,
                                    )
                                transcript_source = self.engine

                            self._ensure_required_transcript(segments)
                            # Find keyword candidates
                            cands = find_ad_candidates(
                                segments, duration, sponsors=sponsor_info, podcast_name=job.podcast_title
                            )
                            keyword_candidates = [
                                {
                                    "start": c.start,
                                    "end": c.end,
                                    "confidence": c.heuristic_score,
                                    "reason": f"Keywords: {', '.join(c.trigger_keywords[:3])}",
                                    "matched_keywords": c.trigger_keywords,
                                    "source": "keywords",
                                }
                                for c in cands
                            ]
                            # Store original candidates for artifact
                            candidates = cands
                        except Exception as e:
                            whisper_error = redact_secrets(str(e))

                    print("  Running parallel detection (Gemini + Transcript/Keywords)...")
                    # Start with "transcribing" since that's the slow part - progress updates will follow
                    self.api_client.update_progress(job.id, "transcribing", 0)

                    # Run Gemini in background thread (I/O bound - safe in thread)
                    # Run Whisper in main thread (uses multiprocessing internally - unsafe in thread)
                    # This avoids the leaked semaphore issue from running multiprocessing inside threads
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                        gemini_future = executor.submit(run_gemini)

                        # Run Whisper/keywords in main thread
                        run_transcript_keywords()

                        # Wait for Gemini to complete
                        gemini_future.result()

                    # Update status after parallel work completes
                    self.api_client.update_progress(job.id, "detecting")

                    # Canonical transcript evidence is independent of failed
                    # ad detection. Retain an already completed text lane before
                    # the required-provider gate refuses audio publication.
                    if (gemini_error or whisper_error) and segments and any(segment.text.strip() for segment in segments):
                        self._persist_transcript(job, segments, transcript_source, duration, [], publish=False)
                    self._ensure_parallel_detection_succeeded(
                        gemini_error,
                        whisper_error,
                    )

                    print(f"    Gemini: {len(gemini_candidates)} candidates")
                    print(f"    Keywords: {len(keyword_candidates)} candidates")

                    # Store raw Gemini candidates for debugging (before validation)
                    raw_gemini_candidates = gemini_candidates.copy()

                    # Validate Gemini candidates against transcript
                    # This catches hallucinated timestamps that don't contain ad content
                    # Pre/post-roll dynamic ads are trusted; mid-roll needs keyword validation
                    if gemini_candidates and segments:
                        sponsor_names = [s.name for s in sponsor_info.sponsors] if sponsor_info and sponsor_info.sponsors else []
                        gemini_candidates, rejected = self._validate_gemini_candidates(
                            gemini_candidates, segments, sponsor_names, duration=duration
                        )
                        if rejected:
                            print(f"    Validated: {len(gemini_candidates)} Gemini candidates ({len(rejected)} rejected)")

                    # Track all usages for accurate cost reporting
                    all_usages = []
                    total_cost = 0.0

                    if gemini_usage:
                        gemini_cost = self._calculate_llm_cost(
                            provider=gemini_usage.get("provider", "gemini"),
                            model=gemini_usage.get("model", self.config.gemini.model),
                            input_tokens=gemini_usage.get("input_tokens", 0),
                            output_tokens=gemini_usage.get("output_tokens", 0),
                            audio_duration_seconds=duration,
                        )
                        gemini_usage["cost"] = gemini_cost
                        total_cost += gemini_cost
                        all_usages.append(gemini_usage)
                        print(f"    Gemini cost: ${gemini_cost:.4f}")

                    review_vetoes = []
                    review_confidence = None
                    review_reasons = []
                    held_cuts = []
                    if gemini_candidates or keyword_candidates:
                        if segments:
                            print("  Merging with LLM...")
                            self.api_client.update_progress(job.id, "refining")
                            ad_spans, merge_usage = self._llm_merge_candidates(
                                gemini_candidates,
                                keyword_candidates,
                                segments,
                                sponsor_info,
                                duration,
                            )
                            detection_source = "parallel"

                            if ad_spans:
                                # Refine implausibly long ("mega") merged spans
                                # first, while they still exist as one span.
                                # Verify/cluster below would otherwise fragment
                                # them and obscure that the bulk is real content.
                                ad_spans, mega_usage = self._refine_mega_spans(
                                    ad_spans, segments, sponsor_info, gemini_candidates
                                )
                                if mega_usage:
                                    mega_cost = self._calculate_llm_cost(
                                        provider=mega_usage.get("provider", "openai"),
                                        model=mega_usage.get("model", self.config.llm.model),
                                        input_tokens=mega_usage.get("input_tokens", 0),
                                        output_tokens=mega_usage.get("output_tokens", 0),
                                    )
                                    total_cost += mega_cost
                                    all_usages.append(mega_usage)
                                    print(f"    Mega-span refine cost: ${mega_cost:.4f}")

                                ad_spans = self._verify_long_ad_spans(
                                    ad_spans, segments, sponsor_info,
                                    gemini_candidates=gemini_candidates,
                                )

                                # Trust Gemini's tighter audio-based boundaries
                                # where it agrees with a merged span, then merge
                                # any spans that now touch.
                                ad_spans = self._apply_gemini_boundaries(
                                    ad_spans, gemini_candidates
                                )
                                ad_spans = self._merge_overlapping_spans(ad_spans)

                            explicit_spans = self._find_explicit_transcript_ad_spans(
                                segments, duration
                            )
                            if explicit_spans:
                                ad_spans = self._apply_explicit_transcript_spans(
                                    ad_spans, explicit_spans
                                )
                                print(
                                    f"    Applied {len(explicit_spans)} explicit "
                                    "transcript ad boundaries"
                                )

                            print("  Validating sponsor coverage...")
                            covered, missing, validation_info = self._validate_sponsor_coverage(
                                ad_spans, segments, sponsor_info, duration
                            )
                            hunt_added = False

                            if missing and segments:
                                print(f"  Hunting for {len(missing)} missing sponsors...")
                                hunt_spans, hunt_usage = self._hunt_missing_sponsors(
                                    segments, ad_spans, missing.copy(), sponsor_info, duration
                                )
                                if hunt_spans:
                                    ad_spans.extend(hunt_spans)
                                    ad_spans.sort(key=lambda x: x.start)
                                    hunt_added = True
                                    print(f"    Found {len(hunt_spans)} additional ads")
                                    # Recompute coverage so the review gate and
                                    # the review prompt see sponsors the hunt
                                    # just covered, not the pre-hunt state.
                                    covered, missing, validation_info = self._validate_sponsor_coverage(
                                        ad_spans, segments, sponsor_info, duration
                                    )
                                if hunt_usage:
                                    hunt_cost = self._calculate_llm_cost(
                                        provider=hunt_usage.get("provider", "openai"),
                                        model=hunt_usage.get("model", self.config.llm.model),
                                        input_tokens=hunt_usage.get("input_tokens", 0),
                                        output_tokens=hunt_usage.get("output_tokens", 0),
                                    )
                                    total_cost += hunt_cost
                                    all_usages.append(hunt_usage)

                            # Gate the expensive final LLM review. A clean
                            # result (all sponsors covered, no anomaly, no hunt
                            # additions, no remaining long spans) is already
                            # high-confidence, so paying for a review pass adds
                            # cost without improving accuracy. Only review when
                            # there is a concrete signal worth resolving.
                            review_reasons = self._review_reasons(
                                ad_spans, missing, hunt_added, validation_info
                            )

                            if review_reasons:
                                print("  Running final LLM review...")
                                self.api_client.update_progress(job.id, "reviewing")
                                # Review can append merged spans to the input list.
                                reviewed = list(ad_spans)
                                ad_spans, review_usage = self._final_llm_review(
                                    ad_spans, segments, sponsor_info, duration, validation_info
                                )
                                review_vetoes = [
                                    proposal for proposal in reviewed
                                    if not any(cut.start <= proposal.start and cut.end >= proposal.end
                                               for cut in ad_spans)
                                ]
                                if review_usage:
                                    review_confidence = review_usage.get("overall_confidence")
                                    review_cost = self._calculate_llm_cost(
                                        provider=review_usage.get("provider", "openai"),
                                        model=review_usage.get("model", self.config.llm.model),
                                        input_tokens=review_usage.get("input_tokens", 0),
                                        output_tokens=review_usage.get("output_tokens", 0),
                                    )
                                    total_cost += review_cost
                                    all_usages.append(review_usage)
                                    print(f"    Review cost: ${review_cost:.4f}")
                            else:
                                print("  Skipping final LLM review (clean result, no review signal)")

                            if merge_usage:
                                if "input_tokens" in merge_usage:
                                    merge_cost = self._calculate_llm_cost(
                                        provider=merge_usage.get("provider", "openai"),
                                        model=merge_usage.get("model", self.config.llm.model),
                                        input_tokens=merge_usage.get("input_tokens", 0),
                                        output_tokens=merge_usage.get("output_tokens", 0),
                                    )
                                    merge_usage["cost"] = merge_cost
                                    total_cost += merge_cost
                                    print(f"    LLM merge cost: ${merge_cost:.4f}")
                                all_usages.append(merge_usage)
                        else:
                            # No transcript (Whisper failed) - use Gemini directly
                            print("  No transcript, using Gemini candidates directly")
                            ad_spans = [
                                AdSpan(
                                    start=c["start"],
                                    end=c["end"],
                                    confidence=c["confidence"],
                                    reason=c["reason"],
                                    candidate_indices=[],
                                    sources=["gemini"],
                                    ad_type=c.get("ad_type"),
                                )
                                for c in gemini_candidates
                            ]
                            detection_source = "gemini_only"
                            transcript_source = "none"
                    elif gemini_attempted or segments:
                        # Valid "no ads" outcome: either Gemini ran and found nothing,
                        # or we have transcript but no keyword matches
                        print("  No candidates found from either method (valid no-ads result)")
                        ad_spans = []
                        detection_source = "parallel_empty"
                    else:
                        # Both actually failed to run
                        raise RuntimeError("Both Gemini and Whisper detection failed")

                    if segments and detection_source == "parallel":
                        held_cuts = [[s.start, s.end] for s in ad_spans if weak_keyword_cut(s)]
                        ad_spans = refine_cuts(ad_spans, segments, vetoes=review_vetoes)

                    # Build combined llm_usage for reporting
                    if all_usages:
                        # Use first provider's info but aggregate cost
                        llm_usage = all_usages[0].copy()
                        llm_usage["cost"] = total_cost
                        if len(all_usages) > 1:
                            llm_usage["providers"] = [u.get("provider") for u in all_usages]

                    print(f"    Total cost: ${total_cost:.4f}")

                # TIER 2b: Try Gemini audio detection (if no external transcript) - TIERED MODE
                elif segments is None:
                    gemini_client = self._get_gemini_client(duration=duration)
                    if gemini_client:
                        print("  Using Gemini audio detection...")
                        self.api_client.update_progress(job.id, "detecting")
                        try:
                            ad_spans, llm_usage = gemini_client.detect_ads(
                                audio_path,
                                podcast_title=job.podcast_title,
                                duration=duration,
                                sponsors=sponsor_info,
                            )
                            detection_source = "gemini"
                            transcript_source = "gemini_audio"
                            segments = []  # No transcription segments from Gemini
                            print(f"    Gemini detected {len(ad_spans)} ads")

                            # Calculate cost
                            if llm_usage:
                                llm_usage["cost"] = self._calculate_llm_cost(
                                    provider=llm_usage.get("provider", "gemini"),
                                    model=llm_usage.get("model", self.config.gemini.model),
                                    input_tokens=llm_usage.get("input_tokens", 0),
                                    output_tokens=llm_usage.get("output_tokens", 0),
                                    audio_duration_seconds=llm_usage.get("audio_duration_seconds", duration),
                                )
                                print(f"    Gemini cost: ${llm_usage['cost']:.4f}")

                        except Exception as e:
                            raise DetectionSafetyError(
                                f"Required Gemini detection failed; refusing to splice episode: {redact_secrets(str(e))}"
                            ) from None
                    elif self.config.gemini.enabled:
                        raise DetectionSafetyError(
                            "Required Gemini detection is unavailable; refusing to splice episode"
                        )

                # TIER 3: Fall back to Whisper if no external transcript and Gemini failed/disabled
                if segments is None and not ad_spans:
                    detection_source = "whisper"

                    # Required worker decisions cannot use optional CLI fallback.
                    llm_client = create_llm_client(self.config, require_success=True)

                    # Use two-pass mode if LLM is OpenAI (fast segment-level + targeted word-level)
                    if isinstance(llm_client, OpenAIClient):
                        print("  Transcribing with two-pass mode...")
                        self.api_client.update_progress(job.id, "transcribing", 0)

                        def on_transcribe_progress(percent: int) -> None:
                            # Map progress to steps: 0-99 = Pass 1, 100 = detecting, 101-199 = Pass 2, 200 = complete
                            if percent <= 99:
                                self.api_client.update_progress(job.id, "transcribing", percent)
                            elif percent == 100:
                                self.api_client.update_progress(job.id, "detecting", 0)
                            elif percent <= 199:
                                # Pass 2: map 100-199 to 0-100%
                                self.api_client.update_progress(job.id, "pass2", percent - 100)
                            else:
                                self.api_client.update_progress(job.id, "refining", 100)

                        segments, ad_spans = two_pass_detect(
                            str(audio_path),
                            llm_client,
                            self.config,
                            duration,
                            model_name=self.whisper_model,
                            device=self.device,
                            progress_callback=on_transcribe_progress,
                            sponsors=sponsor_info,
                            podcast_name=job.podcast_title,
                            engine=self.engine,
                        )
                        self._ensure_required_transcript(segments)
                        print(f"    Two-pass complete: {len(segments)} segments, {len(ad_spans)} ads detected")
                    else:
                        transcript_detection_pending = True
                        self.api_client.update_progress(job.id, "transcribing", 0)

                        def on_transcribe_progress(percent: int) -> None:
                            self.api_client.update_progress(job.id, "transcribing", percent)

                        if self.engine == "parakeet":
                            print("  Transcribing with Parakeet (MLX)...")
                            segments = transcribe_audio_parakeet(
                                str(audio_path),
                                duration=duration,
                                progress_callback=on_transcribe_progress,
                            )
                        else:
                            print("  Transcribing with Whisper...")
                            segments = transcribe_audio(
                                str(audio_path),
                                model_name=self.whisper_model,
                                device=self.device,
                                duration=duration,
                                progress_callback=on_transcribe_progress,
                            )

                # Preserve transcript immediately, even if subsequent detection fails.
                self._persist_transcript(job, segments, transcript_source, duration, [], publish=False)
                if segments and self.artifacts_dir:
                    try:
                        artifact_dir = self.artifacts_dir / job.podcast_id
                        artifact_dir.mkdir(parents=True, exist_ok=True)
                        transcript_path = artifact_dir / f"{job.id}_transcript.txt"
                        transcript_path.write_text("".join(f"[{seg.start:.1f}s - {seg.end:.1f}s] {seg.text}\n" for seg in segments))
                    except OSError:
                        print("  Legacy transcript artifact could not be saved; audio processing continues")

                # A source label records provenance, not whether detection ran.
                # External and single-pass transcripts still require this stage.
                if transcript_detection_pending:
                    self._ensure_required_transcript(segments)
                    # Detect ads
                    print("  Detecting ads...")
                    self.api_client.update_progress(job.id, "detecting")
                    candidates = find_ad_candidates(
                        segments, duration, sponsors=sponsor_info, podcast_name=job.podcast_title
                    )

                    # Refine with LLM
                    print("  Refining with LLM...")
                    self.api_client.update_progress(job.id, "refining")
                    llm_client = create_llm_client(self.config, require_success=True)
                    ad_spans = llm_client.refine_candidates(
                        segments, candidates, self.config,
                        sponsors=sponsor_info, podcast_title=job.podcast_title
                    )

            # Final safety net for every detection path: keep spans in range so
            # the splicer never tries to cut audio outside [0, duration].
            before_total = sum(s.end - s.start for s in ad_spans)
            before_count = len(ad_spans)
            ad_spans = self._clamp_spans_to_duration(ad_spans, duration)
            after_total = sum(s.end - s.start for s in ad_spans)
            if len(ad_spans) != before_count or abs(after_total - before_total) > 0.01:
                print(
                    f"  Clamped spans to [0, {duration:.0f}s]: "
                    f"{before_count}->{len(ad_spans)} spans, "
                    f"{before_total:.0f}s->{after_total:.0f}s"
                )

            review_info = None
            if (
                os.getenv("ADNIHILATOR_PRODUCTION_REVIEW") == "sonnet"
                and transcript_source in {"parakeet", "whisper"}
                and segments
                and detection_source != "timestamps"
            ):
                from .production_review import select_cuts

                ad_spans, review_info = select_cuts(
                    segments, duration, ad_spans,
                    review_vetoes if detection_source == "parallel" else [],
                )

            # Transcript upload/index failures cannot invalidate successful ad-free audio.
            self._persist_transcript(job, segments, transcript_source, duration, ad_spans)

            # Save detection result artifact if artifacts_dir is set
            detection_result_path = None
            if self.artifacts_dir:
                print("  Saving detection result...")
                model_info = {
                    "engine": self.engine,
                    "transcript_source": transcript_source,
                    "llm_provider": self.config.llm.provider,
                    "detection_source": detection_source,
                }
                if self.engine == "parakeet":
                    model_info["parakeet_model"] = "mlx-community/parakeet-tdt-0.6b-v3"
                elif transcript_source == "whisper":
                    model_info["whisper_model"] = self.whisper_model
                    model_info["device"] = self.device
                if detection_source == "parallel":
                    model_info["cut_refinement"] = 2
                    model_info["review_reasons"] = review_reasons
                    model_info["review_confidence"] = review_confidence
                    model_info["held_keyword_cuts"] = held_cuts
                    model_info["review_vetoes"] = [[s.start, s.end] for s in review_vetoes]
                if review_info is not None:
                    model_info["production_review"] = review_info
                # Store raw Gemini candidates for debugging (before validation)
                if raw_gemini_candidates:
                    model_info["gemini_candidates_raw"] = raw_gemini_candidates

                detection_result = DetectionResult(
                    audio_path=job.original_audio_url,
                    duration=duration,
                    segments=segments,
                    candidates=candidates,
                    ad_spans=ad_spans,
                    model_info=model_info,
                )
                artifact_dir = self.artifacts_dir / job.podcast_id
                artifact_dir.mkdir(parents=True, exist_ok=True)
                artifact_path = artifact_dir / f"{job.id}.json"
                artifact_path.write_text(detection_result.model_dump_json(indent=2))
                detection_result_path = str(artifact_path)

            # Save sponsor artifact
            if self.artifacts_dir and sponsor_info.sponsors:
                artifact_dir = self.artifacts_dir / job.podcast_id
                artifact_dir.mkdir(parents=True, exist_ok=True)
                sponsor_path = artifact_dir / f"{job.id}_sponsors.json"
                sponsor_path.write_text(sponsor_info.model_dump_json(indent=2))
                print(f"    Saved sponsors to {sponsor_path}")

            # Splice
            print("  Splicing audio...")
            self.api_client.update_progress(job.id, "splicing")
            output_path = tmpdir_path / "processed.mp3"
            stats = splice_audio(
                str(audio_path),
                str(output_path),
                ad_spans,
                duration,
                segments=segments,
            )

            # Upload to R2
            print("  Uploading to R2...")
            self.api_client.update_progress(job.id, "uploading")
            audio_key = f"{job.podcast_id}/{job.id}.mp3"
            self.r2_client.upload_file(str(output_path), audio_key)

            # Verify upload
            uploaded_size = self.r2_client.get_file_size(audio_key)
            local_size = output_path.stat().st_size
            if uploaded_size != local_size:
                raise RuntimeError(
                    f"Upload verification failed: expected {local_size}, got {uploaded_size}"
                )

            # Report completion with LLM tracking data
            completion_kwargs = {
                "episode_id": job.id,
                "audio_key": audio_key,
                "duration": stats["new_duration"],
                "ads_removed": stats["time_removed"],
                "detection_result_path": detection_result_path,
                "detection_source": (
                    "sonnet" if review_info and review_info["status"] == "applied"
                    else detection_source
                ),
                "processed_audio_size": local_size,
            }
            if stats.get("keep_segments") is not None:
                completion_kwargs["keep_segments"] = stats["keep_segments"]

            # Shift the description's chapter outline to match the cut audio.
            # Only when cuts came from that same outline: that proves its times
            # match this audio. Feeds with dynamically inserted ads often write
            # show-note times against the ad-free edit, which are already right.
            keep_segments = stats.get("keep_segments")
            if detection_source == "timestamps" and keep_segments and job.description:
                remapped = remap_description_timestamps(job.description, keep_segments)
                if remapped != job.description:
                    completion_kwargs["processed_description"] = remapped

            # Add LLM usage data if available
            if llm_usage:
                completion_kwargs.update({
                    "llm_provider": llm_usage.get("provider"),
                    "llm_model": llm_usage.get("model"),
                    "llm_input_tokens": llm_usage.get("input_tokens"),
                    "llm_output_tokens": llm_usage.get("output_tokens"),
                    "llm_total_tokens": llm_usage.get("total_tokens"),
                    "llm_cost_usd": llm_usage.get("cost"),
                })

            self.api_client.complete(**completion_kwargs)

            # The shadow reviewer only gets a path to an already published result.
            if (
                review_info is None and detection_result_path and segments
                and os.getenv("ADNIHILATOR_SHADOW_MODE")
            ):
                try:
                    from .shadow import schedule, selected

                    if selected(model_info, job.podcast_id):
                        schedule(Path(detection_result_path), completion_kwargs.get("llm_cost_usd"))
                except Exception:
                    print("Shadow review unavailable")

            print(f"  Done! Removed {stats['time_removed']:.0f}s of ads")

    def _resolve_with_google_dns(self, hostname: str) -> str | None:
        """Resolve hostname using Google DNS (8.8.8.8) as fallback.

        Returns IP address or None if resolution fails.
        """
        try:
            result = subprocess.run(
                ["dig", "+short", hostname, "@8.8.8.8"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                # Get the first IP (dig may return multiple)
                for line in result.stdout.strip().split("\n"):
                    # Skip CNAME records, only return A records (IPs)
                    if line and not line.endswith("."):
                        return line
        except Exception:
            pass
        return None

    def _download_audio(self, url: str, dest: Path) -> None:
        """Download audio file from URL.

        Uses curl subprocess with fallback DNS resolution via Google DNS
        for domains that may fail with local DNS resolvers.
        """
        # Build curl command with User-Agent (required by some podcast CDNs for proper SSL SNI)
        curl_cmd = [
            "curl", "-L", "-o", str(dest), "-f", "--silent", "--show-error",
            "-A", "AdNihilator/1.0 (Podcast Downloader)"
        ]

        # Try download, retry with resolved IPs if DNS fails
        result = subprocess.run(
            curl_cmd + [url],
            capture_output=True,
            text=True,
        )

        if result.returncode == 0:
            return

        # Check if it's a DNS error
        if "Could not resolve host" in result.stderr:
            # Extract the hostname that failed from the error
            match = re.search(r"Could not resolve host: (\S+)", result.stderr)
            if match:
                failed_host = match.group(1)
                ip = self._resolve_with_google_dns(failed_host)
                if ip:
                    # Retry with --resolve to bypass local DNS
                    curl_cmd_with_resolve = curl_cmd + [
                        "--resolve", f"{failed_host}:443:{ip}",
                        "--resolve", f"{failed_host}:80:{ip}",
                        url,
                    ]
                    result = subprocess.run(
                        curl_cmd_with_resolve,
                        capture_output=True,
                        text=True,
                    )
                    if result.returncode == 0:
                        return

        raise RuntimeError(f"curl download failed: {result.stderr}")

    def _persist_transcript(self, job: EpisodeJob, segments: list | None, source: str | None,
                            duration: float, ad_spans: list, publish: bool = True) -> None:
        """Durable outbox independent of optional legacy detection artifacts."""
        if not segments:
            return  # Timestamp/Gemini fast paths must not manufacture availability.
        try:
            document = TranscriptDocument(
                episode_id=job.id, podcast_id=job.podcast_id, guid=job.guid,
                original_audio_url=job.original_audio_url, source=source or self.engine,
                model=(self.whisper_model if self.engine != "parakeet" else "parakeet-tdt-0.6b-v3") if source in ("whisper", "parakeet") else None,
                duration=duration, timestamp_basis="external_source" if source in ("external", "substack", "lexfridman") else "original_audio",
                segments=[seg.model_dump() for seg in segments],
                ad_spans=[span.model_dump() for span in ad_spans])
            stage(self.transcripts_dir, document, downloaded_at=datetime.utcnow().isoformat())
            if publish:
                flush(self.transcripts_dir, self.api_client)
        except Exception:
            print("  Transcript persistence pending/failed; audio processing continues")

    def process_transcript_job(self, data: dict) -> None:
        """Explicit local transcription only: no ad detector, paid LLM, or audio upload."""
        last_heartbeat = 0.0
        def progress(percent: float) -> None:
            nonlocal last_heartbeat
            if time.monotonic() - last_heartbeat >= 30:
                last_heartbeat = time.monotonic()
                try:
                    self.api_client.heartbeat_transcript(data["id"], data["claim_id"])
                except Exception:
                    pass  # Processing/outbox survives a temporary network failure.
        progress(0)
        heartbeat = lambda: self.api_client.heartbeat_transcript(data["id"], data["claim_id"])
        with renew_lease(heartbeat), tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.mp3"
            download_recovery_audio(data["original_audio_url"], path, lambda: progress(0))
            duration = get_duration(str(path))
            segments = fetch_recovery_external(data["source_url"], lambda: progress(0)) if data.get("source_url") else None
            segments = _usable_external(segments, duration)
            source = "external" if segments else self.engine
            if not segments:
                segments = (transcribe_audio_parakeet(str(path), duration=duration, progress_callback=progress) if self.engine == "parakeet"
                            else transcribe_audio(str(path), model_name=self.whisper_model, device=self.device, duration=duration, progress_callback=progress))
            document = TranscriptDocument(episode_id=data["id"], podcast_id=data["podcast_id"], guid=data["guid"],
                                          original_audio_url=data["original_audio_url"], source=source,
                                          model=("parakeet-tdt-0.6b-v3" if self.engine == "parakeet" else self.whisper_model) if source != "external" else None,
                                          duration=duration, timestamp_basis="external_source" if source == "external" else "original_audio",
                                          segments=[segment.model_dump() for segment in segments])
            stage(self.transcripts_dir, document, data["claim_id"], datetime.utcnow().isoformat())
            flush(self.transcripts_dir, self.api_client)

    def run_once(self) -> bool:
        """Process one job from the queue.

        Returns:
            True if a job was processed, False if queue was empty.
        """
        try:
            flush(self.transcripts_dir, self.api_client)
        except Exception:
            print("  Transcript outbox retry pending")
        # At most three audio jobs between recovery opportunities; never preclaim audio.
        data = self.api_client.claim_transcript() if getattr(self, "_audio_since_recovery", 0) >= 3 else None
        job = None if data is not None else self.api_client.claim()
        if job is None:
            data = data if data is not None else self.api_client.claim_transcript()
            if data is None:
                return False
            self._audio_since_recovery = 0
            try:
                with job_memory("transcript", data["id"]):
                    self.process_transcript_job(data)
            except Exception:
                try:
                    self.api_client.fail_transcript(data["id"], data["claim_id"])
                except Exception:
                    print("  Transcript failure report pending")
            return True

        self._audio_since_recovery = getattr(self, "_audio_since_recovery", 0) + 1
        try:
            with job_memory("audio", job.id):
                self.process_job(job)
            return True
        except Exception as e:
            config = getattr(self, "config", None)
            error = redact_secrets(
                str(e),
                (
                    getattr(getattr(config, "llm", None), "api_key", None),
                    getattr(getattr(config, "gemini", None), "api_key", None),
                    getattr(self.api_client, "api_key", None),
                ),
            )
            print(f"  Error: {error}")
            self.api_client.fail(job.id, error[:500])
            return True

    def run_daemon(self, interval: int = 300, watchdog_hours: int = 12) -> None:
        """Run the daemon loop with health monitoring.

        Args:
            interval: Seconds to wait between queue checks
            watchdog_hours: Exit if no job processed in this many hours (0 to disable)
        """
        print(f"Starting worker daemon (interval: {interval}s, watchdog: {watchdog_hours}h)")

        last_job_time = time.time()
        empty_queue_count = 0

        while True:
            try:
                job_processed = self.run_once()
                if job_processed:
                    last_job_time = time.time()
                    empty_queue_count = 0
                else:
                    empty_queue_count += 1
                    # Log health check every 10 empty checks (10 * interval seconds)
                    if empty_queue_count % 10 == 0:
                        hours_idle = (time.time() - last_job_time) / 3600
                        print(f"Health check: {hours_idle:.1f}h since last job, {empty_queue_count} empty checks")

                    print(f"Queue empty, sleeping for {interval}s...")
                    time.sleep(interval)

                    # Watchdog: exit if stuck too long without processing
                    if watchdog_hours > 0:
                        hours_since_job = (time.time() - last_job_time) / 3600
                        if hours_since_job > watchdog_hours:
                            print(f"WATCHDOG: No job processed in {hours_since_job:.1f}h, exiting for restart...")
                            self.api_client.close()
                            break

            except KeyboardInterrupt:
                print("\nShutting down...")
                self.api_client.close()
                break
            except Exception as e:
                print(f"Unexpected error: {redact_secrets(str(e))}")
                time.sleep(60)  # Back off on errors
