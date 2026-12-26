"""Audio splicing module using ffmpeg."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from .chapters import remap_chapters
from .models import AdSpan, TranscriptSegment
from .redaction import redact_secrets


DEFAULT_MIN_CONFIDENCE = 0.35
FINAL_REVIEW_SOURCE = "sonnet_conservative_final"


class SpliceError(Exception):
    """Error during audio splicing."""

    pass


def plan_cuts(
    ad_spans: list[AdSpan],
    duration: float,
    segments: list[TranscriptSegment] | None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> list[AdSpan]:
    """Return the actual splice boundaries for rendering or offline evaluation."""
    # Filter ad spans by confidence and snap boundaries when transcript timing
    # is available. Snapping only changes cut points; it does not add/remove
    # detected ad regions.
    spans_to_remove = [s for s in ad_spans if s.confidence >= min_confidence]
    if segments:
        spans_to_remove = [
            # Final review intervals already include snapping followed by
            # protective trims. Re-padding would cut into preserved speech.
            s if s.sources == [FINAL_REVIEW_SOURCE] else _snap_span_to_transcript(s, segments, duration)
            for s in spans_to_remove
        ]
    return spans_to_remove


def splice_audio(
    input_path: str,
    output_path: str,
    ad_spans: list[AdSpan],
    duration: float,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    segments: list[TranscriptSegment] | None = None,
) -> dict:
    """Remove ad segments from an audio file.

    Args:
        input_path: Path to the input audio file.
        output_path: Path for the output audio file.
        ad_spans: List of ad spans to remove.
        duration: Total duration of the audio in seconds.
        min_confidence: Minimum confidence threshold for ad removal.
        segments: Optional transcript segments with word timestamps. When
            provided, cut boundaries are snapped to nearby word/segment edges
            to avoid audible mid-word clipping.

    Returns:
        Dictionary with splice statistics.

    Raises:
        SpliceError: If splicing fails.
    """
    spans_to_remove = plan_cuts(ad_spans, duration, segments, min_confidence)

    if not spans_to_remove:
        # No ads to remove, just copy the file
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", input_path, "-c", "copy", output_path],
                capture_output=True,
                check=True,
            )
        except subprocess.CalledProcessError as e:
            raise SpliceError(f"Failed to copy audio: {redact_secrets(e.stderr.decode(errors='replace'))}") from None

        return {
            "ads_removed": 0,
            "time_removed": 0.0,
            "original_duration": duration,
            "new_duration": duration,
        }

    # Sort ad spans by start time
    sorted_spans = sorted(spans_to_remove, key=lambda s: s.start)

    # Calculate segments to KEEP (inverse of ad spans)
    keep_segments: list[tuple[float, float]] = []
    current_pos = 0.0

    for span in sorted_spans:
        if span.start > current_pos:
            keep_segments.append((current_pos, span.start))
        current_pos = max(current_pos, span.end)

    # Add final segment if there's content after last ad
    if current_pos < duration:
        keep_segments.append((current_pos, duration))

    if not keep_segments:
        raise SpliceError("No content would remain after removing ads")

    # Use ffmpeg filter_complex to concatenate segments
    time_removed = sum(s.end - s.start for s in sorted_spans)

    try:
        _splice_with_filter_complex(input_path, output_path, keep_segments)
    except SpliceError:
        # Fallback to segment-by-segment approach
        _splice_with_concat(input_path, output_path, keep_segments)

    _rewrite_chapters(input_path, output_path, keep_segments)

    return {
        "ads_removed": len(sorted_spans),
        "time_removed": time_removed,
        "original_duration": duration,
        "new_duration": duration - time_removed,
        "segments_kept": len(keep_segments),
        "keep_segments": keep_segments,
    }


def _read_chapters(path: str) -> list[tuple[float, float, str]]:
    """Read embedded chapters as (start, end, title); empty if unavailable."""
    if not shutil.which("ffprobe"):
        return []
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_chapters", "-of", "json", path],
            capture_output=True, check=True, text=True, timeout=60,
        )
        chapters = json.loads(result.stdout).get("chapters", [])
        return [
            (float(c["start_time"]), float(c["end_time"]), (c.get("tags") or {}).get("title", ""))
            for c in chapters
        ]
    except (subprocess.SubprocessError, ValueError, KeyError, OSError):
        return []


def _escape_ffmetadata(value: str) -> str:
    """Escape a value for ffmpeg's FFMETADATA format."""
    for char in ("\\", "=", ";", "#", "\n"):
        value = value.replace(char, "\\" + char)
    return value


def _rewrite_chapters(input_path: str, output_path: str, keep_segments: list[tuple[float, float]]) -> None:
    """Copy remapped chapters (and source tags) into the spliced output.

    Best effort: a chapter rewrite failure must never fail an otherwise
    successful splice, so on any error the plain spliced audio is kept.
    """
    try:
        chapters = _read_chapters(input_path)
        if not chapters:
            return
        remapped = remap_chapters(chapters, keep_segments)

        lines = [";FFMETADATA1"]
        for start, end, title in remapped:
            lines += [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={int(round(start * 1000))}",
                f"END={int(round(end * 1000))}",
                f"title={_escape_ffmetadata(title)}",
            ]

        out = Path(output_path)
        with tempfile.TemporaryDirectory() as tmpdir:
            meta = Path(tmpdir) / "chapters.ffmeta"
            meta.write_text("\n".join(lines) + "\n", encoding="utf-8")
            staged = Path(tmpdir) / f"chaptered{out.suffix}"
            cmd = [
                "ffmpeg", "-y",
                "-i", str(out),
                "-i", input_path,
                "-i", str(meta),
                "-map", "0:a",
                "-map_metadata", "1",  # original title/artist/album tags
                "-map_chapters", "2",  # remapped chapters
                "-c", "copy",
                "-id3v2_version", "3",
                str(staged),
            ]
            subprocess.run(cmd, capture_output=True, check=True, timeout=600)
            shutil.move(str(staged), str(out))
    except Exception as error:  # noqa: BLE001 - chapters are optional metadata
        print(f"  Warning: chapter rewrite skipped ({type(error).__name__})")


def _snap_span_to_transcript(
    span: AdSpan,
    segments: list[TranscriptSegment],
    duration: float,
    max_snap_seconds: float = 1.5,
    padding_seconds: float = 0.15,
) -> AdSpan:
    """Snap an ad span to nearby transcript word/segment boundaries.

    Raw detector timestamps often land inside words. When removing an ad, move
    the start slightly earlier to the beginning of the containing/nearest word
    and the end slightly later to the end of the containing/nearest word. The
    movement is capped so suspiciously far transcript boundaries do not create
    new large cuts.
    """
    start = _snap_boundary(
        span.start,
        segments,
        direction="start",
        max_snap_seconds=max_snap_seconds,
        padding_seconds=padding_seconds,
    )
    end = _snap_boundary(
        span.end,
        segments,
        direction="end",
        max_snap_seconds=max_snap_seconds,
        padding_seconds=padding_seconds,
    )

    # A protected return or a matched copy has a hard transcript edge.
    if "editorial_return" in span.sources:
        end = min(end, span.end)
    if "anchored_intro" in span.sources or "sponsor_return" in span.sources:
        start = span.start
    if "repeated_copy" in span.sources:
        start, end = span.start, span.end

    start = max(0.0, min(start, duration))
    end = max(0.0, min(end, duration))
    if end <= start:
        return span

    return AdSpan(
        start=start,
        end=end,
        confidence=span.confidence,
        reason=span.reason,
        candidate_indices=span.candidate_indices,
        sources=span.sources,
        ad_type=span.ad_type,
    )


def _snap_boundary(
    time_seconds: float,
    segments: list[TranscriptSegment],
    direction: str,
    max_snap_seconds: float,
    padding_seconds: float,
) -> float:
    """Snap a boundary to the nearest safe transcript edge."""
    best_edge = None
    best_distance = None

    for segment in segments:
        # Prefer word-level edges when available.
        for word in segment.words or []:
            if word.start <= time_seconds <= word.end:
                edge = word.start if direction == "start" else word.end
                return _avoid_midword(
                    edge + (-padding_seconds if direction == "start" else padding_seconds),
                    segments,
                    direction,
                )

            for edge in (word.start, word.end):
                distance = abs(edge - time_seconds)
                if distance <= max_snap_seconds and (best_distance is None or distance < best_distance):
                    best_edge = edge
                    best_distance = distance

        # Segment edges are a fallback for transcripts without word timestamps.
        for edge in (segment.start, segment.end):
            distance = abs(edge - time_seconds)
            if distance <= max_snap_seconds and (best_distance is None or distance < best_distance):
                best_edge = edge
                best_distance = distance

    if best_edge is None:
        return time_seconds

    return _avoid_midword(
        best_edge + (-padding_seconds if direction == "start" else padding_seconds),
        segments,
        direction,
    )


def _avoid_midword(
    time_seconds: float,
    segments: list[TranscriptSegment],
    direction: str,
) -> float:
    """Move a padded boundary outward if it lands inside a word."""
    adjusted = time_seconds
    changed = True
    while changed:
        changed = False
        for segment in segments:
            for word in segment.words or []:
                if word.start < adjusted < word.end:
                    adjusted = word.start if direction == "start" else word.end
                    changed = True
                    break
            if changed:
                break
    return adjusted


def _splice_with_filter_complex(
    input_path: str,
    output_path: str,
    keep_segments: list[tuple[float, float]],
) -> None:
    """Splice audio using ffmpeg filter_complex.

    This approach is faster and more accurate for multiple segments.
    """
    # Build filter_complex string
    # Format: [0:a]atrim=start:end,asetpts=PTS-STARTPTS[a0];...;[a0][a1]..concat=n=N:v=0:a=1[out]
    filter_parts = []
    concat_inputs = []

    for i, (start, end) in enumerate(keep_segments):
        label = f"a{i}"
        filter_parts.append(f"[0:a]atrim={start}:{end},asetpts=PTS-STARTPTS[{label}]")
        concat_inputs.append(f"[{label}]")

    # Build concat filter
    concat_filter = f"{''.join(concat_inputs)}concat=n={len(keep_segments)}:v=0:a=1[out]"
    filter_complex = ";".join(filter_parts) + ";" + concat_filter

    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-filter_complex", filter_complex,
        "-map", "[out]",
        # Source chapters would be at original-audio times; never copy them.
        # _rewrite_chapters adds correctly remapped chapters afterwards.
        "-map_chapters", "-1",
        output_path,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError as e:
        raise SpliceError(f"ffmpeg filter_complex failed: {redact_secrets(e.stderr.decode(errors='replace'))}") from None


def _splice_with_concat(
    input_path: str,
    output_path: str,
    keep_segments: list[tuple[float, float]],
) -> None:
    """Splice audio using segment extraction and concat demuxer.

    Fallback approach if filter_complex fails.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        segment_files: list[Path] = []

        # Extract each segment
        for i, (start, end) in enumerate(keep_segments):
            segment_path = tmpdir_path / f"segment_{i:04d}.mp3"
            segment_files.append(segment_path)

            cmd = [
                "ffmpeg",
                "-y",
                "-i", input_path,
                "-ss", str(start),
                "-to", str(end),
                "-c", "copy",
                str(segment_path),
            ]

            try:
                subprocess.run(cmd, capture_output=True, check=True)
            except subprocess.CalledProcessError as e:
                raise SpliceError(f"Failed to extract segment {i}: {redact_secrets(e.stderr.decode(errors='replace'))}") from None

        # Create concat list file
        concat_list = tmpdir_path / "concat_list.txt"
        with open(concat_list, "w") as f:
            for seg_path in segment_files:
                f.write(f"file '{seg_path}'\n")

        # Concatenate segments
        cmd = [
            "ffmpeg",
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",
            "-map_chapters", "-1",
            output_path,
        ]

        try:
            subprocess.run(cmd, capture_output=True, check=True)
        except subprocess.CalledProcessError as e:
            raise SpliceError(f"Failed to concatenate segments: {redact_secrets(e.stderr.decode(errors='replace'))}") from None
