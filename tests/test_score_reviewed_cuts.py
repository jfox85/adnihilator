"""Tests for partial transcript annotations."""

from pathlib import Path

import pytest

from scripts.score_reviewed_cuts import covered_seconds, score


class TestReviewedCuts:
    """Keep scoring independent of cut order and transcript version changes."""

    def test_counts_overlapping_cuts_once(self) -> None:
        """Clip to the label and exclude uncovered gaps."""
        cuts = [(18, 25), (9, 13), (11, 14), (15, 16), (0, 2)]
        assert covered_seconds((10, 20), cuts) == 7
        assert covered_seconds((10, 20), []) == 0

    def test_rejects_changed_transcript(self, tmp_path: Path) -> None:
        """Dynamic insertions can move every subsequent label."""
        path = tmp_path / "episode.json"
        path.write_text('{"segments": []}')
        with pytest.raises(ValueError, match="Transcript changed"):
            score(path, {"segments_sha256": "different"})
