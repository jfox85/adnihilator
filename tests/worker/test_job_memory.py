"""Per-job telemetry must never depend on audio contents or credentials."""

import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from worker import memory
from worker.daemon import WorkerDaemon


class TestJobMemory:
    """Use the queue path with local counters and no implicit GPU import."""

    @pytest.mark.parametrize("kind", ["audio", "transcript"])
    @pytest.mark.parametrize("success", [True, False])
    def test_claimed_job(
        self,
        kind: str,
        success: bool,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Log one result on either path, even if the job raises."""
        worker = WorkerDaemon.__new__(WorkerDaemon)
        worker.api_client = Mock()
        worker.api_client.claim.return_value = (
            SimpleNamespace(id="episode") if kind == "audio" else None
        )
        worker.api_client.claim_transcript.return_value = {
            "id": "episode",
            "claim_id": "private-claim",
        }
        task = Mock(side_effect=None if success else RuntimeError("failure"))
        worker.process_job = worker.process_transcript_job = task
        mlx = Mock()
        mlx.get_peak_memory.side_effect = [0, 3 * 2**20]
        mlx.get_active_memory.return_value = 0
        mlx.get_cache_memory.return_value = 2**19
        monkeypatch.setitem(sys.modules, "mlx.core", mlx)
        with patch.object(memory, "_process_memory", return_value={"footprint": 2**20}):
            assert worker.run_once()
        task.assert_called_once()
        mlx.reset_peak_memory.assert_called_once()
        output = capsys.readouterr().out
        assert "private-claim" not in output
        (line,) = [s for s in output.splitlines() if s.startswith("Job memory: ")]
        record = json.loads(line.removeprefix("Job memory: "))
        assert (record["kind"], record["success"]) == (kind, success)
        assert record["pid"] == os.getpid() and record["episode_id"] == "episode"
        assert record["job"] > 0 and record["elapsed_s"] >= 0
        assert record["before_mib"]["mlx_peak"] == 0
        assert record["after_mib"] == {
            "footprint": 1,
            "mlx_cache": 0.5,
            "mlx_peak": 3,
            "mlx_active": 0,
        }

    def test_missing_metrics(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Unavailable counters must not fail the job or mask its error."""
        monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
        with patch.object(memory, "_process_memory", side_effect=OSError()):
            with memory.job_memory("audio", "test"):
                assert memory._snapshot() == {}
            with pytest.raises(ValueError, match="original"):
                with memory.job_memory("audio", "test"):
                    raise ValueError("original")
        assert "mlx.core" not in sys.modules
