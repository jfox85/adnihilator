"""Verify cleanup order after an exception inside the backend."""

import sys
from pathlib import Path
from types import ModuleType
from weakref import ref

import pytest

from adnihilator.transcribe import TranscriptionError, transcribe_audio_parakeet


class TestParakeetException:
    """Check the actual lifetime of the model relative to cache cleanup."""

    @pytest.mark.parametrize("error", [RuntimeError, TranscriptionError])
    def test_backend_released_before_cache_clear(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        error: type[Exception],
    ) -> None:
        """A traceback must not retain model buffers past the final clear."""
        released = []
        models = []

        class Model:
            def transcribe(self, path: str, **options: float) -> None:
                raise error("test failure")

        def load(name: str) -> Model:
            model = Model()
            models.append(ref(model))
            return model

        def clear_cache() -> None:
            released.append(models[-1]() is None)

        mlx = ModuleType("mlx")
        mlx.core = ModuleType("mlx.core")
        mlx.core.clear_cache = clear_cache
        parakeet = ModuleType("parakeet_mlx")
        parakeet.from_pretrained = load
        monkeypatch.setitem(sys.modules, "mlx", mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", mlx.core)
        monkeypatch.setitem(sys.modules, "parakeet_mlx", parakeet)
        audio = tmp_path / "a.mp3"
        audio.write_bytes(b"x")
        with pytest.raises(TranscriptionError, match="test failure"):
            transcribe_audio_parakeet(str(audio))
        assert released == [True]
