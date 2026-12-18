"""Parakeet transcription must hand MLX's cached GPU memory back after each job.

The worker daemon runs for hours. Without clearing the MLX buffer cache, each
long episode left about 3 GB of Metal memory behind (12 GB after four jobs).
"""

import sys
import types
from types import SimpleNamespace

import pytest

from adnihilator.transcribe import TranscriptionError, transcribe_audio_parakeet


@pytest.fixture
def fake_mlx(monkeypatch):
    calls = []
    mlx_pkg = types.ModuleType("mlx")
    mlx_core = types.ModuleType("mlx.core")
    mlx_core.clear_cache = lambda: calls.append("clear_cache")
    mlx_pkg.core = mlx_core
    monkeypatch.setitem(sys.modules, "mlx", mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", mlx_core)
    return calls


def _install_parakeet(monkeypatch, transcribe):
    module = types.ModuleType("parakeet_mlx")
    module.from_pretrained = lambda name: SimpleNamespace(transcribe=transcribe)
    monkeypatch.setitem(sys.modules, "parakeet_mlx", module)


def test_clears_mlx_cache_after_successful_transcription(tmp_path, monkeypatch, fake_mlx):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"x")
    sentence = SimpleNamespace(start=0.0, end=1.0, text=" hi ", tokens=[])
    _install_parakeet(monkeypatch, lambda *a, **k: SimpleNamespace(sentences=[sentence]))

    segments = transcribe_audio_parakeet(str(audio))

    assert [s.text for s in segments] == ["hi"]
    assert fake_mlx == ["clear_cache"]


def test_clears_mlx_cache_when_transcription_fails(tmp_path, monkeypatch, fake_mlx):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"x")

    def boom(*a, **k):
        raise RuntimeError("metal oom")

    _install_parakeet(monkeypatch, boom)

    with pytest.raises(TranscriptionError):
        transcribe_audio_parakeet(str(audio))

    assert fake_mlx == ["clear_cache"]
