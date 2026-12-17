"""Exercise real curl reconnects against a local, deliberately flaky server."""

import socket
import subprocess
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

import pytest

from worker import download

OLD = b"original-audio-" * 2048
NEW = b"different-ads!-" * 2048
CUT = 4096


@contextmanager
def source(mode: str) -> Iterator[tuple[str, list[tuple[str, str | None, str | None]]]]:
    """Serve a redirect and media that disconnects once, then handles ranges."""
    requests: list[tuple[str, str | None, str | None]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/feed":
                requests.append((self.path, None, None))
                self.send_response(302)
                self.send_header("Location", "/media")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            requests.append((self.path, self.headers.get("Range"), self.headers.get("If-Range")))
            count = sum(path == "/media" for path, _, _ in requests)
            if mode == "range-rejected" and self.headers.get("Range"):
                self.send_response(416)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            changed = mode == "changed" and count > 1
            data = NEW if changed else OLD
            partial = count == 1 or mode == "always-interrupt"
            ranged = self.headers.get("Range") and mode not in ("ignored", "changed")
            offset = int(self.headers["Range"].removeprefix("bytes=").removesuffix("-")) if ranged else 0
            self.send_response(206 if ranged else 200)
            if mode == "changed-etag" and count == 2:
                self.send_header("ETag", '"new"')
            elif mode != "no-validator":
                self.send_header("ETag", '"new"' if changed else ('W/"old"' if mode == "weak" else '"old"'))
            if mode == "date-validator":
                # Weak ETags are not usable for If-Range; a sufficiently old date is.
                self.send_header("ETag", 'W/"old"')
                self.send_header("Last-Modified", "Mon, 01 Jan 2024 00:00:00 GMT")
            if ranged:
                start = offset + 1 if mode == "bad-range" and count == 2 else offset
                self.send_header("Content-Range", f"bytes {start}-{len(data)-1}/{len(data)}")
            self.send_header("Content-Length", str(len(data) - offset))
            self.end_headers()
            body = data[offset:offset + CUT] if partial else data[offset:]
            self.wfile.write(body)
            self.wfile.flush()
            if partial:
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/feed", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_resumes_disconnected_audio_and_pins_redirect(tmp_path: Path) -> None:
    with source("resume") as (url, requests):
        target = tmp_path / "audio.mp3"
        download.download_audio(url, target)
    assert target.read_bytes() == OLD
    assert requests == [("/feed", None, None), ("/media", None, None), ("/media", f"bytes={CUT}-", '"old"')]


@pytest.mark.parametrize("mode", ["changed", "ignored", "no-validator", "weak", "bad-range", "changed-etag", "range-rejected"])
def test_never_mixes_different_or_unvalidated_audio(tmp_path: Path, mode: str) -> None:
    with source(mode) as (url, requests):
        target = tmp_path / "audio.mp3"
        download.download_audio(url, target)
    assert target.read_bytes() == (NEW if mode == "changed" else OLD)
    if mode in ("no-validator", "weak"):
        assert all(not byte_range for _, byte_range, _ in requests)
    if mode in ("bad-range", "changed-etag", "range-rejected"):
        assert requests[-1] == ("/media", None, None)


def test_resumes_using_strong_last_modified(tmp_path: Path) -> None:
    with source("date-validator") as (url, requests):
        target = tmp_path / "audio.mp3"
        download.download_audio(url, target)
    assert target.read_bytes() == OLD
    assert requests[-1][1:] == (f"bytes={CUT}-", "Mon, 01 Jan 2024 00:00:00 GMT")


def test_exhausts_retry_budget_without_claiming_success(tmp_path: Path) -> None:
    with source("always-interrupt") as (url, requests):
        with pytest.raises(RuntimeError, match="interrupted or incomplete"):
            download.download_audio(url, tmp_path / "audio.mp3")
    assert sum(path == "/media" for path, _, _ in requests) == download.MAX_ATTEMPTS


def test_slow_transfer_reconnects_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_run = subprocess.run

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        result = real_run(command, **kwargs)
        # Simulate curl's low-speed timeout after the server's first partial.
        if result.returncode == 18:
            return subprocess.CompletedProcess(command, 28, result.stdout, "Operation too slow")
        return result

    monkeypatch.setattr(download.subprocess, "run", run)
    with source("resume") as (url, requests):
        target = tmp_path / "audio.mp3"
        download.download_audio(url, target)
    assert target.read_bytes() == OLD
    assert requests[-1][1] == f"bytes={CUT}-"


def test_recent_last_modified_cannot_validate_resume() -> None:
    assert download._validator({"date": "Mon, 01 Jan 2024 00:00:30 GMT", "last-modified": "Mon, 01 Jan 2024 00:00:00 GMT"}) is None


def test_subprocess_timeout_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_run = subprocess.run
    timed_out = False

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        nonlocal timed_out
        if not timed_out:
            timed_out = True
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return real_run(command, **kwargs)

    monkeypatch.setattr(download.subprocess, "run", run)
    with source("resume") as (url, _):
        target = tmp_path / "audio.mp3"
        download.download_audio(url, target)
    assert target.read_bytes() == OLD


def test_hard_timeout_without_final_url_restarts_safely(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_run = subprocess.run

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        result = real_run(command, **kwargs)
        if result.returncode == 18:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return result

    monkeypatch.setattr(download.subprocess, "run", run)
    with source("resume") as (url, requests):
        target = tmp_path / "audio.mp3"
        download.download_audio(url, target)
    assert target.read_bytes() == OLD
    assert all(byte_range is None for _, byte_range, _ in requests)


def test_dns_failure_retains_fallback_and_timeouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_run = subprocess.run
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        commands.append(command)
        if len(commands) == 1:
            return subprocess.CompletedProcess(command, 6, "", "curl: (6) Could not resolve host: media.invalid")
        return real_run(command, **kwargs)

    monkeypatch.setattr(download.subprocess, "run", run)
    with source("resume") as (url, _):
        download.download_audio(url, tmp_path / "audio.mp3", lambda host: "127.0.0.1")
    assert "media.invalid:443:127.0.0.1" in commands[1]
    assert all("--speed-time" in command and "--max-time" in command and "--connect-timeout" in command for command in commands)
