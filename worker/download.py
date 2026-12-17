"""Bounded curl downloads with validated, in-job resume support."""

import re
import shutil
import subprocess
import tempfile
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable

MAX_ATTEMPTS = 4
CONNECT_TIMEOUT_SECONDS = 20
ATTEMPT_TIMEOUT_SECONDS = 900
MIN_BYTES_PER_SECOND = 64 * 1024
SLOW_TIMEOUT_SECONDS = 45


def _response(path: Path) -> tuple[int, dict[str, str]]:
    """Read the final response, ignoring proxy and redirect header blocks."""
    status, headers = 0, {}
    if not path.exists():
        return status, headers
    for line in path.read_text(encoding="iso-8859-1").splitlines():
        if line.startswith("HTTP/"):
            fields = line.split()
            status = int(fields[1]) if len(fields) > 1 and fields[1].isdigit() else 0
            headers = {}
        elif ":" in line:
            key, value = line.split(":", 1)
            headers[key.lower()] = value.strip()
    return status, headers


def _validator(headers: dict[str, str]) -> tuple[str, str] | None:
    """Prefer a strong ETag; only use dates old enough to be strong validators."""
    etag = headers.get("etag", "")
    if etag.startswith('"') and etag.endswith('"'):
        return "etag", etag
    # RFC 9110 section 8.8.2.2: a client may treat Last-Modified as strong
    # when Date is at least 60 seconds later. Fresh dynamic ads often fail this.
    try:
        modified = parsedate_to_datetime(headers["last-modified"])
        date = parsedate_to_datetime(headers["date"])
        if (date - modified).total_seconds() >= 60:
            return "last-modified", headers["last-modified"]
    except (KeyError, TypeError, ValueError, OverflowError):
        pass
    return None


def download_audio(
    url: str,
    dest: Path,
    resolve: Callable[[str], str | None] = lambda host: None,
) -> None:
    """Retry interrupted downloads, appending only validated ranges of one file.

    Keep the resolved media URL and its validator across attempts so changing
    redirect/ad sessions cannot splice together different audio. Partial bytes
    survive reconnects within this call; they are not a cache across worker jobs.
    """
    active_url = url
    validator: tuple[str, str] | None = None
    total: int | None = None
    overrides: dict[str, str] = {}
    last_error = "no audio received"

    with tempfile.TemporaryDirectory(prefix="download-", dir=dest.parent) as scratch:
        part = Path(scratch) / "response.audio"
        header_file = Path(scratch) / "headers"
        for attempt in range(MAX_ATTEMPTS):
            offset = dest.stat().st_size if dest.exists() and validator else 0
            part.unlink(missing_ok=True)
            header_file.unlink(missing_ok=True)
            command = [
                "curl", "--location", "--fail", "--silent", "--show-error",
                "--connect-timeout", str(CONNECT_TIMEOUT_SECONDS),
                "--max-time", str(ATTEMPT_TIMEOUT_SECONDS),
                "--speed-limit", str(MIN_BYTES_PER_SECOND),
                "--speed-time", str(SLOW_TIMEOUT_SECONDS),
                "--header", "Accept-Encoding: identity",
                "--user-agent", "AdNihilator/1.0 (Podcast Downloader)",
                "--dump-header", str(header_file), "--output", str(part),
                "--write-out", "%{url_effective}",
            ]
            if offset:
                command += ["--range", f"{offset}-", "--header", f"If-Range: {validator[1]}"]
            for host, address in overrides.items():
                command += ["--resolve", f"{host}:443:{address}", "--resolve", f"{host}:80:{address}"]
            try:
                result = subprocess.run(
                    command + [active_url], capture_output=True, text=True,
                    timeout=ATTEMPT_TIMEOUT_SECONDS + 10,
                )
            except subprocess.TimeoutExpired:
                # subprocess.run has killed/reaped curl. Its on-disk headers
                # and body can still be validated for a reconnect.
                result = subprocess.CompletedProcess(command, 28, "", "")
            status, headers = _response(header_file)
            received = part.stat().st_size if part.exists() else 0
            last_error = f"curl exit {result.returncode}, HTTP {status}"
            accepted = False
            expected_chunk: int | None = None

            if headers.get("content-encoding", "identity").lower() != "identity":
                last_error = "unexpected encoded audio response"
            elif status == 200 and part.exists():
                # Includes If-Range mismatch / servers ignoring Range: replace,
                # never append a full response to the partial file.
                length = headers.get("content-length", "")
                total = int(length) if length.isdigit() else None
                if total is None or received <= total:
                    part.replace(dest)
                    # A hard subprocess timeout may lose curl's effective URL.
                    # Without that URL, do not resume through dynamic redirects.
                    validator = _validator(headers) if result.stdout.strip() else None
                    active_url = result.stdout.strip() or active_url
                    expected_chunk = total
                    accepted = True
            elif status == 206 and offset and part.exists():
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", headers.get("content-range", ""))
                if match:
                    start, end, size = map(int, match.groups())
                    expected_chunk = end - start + 1
                    if (start == offset and start <= end < size and size == total
                            and result.stdout.strip() == active_url
                            and received <= expected_chunk and _validator(headers) == validator):
                        with dest.open("ab") as output, part.open("rb") as source:
                            shutil.copyfileobj(source, output)
                        accepted = True
                if not accepted:
                    last_error = "source changed or returned an invalid resume range"

            if accepted:
                complete_size = total is None or dest.stat().st_size == total
                if result.returncode == 0 and complete_size and (expected_chunk is None or received == expected_chunk):
                    return
                last_error = "audio transfer interrupted or incomplete"
            elif status in (200, 206, 416):
                # Bad or stale range: the next attempt starts from byte zero.
                validator, total = None, None

            if result.returncode == 6:
                match = re.search(r"Could not resolve host: (\S+)", result.stderr)
                if match:
                    address = resolve(match.group(1))
                    if address:
                        overrides[match.group(1)] = address
            elif 400 <= status < 500 and status not in (408, 416, 429):
                break

            if attempt + 1 < MAX_ATTEMPTS:
                retained = dest.stat().st_size if dest.exists() and validator else 0
                print(f"  Download interrupted; retry {attempt + 2}/{MAX_ATTEMPTS}"
                      f" (resume at {retained} bytes)" if retained else
                      f"  Download interrupted; retry {attempt + 2}/{MAX_ATTEMPTS} from start")

    # URLs and curl stderr can contain signed URLs or credentials.
    raise RuntimeError(f"Audio download failed after retries: {last_error}")
