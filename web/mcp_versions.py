"""MCP protocol revisions served by the transcript adapter.

The adapter speaks the initialize-based ("legacy") era only. Every revision in
that era from 2025-03-26 on is a superset of what this read-only, tools-only,
stateless adapter needs, so it can honestly serve each one. The handshake-free
2026-07-28 ("modern") era is not implemented: modern requests get HTTP 400
with a non-modern body, which dual-era clients treat as the signal to fall back
to initialize.
"""

from __future__ import annotations

# Newest first. initialize answers with the requested revision when listed here,
# otherwise with the newest one.
SUPPORTED: tuple[str, ...] = ("2025-11-25", "2025-06-18", "2025-03-26")
LATEST = SUPPORTED[0]

# The Streamable HTTP spec says to assume 2025-03-26 when a request carries no
# MCP-Protocol-Version header.
DEFAULT_HEADER_VERSION = "2025-03-26"

# JSON-RPC batching was removed in 2025-06-18.
_BATCHING = frozenset({"2025-03-26"})


def negotiate(requested: str) -> str:
    """Return the revision to answer an initialize request with."""
    return requested if requested in SUPPORTED else LATEST


def header_version(value: str | None) -> str | None:
    """Return the revision a request uses, or None when it is not supported."""
    if value is None:
        return DEFAULT_HEADER_VERSION
    return value if value in SUPPORTED else None


def allows_batch(version: str) -> bool:
    return version in _BATCHING
