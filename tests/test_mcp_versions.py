from web import mcp_versions


def test_negotiate_echoes_supported_and_offers_newest_otherwise():
    for version in mcp_versions.SUPPORTED:
        assert mcp_versions.negotiate(version) == version
    assert mcp_versions.negotiate("2026-07-28") == "2025-11-25"
    assert mcp_versions.negotiate("2024-11-05") == "2025-11-25"


def test_header_defaults_to_2025_03_26_and_rejects_unknown():
    assert mcp_versions.header_version(None) == "2025-03-26"
    assert mcp_versions.header_version("2025-06-18") == "2025-06-18"
    assert mcp_versions.header_version("2026-07-28") is None
    assert mcp_versions.header_version("") is None


def test_batching_only_on_2025_03_26():
    assert mcp_versions.allows_batch("2025-03-26")
    assert not mcp_versions.allows_batch("2025-06-18")
    assert not mcp_versions.allows_batch("2025-11-25")
