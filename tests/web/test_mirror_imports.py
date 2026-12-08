"""The web service's mirror job must import without worker-only packages."""

import subprocess
import sys
import textwrap
from pathlib import Path


def test_mirror_imports_without_beautifulsoup():
    code = textwrap.dedent(
        """
        import sys
        sys.modules["bs4"] = None  # make `import bs4` fail, as on the server
        import web.services.mirror as mirror
        from worker.recovery import fetch
        mirror._default_fetch
        """
    )
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
