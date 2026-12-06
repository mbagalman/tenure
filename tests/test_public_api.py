"""Public API surface and packaging metadata invariants."""

from __future__ import annotations

import re
from pathlib import Path

import tenure

ROOT = Path(__file__).resolve().parents[1]


def test_all_exports_exist():
    missing = [name for name in tenure.__all__ if not hasattr(tenure, name)]
    assert not missing, f"names in __all__ missing from tenure: {missing}"
    assert "ParametricGroupCurve" in tenure.__all__
    assert "HybridGroupCurve" in tenure.__all__
    assert "GroupCurve" in tenure.__all__
    assert "HazardCurve" in tenure.__all__


def test_version_matches_pyproject():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    assert match is not None, "could not find version in pyproject.toml"
    assert tenure.__version__ == match.group(1)


def test_reference_docs_match_public_exports():
    ref_dir = ROOT / "docsite" / "reference"
    documented = set()
    for page in ref_dir.glob("*.md"):
        text = page.read_text(encoding="utf-8")
        documented.update(re.findall(r"^::: tenure\.(?:[\w.]+\.)?(\w+)", text, re.M))
    exported = set(tenure.__all__) - {"__version__"}
    assert documented == exported
