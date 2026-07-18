"""Safety: verify the ORIGINAL token-trust-analyzer project was not modified.

Compares every original source file against the checksum baseline captured when the
copy was made (``tests/original_baseline.sha256``). If the original directory is not
present (e.g. running the copy in isolation), the test skips rather than failing.
"""

from __future__ import annotations

import hashlib
import os

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ORIGINAL = os.path.join(os.path.dirname(_REPO), "token-trust-analyzer")
_BASELINE = os.path.join(_REPO, "tests", "original_baseline.sha256")


def _load_baseline() -> dict[str, str]:
    mapping: dict[str, str] = {}
    with open(_BASELINE, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            digest, path = line.split(None, 1)
            mapping[path] = digest
    return mapping


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.mark.skipif(not os.path.isdir(_ORIGINAL), reason="original project not present")
def test_original_files_unchanged():
    baseline = _load_baseline()
    assert baseline, "baseline manifest is empty"
    changed, missing = [], []
    for rel, expected in baseline.items():
        abs_path = os.path.join(_ORIGINAL, rel[2:] if rel.startswith("./") else rel)
        if not os.path.exists(abs_path):
            missing.append(rel)
            continue
        if _sha256(abs_path) != expected:
            changed.append(rel)
    assert not changed, f"Original files were modified: {changed}"
    assert not missing, f"Original files were removed: {missing}"


@pytest.mark.skipif(not os.path.isdir(_ORIGINAL), reason="original project not present")
def test_original_has_no_fintrust_leakage():
    """The original must not contain any FinTrust-specific modules (proves isolation)."""
    for leaked in ("gemma", "financial", "risk", "document_processing"):
        assert not os.path.exists(os.path.join(_ORIGINAL, leaked)), (
            f"FinTrust module '{leaked}' leaked into the original project"
        )
