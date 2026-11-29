"""Every artifact listed in artifacts/MANIFEST.sha256 is present under $ELMEQ_ARTIFACTS with the listed SHA-256
(the two law operators once compiled by `python -m elmeq.law`, on an AVX-512 CPU).  No competition data needed; skipped when no listed artifact is present."""
import hashlib
from pathlib import Path

import pytest

from elmeq import machine as M

MANIFEST = Path(M.REPO) / "artifacts" / "MANIFEST.sha256"


def test_artifacts_match_manifest():
    rows = [ln.split(None, 1) for ln in MANIFEST.read_text().splitlines() if ln.strip()]
    paths = {name.strip(): Path(M.ARTIFACTS) / name.strip() for _, name in rows}
    if not any(p.is_file() for p in paths.values()):
        pytest.skip(f"no artifacts under {M.ARTIFACTS}")
    bad = [name for digest, name in rows
           if not paths[name.strip()].is_file()
           or hashlib.sha256(paths[name.strip()].read_bytes()).hexdigest() != digest]
    assert not bad, f"missing or mismatched artifacts: {bad}"
