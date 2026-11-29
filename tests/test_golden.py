"""The submission pipeline reproduces the reference predictions bit for bit on public-test inputs (no labels):
MAST shots 0, 5, 400 and DIII-D shots 3, 100 of the public test split.  About 1 minute on one core.  Needs the
competition data ($ELMEQ_DATA; skipped without it) and the compiled law operators (`python -m elmeq.law`)."""
from pathlib import Path

import numpy as np
import pytest

from elmeq import data, export, predict
from elmeq import machine as M

GOLD = Path(__file__).parent / "golden"
CASES = [("mast", 0), ("mast", 5), ("mast", 400), ("d3d", 3), ("d3d", 100)]


@pytest.mark.parametrize("tag,si", CASES)
def test_reproduces_reference(tag, si, tmp_path):
    if not (Path(M.DATA) / M.MACHINES[tag]["split"]["public"]).is_dir():
        pytest.skip(f"no {tag} public-test data under {M.DATA}")
    export.write_part(data.load(data.test_files(tag)[si], tag), predict.Models(tag), tmp_path / f"shot_{si:04d}.npz")
    new, ref = np.load(tmp_path / f"shot_{si:04d}.npz"), np.load(GOLD / tag / f"shot_{si:04d}.npz")
    assert sorted(new.files) == sorted(ref.files)
    for k in ref.files:
        np.testing.assert_array_equal(new[k], ref[k], err_msg=f"{tag} shot {si}: {k}")
