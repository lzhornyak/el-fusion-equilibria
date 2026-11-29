"""The one DIII-D shot split every trainer draws from.

    gate    tools/conf48_stems.txt: the DIII-D gate (tools/score_d3d.py); never used by train/ for fitting or
            selection (some design choices outside train/ were compared on it)
    select  SELECT_N shots for model selection (early stopping, held-out losses)
    fit     the rest; trainers draw deterministic subsets with fit_shots(n, seed)
"""
import hashlib
from pathlib import Path

import numpy as np

from elmeq import machine as M

SEED = 20261018
SELECT_N = 64
TRAIN_SHA = "b76feb04c00806937c0b47cf117aa61355cd72c2e9e8cb0d1fc4757624826d7f"
GATE = Path(__file__).resolve().parents[1] / "tools" / "conf48_stems.txt"


def _pool():
    stems = sorted(p.name.split(".")[0] for p in (Path(M.DATA) / "diii_d_train").glob("*.parquet"))
    assert hashlib.sha256("\n".join(stems).encode()).hexdigest() == TRAIN_SHA, "diii_d_train file list changed"
    gate = set(GATE.read_text().split())
    rest = [s for s in stems if s not in gate]
    perm = np.random.default_rng(SEED).permutation(len(rest))
    return [rest[i] for i in perm[:SELECT_N]], [rest[i] for i in perm[SELECT_N:]]


def gate_shots():
    return GATE.read_text().split()


def select_shots():
    return _pool()[0]


def fit_shots(n=None, seed=0):
    """n fit-pool stems (all if n is None), a deterministic draw per seed."""
    fit = _pool()[1]
    if n is None:
        return fit
    return [fit[i] for i in np.random.default_rng(seed).choice(len(fit), n, replace=False)]


def train_file(stem):
    return Path(M.DATA) / "diii_d_train" / f"{stem}.parquet"
