"""Shared by the trainers: a training shot's truth maps, the Ip frame cut, per-shot caches over a spawn pool."""
import multiprocessing as mp
import os
import pickle
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from elmeq import data

from . import splits

IP_FRAC = 0.3


def frames(d, stride=1):
    """Every stride-th frame above the Ip cut."""
    a = np.abs(np.asarray(d["Ip"], float))
    if not np.isfinite(a).any():
        return np.zeros(0, int)
    return np.flatnonzero(a > IP_FRAC * np.nanmax(a))[::stride]


def truth(stem, columns=()):
    """(shot dict, EFIT psi (T, nZ, nR) in the physical frame, the parquet row with `columns`) of a training shot."""
    f = splits.train_file(stem)
    r = pd.read_parquet(f, columns=["efit_psirz", *columns]).iloc[0]
    d = data.load(f, "d3d")
    return d, d["psi_sign"] * np.array([np.stack(x) for x in r["efit_psirz"]], float), r


def _save(fn, cache, stem):
    p = cache / f"{stem}.pkl"
    with open(p.with_suffix(".tmp"), "wb") as f:
        pickle.dump(fn(stem), f)
    os.replace(p.with_suffix(".tmp"), p)
    return stem


def per_shot(fn, stems, cache, workers, initializer=None, initargs=()):
    """fn(stem) for every stem not yet in `cache` (spawn pool), each result pickled to <cache>/<stem>.pkl."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    todo = [s for s in stems if not (cache / f"{s}.pkl").exists()]
    if todo:
        with mp.get_context("spawn").Pool(workers, initializer=initializer, initargs=initargs) as p:
            for i, _ in enumerate(p.imap_unordered(partial(_save, fn, cache), todo)):
                if i % 20 == 0:
                    print(f"  {cache.parent.name}: {i + 1}/{len(todo)} shots", flush=True)


def cached(cache, stem):
    with open(Path(cache) / f"{stem}.pkl", "rb") as f:
        return pickle.load(f)
