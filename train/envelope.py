"""Build artifacts/geometry/d3d_domain.npz: the DIII-D plasma domain from the training set -- the union of every
frame's EFIT LCFS (filled) over the select and fit shots (train/splits; the 48 gate shots excluded), dilated by two
cells.  The same construction as the scorer's envelope, but from labels the DIII-D path may use, so no test-fold
aggregate enters a prediction.  (MAST has no training labels; its domain is label-free, gs.domain_mask.)

    python -m train.envelope --out <dir> [--workers 3] [--kit <starter kit dir>]

Grid: train.geometry.grid.  --kit only adds a comparison print against the kit's scorer envelope
(fusion_scoring/masks/d3d_envelope.npz); it does not enter the artifact.
"""
import argparse
import multiprocessing as mp
import os
from functools import partial
from pathlib import Path

import numpy as np

from train import splits
from train.geometry import grid


def _shot(stem, R, Z):
    import pandas as pd
    from skimage.draw import polygon
    shape = (len(Z), len(R))
    r = pd.read_parquet(splits.train_file(stem), columns=["efit_lcfs_n", "efit_lcfs_r", "efit_lcfs_z"]).iloc[0]
    m = np.zeros(shape, bool)
    for n, lr, lz in zip(np.asarray(r["efit_lcfs_n"]), r["efit_lcfs_r"], r["efit_lcfs_z"]):
        n = int(n) if np.isfinite(n) else 0
        lr, lz = np.asarray(lr, float)[:n], np.asarray(lz, float)[:n]
        ok = np.isfinite(lr) & np.isfinite(lz)
        if ok.sum() < 3:
            continue
        ci = (lr[ok] - R[0]) / (R[1] - R[0])
        rj = (lz[ok] - Z[0]) / (Z[1] - Z[0])
        rr, cc = polygon(rj, ci, shape=shape)
        m[rr, cc] = True
    return m


def build(out, workers=3, kit=None):
    from scipy.ndimage import binary_dilation
    stems = splits.select_shots() + splits.fit_shots()
    R, Z = grid("d3d")
    with mp.get_context("spawn").Pool(workers) as p:
        masks = p.map(partial(_shot, R=R, Z=Z), stems, chunksize=16)
    union = np.any(np.stack(masks), 0)
    env = binary_dilation(union, iterations=2)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "d3d_domain.npz"), env_mask=env)
    msg = f"training shots {len(stems)}: union {union.sum()} nodes, envelope {env.sum()} nodes"
    if kit:
        e0 = np.load(Path(kit) / "fusion_scoring" / "masks" / "d3d_envelope.npz")["mask_coarse"].astype(bool)
        msg += (f"; scorer envelope {e0.sum()}; ours & ~scorer {int((env & ~e0).sum())}, "
                f"scorer & ~ours {int((e0 & ~env).sum())}")
    print(msg, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--kit", help="the official starter kit directory, for the comparison print only")
    a = ap.parse_args()
    build(a.out, a.workers, a.kit)
