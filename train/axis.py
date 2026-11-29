"""artifacts/models/axis_calibration_d3d.npz: the DIII-D Thomson-axis calibration (offset dR, dZ; head W, scale).

The base is position.axis_target(calibrated=False) (the uncalibrated Thomson centroid series as inference computes
it); the truth is the EFIT magnetic axis. On frames above the Ip cut (train.common): the offset (dR, dZ) is the median
error base - truth, and the head is a ridge regression of the remaining error on position._head_features, columns
scaled by their norms (axis_target subtracts (features / scale) @ W after the offset). Fit on fit_shots(112, seed 17),
a size at which the select-shot error is stable across seeds; the ridge strength is chosen on the select shots by
pooled squared error of the calibrated target.

    python -m train.axis --out <dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from elmeq import machine as M
from elmeq import position

from . import common, splits

N_SHOTS, SEED = 112, 17
LAMS = (1e-3, 1e-2, 1e-1, 1.0)


def collect(stems):
    """(features, base - truth error (n, 2)) on the frames above the Ip cut with a finite truth axis; shots without
    a vertical Thomson spread are skipped (axis_target zeroes their Z after calibration)."""
    geom = M.machine("d3d")
    X, E = [], []
    for s in stems:
        d, _, r = common.truth(s, ["efit_r_axis", "efit_z_axis"])
        if position._pick(d, "Z") is None:
            continue
        ax = np.stack([np.asarray(r["efit_r_axis"], float), np.asarray(r["efit_z_axis"], float)], 1)
        m = common.frames(d)
        m = m[np.isfinite(ax[m]).all(1)]
        if len(m) < 3:
            continue
        X.append(position._head_features(d)[m])
        E.append(position.axis_target(d, geom, calibrated=False)[m] - ax[m])
    return np.concatenate(X), np.concatenate(E)


def ridge(X, Y, lam):
    sc = np.linalg.norm(X, axis=0) + 1e-30
    A = X / sc
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y), sc


def report(name, E):
    r = np.hypot(E[:, 0], E[:, 1])
    return (f"{name:>10}  rms R {100 * np.sqrt(np.mean(E[:, 0] ** 2)):.2f} cm  Z {100 * np.sqrt(np.mean(E[:, 1] ** 2)):.2f}"
            f" cm  |  |err| median {100 * np.median(r):.2f}  p90 {100 * np.percentile(r, 90):.2f} cm")


def build(out):
    """Fit offset and head; write axis_calibration_d3d.npz into out."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    X, E = collect(splits.fit_shots(N_SHOTS, SEED))
    Xs, Es = collect(splits.select_shots())
    off = np.median(E, 0)
    res = {lam: ridge(X, E - off, lam) for lam in LAMS}
    sse = {lam: float(((Es - off - (Xs / sc) @ W) ** 2).sum()) for lam, (W, sc) in res.items()}
    lam = min(sse, key=sse.get)
    W, sc = res[lam]
    print(f"fit {len(E)} frames, select {len(Es)} frames; offset dR {off[0]:.4f} dZ {off[1]:.4f}; "
          f"select SSE by lambda {sse} -> {lam}")
    for nm, err in (("raw", Es), ("offset", Es - off), ("calibrated", Es - off - (Xs / sc) @ W)):
        print(report(nm, err))
    np.savez(out / "axis_calibration_d3d.npz", dR=off[0], dZ=off[1], W=W, scale=sc)
    print(f"wrote {out / 'axis_calibration_d3d.npz'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    build(ap.parse_args().out)
