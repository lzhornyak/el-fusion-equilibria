"""artifacts/models/ion_ratio_d3d.json: DIII-D's betaN total-to-electron pressure ratio r_ion (readout.q95_betaN).

betaN is read off each frame's own map as 200 mu0 r_ion <p_e> a / (B0 Ip[MA]); r_ion carries the ion and fast-ion
pressure Thomson does not measure.  It is fitted through the whole inference pipeline: each fit shot is predicted
(predict.predict_shot) with r_ion = 1, which gives the electron-only betaN of the emitted maps, and r_ion is the
median, over the frames above the Ip cut (train.common) with both values finite and positive, of EFIT's betaN over
that electron-only betaN.  The median is selection-free and robust to the frames whose map or Thomson read-out
fails.  MAST has no labels: its r_ion is the literature constant in elmeq/machine.py.

Inputs: DIII-D training shots under $ELMEQ_DATA (train/splits: fit_shots(96, 3)); their efit_beta_n is the only
label read.  per_shot/ caches each shot's two series; fit_summary.json reports the fit.

    python -m train.ion_ratio --out <dir> [--workers 6]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from elmeq import data
from elmeq import machine as M
from elmeq import predict as P

from . import common, splits

NAME = "ion_ratio_d3d.json"
N_SHOTS, SEED = 96, 3
_MO = None


def _shot(stem):
    """(EFIT betaN, electron-only betaN of the pipeline's maps) on the frames above the Ip cut."""
    global _MO
    M.MACHINES["d3d"]["r_ion"] = 1.0
    if _MO is None:
        _MO = P.Models("d3d")
    f = splits.train_file(stem)
    d = data.load(f, "d3d")
    _, info = P.predict_shot(d, _MO)
    k = common.frames(d)
    efit = np.asarray(pd.read_parquet(f, columns=["efit_beta_n"]).iloc[0]["efit_beta_n"], float)
    return efit[k], np.array([info[i]["betaN"] for i in k], float)


def build(out, workers=6):
    """Predict the fit shots, fit the median ratio; write ion_ratio_d3d.json into out."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    stems = splits.fit_shots(N_SHOTS, SEED)
    common.per_shot(_shot, stems, out / "per_shot", workers)
    rows = [common.cached(out / "per_shot", s) for s in stems]
    t, e = (np.concatenate(c) for c in zip(*rows))
    m = np.isfinite(t) & np.isfinite(e) & (t > 0) & (e > 0)
    q = t[m] / e[m]
    r = float(np.median(q))
    per = [np.median(a[k] / b[k]) for a, b in rows if (k := (a > 0) & (b > 0)).any()]
    summ = dict(r_ion=r, frames=int(m.sum()), shots=len(per), iqr=[float(v) for v in np.percentile(q, [25, 75])],
                median_of_shot_medians=float(np.median(per)), lsq_through_origin=float(t[m] @ e[m] / (e[m] @ e[m])))
    print(json.dumps(summ))
    (out / "fit_summary.json").write_text(json.dumps(summ, indent=1))
    (out / NAME).write_text(json.dumps(dict(r_ion=round(r, 4))) + "\n")
    print(f"wrote {out / NAME}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    build(a.out, a.workers)
