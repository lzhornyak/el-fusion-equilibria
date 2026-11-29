"""elmeq.predict.Q95_HEAD_MAX, the profile head's validity bound: the 99.5th percentile of EFIT q95 over the head's own
fit plasmas (train.profile_head: fit_shots(200, seed 11), every frame above the Ip cut of train.common).  A frame whose
predicted map reads a higher q95 is beyond the DIII-D plasmas the head was fitted on; inference re-solves it on the
fleet-mean shape.  A validation tool, not a step: it prints the value the constant was set to.

    python -m train.q95_range
"""
import numpy as np
import pandas as pd

from elmeq import data

from . import common, profile_head, splits

PCT = 99.5


def build():
    q = []
    for stem in splits.fit_shots(profile_head.N_SHOTS, profile_head.SEED):
        f = splits.train_file(stem)
        efit = np.abs(np.asarray(pd.read_parquet(f, columns=["efit_q95"]).iloc[0]["efit_q95"], float))
        q.append(efit[common.frames(data.load(f, "d3d"))])
    q = np.concatenate(q)
    q = q[np.isfinite(q)]
    print(f"EFIT q95 over {len(q)} fit frames: median {np.median(q):.2f}, {PCT}th percentile "
          f"{np.percentile(q, PCT):.2f}, max {q.max():.2f}")
    return float(np.percentile(q, PCT))


if __name__ == "__main__":
    build()
