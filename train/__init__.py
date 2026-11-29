"""Training: rebuilds every file in artifacts/ from the competition data and the code in this tree.

Reads DIII-D training labels only (MAST has none, and its path is label-free).  Not imported by the inference
package.  `python -m train --out <dir>` runs every step (train/__main__.py; law/{metric,source}_mlp.npz come from
`python -m train.law_mlp`, not a step); `python -m train.<step> --out <dir>` one.
Importing it forces elmeq.THREAD_ENV (float64, CPU, one thread), as `export run` does, in this process and the
workers it spawns.
"""
import os

from elmeq import THREAD_ENV

os.environ.update(THREAD_ENV)
