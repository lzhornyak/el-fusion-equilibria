"""elmeq: free-boundary equilibria psi(R, Z) plus q95 / betaN from magnetics, Thomson and machine geometry.

Modules: machine (geometry, constants, artifact paths), law (compiles the learned law), data (shot loading;
data_fixes is the starter kit's errata module), gs (free-boundary solve with the learned law), profiles (source basis,
profile head, prescription), position (radial target, vertical setpoint), diffusion (current diffusion + Redl
bootstrap, stepped by elm1d), density (learned current redistribution), readout (q95 / betaN), predict (one shot),
export (sharded submission).

Environment contract (set here): float64 JAX on the CPU, and ONE BLAS thread -- OpenBLAS's multi-threaded gemv
sums in a different order (q95 moves by ~2e-5), so results are bit-reproducible only single-threaded.
"""
import os

THREAD_ENV = dict(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for _k, _v in THREAD_ENV.items():
    os.environ.setdefault(_k, _v)

import warnings

import numpy
from threadpoolctl import threadpool_limits

_BLAS = threadpool_limits(limits=1)


def _cpu_flags():
    try:
        with open("/proc/cpuinfo") as f:
            return next((line.split(":", 1)[1].split() for line in f if line.startswith("flags")), [])
    except OSError:
        return []


if "avx512f" not in _cpu_flags() or os.environ.get("OPENBLAS_CORETYPE") != "SkylakeX":
    warnings.warn("elmeq: the reference predictions were made with OpenBLAS's AVX-512 (SkylakeX) kernels, but this "
                  "CPU has no AVX-512 or OPENBLAS_CORETYPE is not SkylakeX (run inside `pixi run`). Results will "
                  "differ from the reference in the last digits, which moves q95 and betaN on frames near a contour "
                  "or guard threshold (README).", stacklevel=2)
