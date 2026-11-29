"""Every artifact from scratch, in dependency order, into one artifacts tree:

    python -m train --out <dir> [--workers N]

ELMEQ_ARTIFACTS is set to <dir> before elmeq is imported, so each step runs the inference code on the artifacts the
previous steps wrote.  Each step works in <dir>.work/<step> (its caches and reports; a rerun resumes there), then
copies its output files into <dir>; a step whose files are already in <dir> is skipped.  `compile` is
`python -m elmeq.law`, writing the operator files straight into <dir>/law.  Last, <dir>/MANIFEST.sha256 over
the steps' files.  train.oracle and train.law_mlp (law/{metric,source}_mlp.npz) are validation tools, not steps.
"""
import argparse
import hashlib
import importlib
import os
import shutil
import time
from pathlib import Path

STEPS = [
    ("geometry", "geometry", ["d3d.npz", "d3d_filaments.npz", "mast.npz", "mast_filaments.npz"], False),
    ("envelope", "geometry", ["d3d_domain.npz"], True),
    ("law", "law", ["law.json"], True),
    ("compile", "law", ["elmop_d3d_s4law.npz", "elmop_mast_s4law.npz"], False),
    ("axis", "models", ["axis_calibration_d3d.npz"], False),
    ("profile_head", "models", ["profile_head.npz", "mean_shape.npz"], True),
    ("resistivity", "models", ["resistivity.json"], True),
    ("density", "models", ["density.npz"], True),
    ("ion_ratio", "models", ["ion_ratio_d3d.json"], True),
]


def main(out, workers):
    out = Path(out).resolve()
    os.environ["ELMEQ_ARTIFACTS"] = str(out)
    for step, sub, files, par in STEPS:
        dst = out / sub
        t0 = time.time()
        if step == "compile":
            from elmeq import law
            if all(Path(law.law_path(t)).exists() for t in law.COMPILED):
                continue
            law.compile_all()
        else:
            if files and all((dst / f).exists() for f in files):
                continue
            build = importlib.import_module(f"train.{step}").build
            work = Path(f"{out}.work") / step
            build(work, **(dict(workers=workers) if par else {}))
            dst.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(work / f, dst / f)
        print(f"[train] {step}: {time.time() - t0:.0f} s", flush=True)
    rows = sorted(f"./{sub}/{f}" for _, sub, files, _ in STEPS for f in files)
    (out / "MANIFEST.sha256").write_text("".join(
        f"{hashlib.sha256((out / r).read_bytes()).hexdigest()}  {r}\n" for r in rows))
    print(f"[train] wrote {out / 'MANIFEST.sha256'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    main(a.out, a.workers)
