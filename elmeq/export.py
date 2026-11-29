"""Sharded submission export: per-shot part files (atomic, resumable), then one assembled .npz.

    python -m elmeq.export run --tag mast --split private --out <dir> --workers 6 [--no-guard] [--identity-density]
    python -m elmeq.export assemble --tag mast --split private --out <dir>

A worker processes shots shard, shard + n_shards, ... in order.  The pipeline's switches (predict.Models; the default
is the reference configuration: guard on, learned density) are recorded in <dir>/variant.json by `run`, which refuses
a <dir> made with other switches; `assemble` copies them, with the artifacts' MANIFEST.sha256 digest, into
<split directory>.json next to the .npz.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import THREAD_ENV
from . import machine as M


def write_part(d, models, part):
    """Predict one loaded shot and write its part file atomically."""
    from . import predict
    psi, info = predict.predict_shot(d, models)
    stored, q, b = predict.emit(d, psi, info)
    assert stored.shape == (len(d["times"]), 65, 65)
    tmp = part.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, psirz=stored, q95=q, betaN=b, T=len(d["times"]))
    tmp.rename(part)


def worker(tag, shard, n_shards, out, max_shots=0, split="public", guard=True, identity_density=False):
    from . import data, predict
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    models = predict.Models(tag, guard=guard, identity_density=identity_density)
    files = data.test_files(tag, split)[:max_shots or None]
    for si in range(shard, len(files), n_shards):
        part = out / f"shot_{si:04d}.npz"
        if part.exists():
            continue
        try:
            d = data.load(files[si], tag)
            write_part(d, models, part)
            print(f"[{tag} s{shard}] {si:04d} T={len(d['times'])}", flush=True)
        except Exception as exc:
            print(f"[{tag} s{shard}] {si:04d} FAILED {type(exc).__name__}: {exc}", flush=True)


def run(tag, out, workers=6, max_shots=0, split="public", guard=True, identity_density=False):
    """Fan the shards out over OS processes (one BLAS thread each) and wait; re-running resumes."""
    out = Path(out).resolve(); (out / "logs").mkdir(parents=True, exist_ok=True)
    variant = dict(guard=guard, identity_density=identity_density)
    vf = out / "variant.json"
    if vf.exists() and json.loads(vf.read_text()) != variant:
        raise SystemExit(f"{out} holds parts made with {vf.read_text()}, not {variant}")
    vf.write_text(json.dumps(variant) + "\n")
    env = dict(os.environ, **THREAD_ENV)
    env["PYTHONPATH"] = M.REPO
    procs = []
    for i in range(workers):
        cmd = [sys.executable, "-m", "elmeq.export", "worker", "--tag", tag, "--shard", str(i),
               "--n-shards", str(workers), "--out", str(out), "--max-shots", str(max_shots), "--split", split]
        cmd += ["--no-guard"] * (not guard) + ["--identity-density"] * identity_density
        fh = open(out / "logs" / f"shard_{i:02d}.log", "w")
        procs.append((subprocess.Popen(cmd, env=env, cwd=M.REPO, stdout=fh, stderr=subprocess.STDOUT), fh))
    rc = [p.wait() for p, _ in procs]
    for _, fh in procs:
        fh.close()
    return rc


def assemble(tag, out, split="public"):
    """Parts -> {split}.npz (shot_XXXX_psirz / _q95 / _betaN) after a structural check of every part."""
    from . import data
    out = Path(out).resolve()
    dest = out / f"{M.MACHINES[tag]['split'][split]}.npz"
    files = data.test_files(tag, split)
    preds, bad = {}, []
    for si in range(len(files)):
        p = out / f"shot_{si:04d}.npz"
        if not p.exists():
            bad.append((si, "missing"))
            continue
        z = np.load(p)
        T = int(z["T"])
        if z["psirz"].shape != (T, 65, 65) or z["q95"].shape != (T,) or z["betaN"].shape != (T,):
            bad.append((si, "shape"))
        elif not np.isfinite(z["psirz"]).all():
            bad.append((si, "nonfinite psi"))
        else:
            preds.update({f"shot_{si:04d}_psirz": z["psirz"], f"shot_{si:04d}_q95": z["q95"],
                          f"shot_{si:04d}_betaN": z["betaN"]})
    if bad:
        print(f"*** {len(bad)} bad shots: {bad[:10]}")
        return bad
    np.savez_compressed(dest, **preds)
    man = Path(M.ARTIFACTS) / "MANIFEST.sha256"
    meta = dict(tag=tag, split=split, shots=len(files), variant=json.loads((out / "variant.json").read_text()),
                artifacts_manifest_sha256=hashlib.sha256(man.read_bytes()).hexdigest() if man.exists() else None)
    dest.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"assembled {dest} ({len(files)} shots), {json.dumps(meta['variant'])}")
    return []


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("worker", "run", "assemble"))
    ap.add_argument("--tag", required=True, choices=("d3d", "mast"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-shots", type=int, default=0)
    ap.add_argument("--split", default="public", choices=("public", "private"))
    ap.add_argument("--no-guard", action="store_true", help="switch off the profile head's validity guard")
    ap.add_argument("--identity-density", action="store_true", help="no learned density (no redistribution)")
    a = ap.parse_args()
    sw = dict(guard=not a.no_guard, identity_density=a.identity_density)
    if a.cmd == "worker":
        worker(a.tag, a.shard, a.n_shards, a.out, a.max_shots, a.split, **sw)
    elif a.cmd == "run":
        run(a.tag, a.out, a.workers, a.max_shots, a.split, **sw)
    else:
        assemble(a.tag, a.out, split=a.split)
