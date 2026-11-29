"""DIII-D gate: predict held-out DIII-D training shots with elmeq and score them with the official kit's scorer.

Not part of the inference path.  The 48 shots in conf48_stems.txt (train/splits.gate_shots) enter no artifact:
train/ excludes them from every fit and selection.  Ground truth enters only the scorer (the kit's local_score
functions, run on local parquet instead of streaming).

    python tools/score_d3d.py --kit /path/to/starter --out /tmp/d3d_gate [--workers 22] [--per-shot BASE_OUT]
                              [--stems FILE] [--no-guard] [--identity-density]

--no-guard / --identity-density: the pipeline's switches, as in `python -m elmeq.export run`.

--per-shot attributes the S difference to another scored run (same stems) shot by shot: for each shot, S of BASE_OUT
with that shot's prediction taken from --out, minus S of BASE_OUT (written to <out>/per_shot.tsv).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from elmeq import THREAD_ENV
from train.splits import GATE, train_file


def predict(stem, out, **switches):
    from elmeq import data, export, predict as P
    part = out / f"{stem}.npz"
    if not part.exists():
        export.write_part(data.load(train_file(stem), "d3d"), P.Models("d3d", **switches), part)
    print(stem, flush=True)


def score(stems, out, kit, base=None):
    import pandas as pd
    sys.path.insert(0, str(kit))
    import local_score as K
    mask = np.load(Path(kit) / "fusion_scoring" / "masks" / "d3d_envelope.npz")
    R, Z, mc = mask["grid_R"], mask["grid_Z"], mask["mask_coarse"].astype(bool)
    mf = mc.astype(np.float64)
    shots, preds = [], []
    for stem in stems:
        r = pd.read_parquet(train_file(stem)).iloc[0]
        psi = np.array([np.stack(f) for f in r["efit_psirz"]], np.float32)
        shots.append(dict(psi=psi, q95=np.asarray(r["efit_q95"], float), betaN=np.asarray(r["efit_beta_n"], float)))
        preds.append(_pred(out, stem))
    refs = [K.build_reference(s["psi"], R, Z, mc, mf) for s in shots]
    st = dict(psi_sum=0.0, psi_sumsq=0.0, psi_n=0.0, scal_sum=np.zeros(K.N_SCALARS), scal_sumsq=np.zeros(K.N_SCALARS),
              scal_n=np.zeros(K.N_SCALARS), cons_sum=np.zeros(K.N_CONS), cons_sumsq=np.zeros(K.N_CONS),
              cons_n=np.zeros(K.N_CONS))
    for s, ref in zip(shots, refs):
        g = s["psi"].astype(np.float64); g = g[np.isfinite(g)]
        st["psi_sum"] += g.sum(); st["psi_sumsq"] += (g ** 2).sum(); st["psi_n"] += g.size
        for j, nm in enumerate(K.SCALARS):
            v = s[nm][np.isfinite(s[nm])]
            st["scal_sum"][j] += v.sum(); st["scal_sumsq"][j] += (v ** 2).sum(); st["scal_n"][j] += v.size
        for j in range(K.N_CONS):
            v = ref[1][ref[2][:, j], j]
            st["cons_sum"][j] += v.sum(); st["cons_sumsq"][j] += (v ** 2).sum(); st["cons_n"][j] += v.size
    mean = lambda s, n: np.where(n > 0, s / np.where(n > 0, n, 1), 0.0)
    means = (st["psi_sum"] / st["psi_n"], mean(st["scal_sum"], st["scal_n"]), mean(st["cons_sum"], st["cons_n"]))
    tot = {sg: sum(K.psi_residuals(s["psi"], p["psirz"], means[0])[0][sg] for s, p in zip(shots, preds))
           for sg in K.PSI_SIGNS}
    sign = min(K.PSI_SIGNS, key=tot.get)

    def total(results):
        acc = K.Accum(); acc.psi_sign = sign
        for r in results:
            acc.add(r)
        return K.finalize_machine(acc, st)
    res = [K.score_shot(s, ref, p, R, Z, mc, mf, sign, means) for s, ref, p in zip(shots, refs, preds)]
    if base is None:
        return total(res), None
    rb = [K.score_shot(s, ref, _pred(base, st_), R, Z, mc, mf, sign, means)
          for s, ref, st_ in zip(shots, refs, stems)]
    s_base = total(rb)["S"]
    return total(res), [total(rb[:i] + [res[i]] + rb[i + 1:])["S"] - s_base for i in range(len(stems))]


def _pred(out, stem):
    z = np.load(Path(out) / f"{stem}.npz")
    return {k: z[k].astype(np.float64) for k in ("psirz", "q95", "betaN")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True, help="the official starter kit directory (local_score.py, fusion_scoring/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--stems", default=str(GATE))
    ap.add_argument("--predict-one")
    ap.add_argument("--per-shot", metavar="BASE_OUT",
                    help="a scored run's --out to attribute the S difference to shots (writes <out>/per_shot.tsv)")
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("--identity-density", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    flags = ["--no-guard"] * a.no_guard + ["--identity-density"] * a.identity_density
    if a.predict_one:
        return predict(a.predict_one, out, guard=not a.no_guard, identity_density=a.identity_density)
    stems = Path(a.stems).read_text().split()
    env = dict(os.environ, **THREAD_ENV, PYTHONPATH=str(REPO))
    todo = [s for s in stems if not (out / f"{s}.npz").exists()]
    procs = []
    for s in todo:
        while sum(p.poll() is None for p, _ in procs) >= a.workers:
            procs[[p.poll() is None for p, _ in procs].index(True)][0].wait()
        fh = open(out / f"{s}.log", "w")
        procs.append((subprocess.Popen([sys.executable, __file__, "--kit", a.kit, "--out", str(out), "--predict-one", s,
                                        *flags], env=env, stdout=fh, stderr=subprocess.STDOUT), fh))
    for p, fh in procs:
        p.wait()
        fh.close()
    res, per = score(stems, out, a.kit, a.per_shot)
    print(f"DIII-D S = {res['S']:.4f}  (n={len(stems)})  R2psi {res['r2_psi']:.4f}  R2qb {res['r2_qb']:.4f}  "
          f"D_LCFS {res['dlcfs']:.4f}  consistency {res['consistency']:.4f}")
    print("  " + "  ".join(f"{k} {v:+.3f}" for k, v in res["r2_cons_each"].items() if v is not None))
    if per is not None:
        (out / "per_shot.tsv").write_text("".join(f"{s}\t{d:+.6f}\n" for s, d in zip(stems, per)))
        top = sorted(zip(per, stems), key=lambda x: -abs(x[0]))[:5]
        print(f"  per shot vs {a.per_shot}: sum {sum(per):+.4f}, |delta| > 1e-3 on {sum(abs(d) > 1e-3 for d in per)} "
              f"shots; largest " + ", ".join(f"{s} {d:+.4f}" for d, s in top))


if __name__ == "__main__":
    main()
