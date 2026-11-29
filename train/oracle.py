"""Oracle profile shapes: a DIII-D training truth map -> the source theta that reproduces its current.

The truth map's own current is read off it with the 5-point Grad-Shafranov operator on the 65 x 65 grid (the
discretisation EFIT solves) and projected, one least squares per frame, onto elmeq's source design
(profiles.plasma_design: the mollified basis at the learned source exponents, psi_n from gs.flux_bounds on the truth
map). The FF' block alone is ridged. The shape is theta over the current it carries, so
theta = shape * Ip is what the solve receives (predict.Shot.solve).

    python -m train.oracle --out <dir> [--shots 3] [--frames 6]

validates (no artifact): select shots' frames solved through the law pinned at the truth axis, with the oracle shapes
(solve basis) vs the profile head and fleet mean (ELMEQ_ARTIFACTS), R^2 of psi against truth on the plasma domain.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from elmeq import gs
from elmeq import machine as M
from elmeq import profiles as P

from . import common, splits

LAM_FF = 1e-3


def implied_current(psi, geom):
    """Nodal current [A] of a flux map: -Delta* psi / (mu0 R) dA, 5-point stencil, zero on the border."""
    R = np.meshgrid(geom.R, geom.Z)[0][1:-1, 1:-1]
    hR, hZ = geom.hR, geom.hZ
    c = psi[1:-1, 1:-1]
    ds = ((psi[1:-1, 2:] - 2 * c + psi[1:-1, :-2]) / hR ** 2 - (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2 * hR * R)
          + (psi[2:, 1:-1] - 2 * c + psi[:-2, 1:-1]) / hZ ** 2)
    out = np.zeros(geom.shape)
    out[1:-1, 1:-1] = -ds / (M.MU0 * R) * hR * hZ
    return out


def fit_theta(prof, psi, geom, lam_ff=LAM_FF):
    """Oracle theta of one truth map in `prof`'s basis -> (theta, current it carries [A], relative misfit)."""
    dA = geom.hR * geom.hZ
    A = P.plasma_design(prof, psi, geom, gs.flux_bounds(psi, geom))
    y = implied_current(psi, geom)[geom.pl_mask] / dA
    Mp = prof.n_basis
    W = np.zeros((2 * Mp, 2 * Mp))
    W[Mp:, Mp:] = lam_ff * np.linalg.norm(A[:, Mp:], axis=0).mean() ** 2 * np.eye(Mp)
    th = np.linalg.solve(A.T @ A + W, A.T @ y)
    return th, float((A @ th).sum() * dA), float(np.linalg.norm(A @ th - y) / max(np.linalg.norm(y), 1e-30))


def shapes(prof, psi, ks, geom):
    """Oracle shapes (theta / current) at frames ks -> (kept frames, shapes (n, 2M), misfits)."""
    keep, out, rel = [], [], []
    for k in ks:
        th, tot, r = fit_theta(prof, psi[k], geom)
        if np.isfinite(th).all() and np.isfinite(tot) and abs(tot) >= 1e3:
            keep.append(int(k)); out.append(th / tot); rel.append(r)
    return np.array(keep, int), np.array(out).reshape(len(keep), -1), np.array(rel)


def theta_to_fn(prof, theta):
    """theta (n, 2M) in `prof`'s basis -> shape-function values on profiles.GRID (n, 24): the inverse of
    profiles.fn_to_theta, the profile head's targets."""
    B = P._bsub(prof); Mp = prof.n_basis
    th = np.atleast_2d(theta)
    return np.concatenate([th[:, :Mp] @ B.T, th[:, Mp:] @ B.T], 1)


def solve_frame(mo, d, k, shape, ax):
    """Frame k solved through the law with theta = shape * Ip, pinned at `ax`, no prescription; the emitted map
    (predict's EMIT_CTRL of the control field kept) or None if it fails the guard or predict's TOL_ACCEPT."""
    from elmeq import predict
    Ip = float(d["Ip"][k])
    I = np.asarray(d["I"][k], float)
    G, st = gs.fixed_point(mo.ops, mo.prof, shape * max(Ip, 1.0), I, Ip, axis_target=tuple(ax))
    z, hist = gs.anderson(G, gs.seed_blob(mo.ops, I, Ip))
    psi = mo.ops.embed(z, st["edge"]) + predict.EMIT_CTRL * st["ctrl"]
    ok = gs.guard(psi, mo.geom) and hist[-1] <= predict.TOL_ACCEPT
    return psi if ok else None


def r2(p, t, m):
    return float(1 - ((p - t)[m] ** 2).sum() / ((t[m] - t[m].mean()) ** 2).sum())


def validate(out, shots=3, frames_per_shot=6):
    """The validation report out/oracle_validation.json on the first `shots` select shots."""
    stems, n_frames = splits.select_shots()[:shots], frames_per_shot
    from elmeq import position, predict
    mo = predict.Models("d3d")
    geom = mo.geom
    dom = gs.domain_mask(geom)
    prof = P.make_profiles(P.SOLVE_EPS)
    rows = []
    for stem in stems:
        d, psi, r = common.truth(stem, ["efit_r_axis", "efit_z_axis"])
        ax = np.stack([np.asarray(r["efit_r_axis"], float), np.asarray(r["efit_z_axis"], float)], 1)
        ks = common.frames(d)
        ks = ks[np.linspace(0, len(ks) - 1, min(n_frames, len(ks))).astype(int)]
        head = mo.head.predict_shot(d, position.prepass(predict.Shot(d, mo), position.axis_target(d, geom)[:, 0]))
        for k in ks:
            orc = shapes(prof, psi, [k], geom)[1]
            arms = dict(oracle=orc[0]) if len(orc) else {}
            arms.update(profile_head=head[k], fleet_mean=mo.mean)
            rec = dict(stem=stem, k=int(k))
            for nm, sh in arms.items():
                p = solve_frame(mo, d, k, sh, ax[k])
                rec[nm] = np.nan if p is None else r2(p, psi[k], dom)
            rows.append(rec)
            print(json.dumps(rec), flush=True)
    keys = [k for k in rows[0] if k not in ("stem", "k")]
    summ = {k: dict(median=float(np.nanmedian([r[k] for r in rows])), mean=float(np.nanmean([r[k] for r in rows])),
                    failed=int(np.sum(np.isnan([r[k] for r in rows])))) for k in keys}
    print(json.dumps(summ, indent=1))
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "oracle_validation.json").write_text(json.dumps(dict(rows=rows, summary=summ), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shots", type=int, default=3, help="first n select shots")
    ap.add_argument("--frames", type=int, default=6, help="frames per shot, evenly spread above the Ip cut")
    a = ap.parse_args()
    validate(a.out, a.shots, a.frames)
