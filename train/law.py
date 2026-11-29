"""Build artifacts/law/law.json: the equilibrium law estimated from DIII-D EFIT maps, read as black-box data.

    W[psi] = int 1/2 m |grad psi|^2 dR dZ - int psi j dR dZ        (axisymmetric, local; m and j unknown)

  form      an isotropic, Z-independent metric c R^a and a source of two power-law terms R^p1 f1 + R^p2 f2 -- the
            form `python -m train.law_mlp` distils from MLPs with no functional form (a validation command, not a
            step of `python -m train`).
  estimate  that form fitted directly: a by least squares on the vacuum rows, c by Ampere, (p1, p2) by Nelder-Mead
            through the source fit; bootstrap CIs over shots; isotropy and Z-independence re-tested as extra terms.
            Grad-Shafranov is a = -1, c = 1/mu0, (p1, p2) = (1, -1).
  ship      DIR/law.json = the estimated {"a", "c", "p1", "p2"} (c in SI units), exactly the file elmeq reads as
            artifacts/law/law.json (machine.law_constants; compiled by `python -m elmeq.law`).

Data: total-flux EFIT maps on the native 65 x 65 grid, central differences (the maps' own stencil), so the coils
(outside every row used) need no Green's function.  Rows: vacuum = inside the wall eroded 2 cells, outside the EFIT
LCFS dilated 1 cell (j = 0); Ampere = the LCFS dilated 3 cells within the wall (net source = measured Ip; median over
frames, since ramp-up frames read low: the measured Ip lags the maps); plasma = plasma region within the LCFS
dilated 1 cell, psi_n < 1.05 (psi_n from gs.flux_bounds, the inference rule).  Metric units: m~ = mu0 m (1/m; GS
m~ = I / R), so the implied current is j = -div(m~ grad psi) / mu0.  Shots: fit_shots(N_SHOTS) to fit; select_shots()
for the held-out checks.

    python -m train.law --out DIR [--workers 4]

Writes DIR/law.json and DIR/law_fit.json (the estimates with CIs, diagnostics); per-shot reads cached in DIR/cache.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.optimize import minimize
from skimage.draw import polygon

from elmeq import gs
from elmeq import machine as M
from elmeq import profiles as P

from . import common, splits

N_SHOTS, BOOT = 96, 20
STRIDE = 9
WALL_ERODE, LCFS_DIL, AMP_DIL = 2, 1, 3
B_METRIC = 1000
JETS = ("psi_R", "psi_Z", "psi_RR", "psi_ZZ", "psi_RZ")


def jets(psi, g):
    """(5, nZ, nR) central differences, NaN on the border."""
    hR, hZ = g.hR, g.hZ
    J = np.full((5,) + psi.shape, np.nan)
    c = psi[1:-1, 1:-1]
    J[0, 1:-1, 1:-1] = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2 * hR)
    J[1, 1:-1, 1:-1] = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2 * hZ)
    J[2, 1:-1, 1:-1] = (psi[1:-1, 2:] - 2 * c + psi[1:-1, :-2]) / hR ** 2
    J[3, 1:-1, 1:-1] = (psi[2:, 1:-1] - 2 * c + psi[:-2, 1:-1]) / hZ ** 2
    J[4, 1:-1, 1:-1] = (psi[2:, 2:] - psi[2:, :-2] - psi[:-2, 2:] + psi[:-2, :-2]) / (4 * hR * hZ)
    return J


def _shot(stem):
    """One training shot -> vacuum Gram per node (each frame weighted to unit sum (psi_R / R)^2), Ampere jet sums per
    frame, plasma rows per frame (node index, jets, psi_n), measured Ip."""
    g = M.machine("d3d")
    R, Z, hR, hZ = g.R, g.Z, g.hR, g.hZ
    Rf = np.meshgrid(R, Z)[0].ravel()
    wall = np.asarray(g.wall_mask, bool)
    inwall = binary_erosion(wall, iterations=WALL_ERODE)
    d, maps, r = common.truth(stem, ["efit_lcfs_n", "efit_lcfs_r", "efit_lcfs_z"])
    ip = d["Ip"]
    Gn = np.zeros((Rf.size, 5, 5))
    Q, src, Ip = [], [], []
    for k in common.frames(d, STRIDE):
        psi = maps[k]
        n = int(r["efit_lcfs_n"][k]) if np.isfinite(r["efit_lcfs_n"][k]) else 0
        if not np.isfinite(psi).all() or n < 3:
            continue
        lcfs = np.zeros(g.shape, bool)
        rr, cc = polygon((np.asarray(r["efit_lcfs_z"][k], float)[:n] - Z[0]) / hZ,
                         (np.asarray(r["efit_lcfs_r"][k], float)[:n] - R[0]) / hR, shape=g.shape)
        lcfs[rr, cc] = True
        ab = gs.flux_bounds(psi, g)
        if not ab[0] > ab[1]:
            continue
        J = jets(psi, g).reshape(5, -1).T
        vac = (inwall & ~binary_dilation(lcfs, iterations=LCFS_DIL)).ravel()
        Jv = J[vac]
        Gn[vac] += Jv[:, :, None] * Jv[:, None, :] / np.sum((Jv[:, 0] / Rf[vac]) ** 2)
        amp = (binary_dilation(lcfs, iterations=AMP_DIL) & wall).ravel()
        Q.append(np.where(amp[:, None], J, 0.0).astype(np.float32))
        xn = ((psi - ab[0]) / (ab[1] - ab[0])).ravel()
        rows = np.flatnonzero((np.asarray(g.pl_mask, bool) & binary_dilation(lcfs, iterations=LCFS_DIL)).ravel()
                              & (xn < 1.05))
        src.append((rows, J[rows], xn[rows]))
        Ip.append(float(ip[k]))
    return dict(Gn=Gn, Q=np.asarray(Q, np.float32).reshape(-1, Rf.size, 5), src=src, Ip=np.asarray(Ip))


def collect(stems, cache, workers):
    common.per_shot(_shot, stems, cache, workers)
    return [s for s in (common.cached(cache, st) for st in stems) if len(s["Ip"])]


def grid_RZ():
    g = M.machine("d3d")
    return tuple(a.ravel() for a in np.meshgrid(g.R, g.Z))


def power_C(a, s=1.0):
    """C of the isotropic metric m~ = s R^a on the grid nodes."""
    R = grid_RZ()[0]
    return s * np.stack([a * R ** (a - 1), 0 * R, R ** a, R ** a, 0 * R], 1)


def ampere_s(shots, C):
    """Per-frame scale s of the metric with divergence coefficients C: mu0 Ip / (-sum_S C . J dA)."""
    g = M.machine("d3d")
    return np.concatenate([M.MU0 * s["Ip"] / (-(s["Q"].reshape(len(s["Ip"]), -1) @ C.ravel()) * g.hR * g.hZ)
                           for s in shots])


def direct_gram(Gn):
    """Per-node Gram of J -> the 4 x 4 Gram of [psi_RR, psi_ZZ, psi_R / R, psi_Z]."""
    T = np.zeros((len(Gn), 4, 5))
    T[:, 0, 2] = T[:, 1, 3] = T[:, 3, 1] = 1.0
    T[:, 2, 0] = 1.0 / grid_RZ()[0]
    return np.einsum("nij,njk,nlk->il", T, Gn, T)


def _ls(G, y, x):
    """Least squares -y = sum c_i x_i from a Gram matrix; (coefficients, relative SS)."""
    A, b = G[np.ix_(x, x)], G[np.ix_(x, y)].sum(1)
    yy = G[np.ix_(y, y)].sum()
    sol = -np.linalg.solve(A, b)
    return sol, float((yy + 2 * sol @ b + sol @ A @ sol) / yy)


def metric_fits(G):
    """Isotropic psi_RR + psi_ZZ + a psi_R / R = 0; anisotropic (kappa psi_ZZ); height (+ b psi_Z, m ~ e^(bZ) R^a)."""
    (a,), ss = _ls(G, [0, 1], [2])
    (ka, aa), ss_k = _ls(G, [0], [1, 2])
    (ab, bb), ss_b = _ls(G, [0, 1], [2, 3])
    ss_gs = float(np.array([1, 1, -1, 0]) @ G @ np.array([1, 1, -1, 0]) / G[np.ix_([0, 1], [0, 1])].sum())
    return dict(a=a, kappa=ka, a_kappa=aa, b=bb, a_b=ab, ss=ss, ss_kappa=ss_k, ss_b=ss_b, ss_gs=ss_gs)


def source_data(shots, C):
    """Padded per-frame plasma rows under the metric C: R, Z, j [A/m^2], basis columns at psi_n, mask, Ip, shot."""
    Rg, Zg = grid_RZ()
    prof = P.make_profiles(P.SOLVE_EPS)
    fr = [(si, ip, rows, Jr, xn) for si, s in enumerate(shots) for ip, (rows, Jr, xn) in zip(s["Ip"], s["src"])]
    n = max(len(f[2]) for f in fr)
    out = dict(R=np.ones((len(fr), n)), Z=np.zeros((len(fr), n)), j=np.zeros((len(fr), n)),
               BB=np.zeros((len(fr), n, prof.b.shape[1])), mask=np.zeros((len(fr), n)),
               Ip=np.array([f[1] for f in fr]), shot=np.array([f[0] for f in fr]))
    for i, (_, _, rows, Jr, xn) in enumerate(fr):
        m = len(rows)
        out["R"][i, :m], out["Z"][i, :m] = Rg[rows], Zg[rows]
        out["j"][i, :m] = -np.einsum("nk,nk->n", Jr, C[rows]) / M.MU0
        out["BB"][i, :m] = P._cols(prof, prof.b, np.clip(xn, 0, P.XMAX - 1e-9))
        out["mask"][i, :m] = 1.0
    return out


def source_objective(sd, fitted=False):
    """jitted (beta (frames, rows, K), frame weights) -> weighted mean over frames of log(relative residual^2) of the
    per-frame source fit sum_k beta_k f_k(psi_n), f_k on the profile basis, closed on Ip.
    fitted: instead, jitted beta -> the fitted current j (frames, rows)."""
    import jax
    import jax.numpy as jnp
    dA = M.machine("d3d").hR * M.machine("d3d").hZ
    BB, j, mask, Ip = (jnp.asarray(sd[k]) for k in ("BB", "j", "mask", "Ip"))

    def frame(beta, BB, j, mask, ip):
        b = beta / jnp.sqrt(jnp.sum(beta ** 2 * mask[:, None], 0) / jnp.sum(mask))
        H = (b[:, :, None] * BB[:, None, :]).reshape(len(j), -1) * (dA * mask)[:, None]
        y = j * dA * mask
        HtH = H.T @ H
        n = len(HtH)
        K = jnp.block([[HtH + 1e-6 * jnp.trace(HtH) / n * jnp.eye(n), H.sum(0)[:, None]],
                       [H.sum(0)[None, :], jnp.zeros((1, 1))]])
        th = jnp.linalg.solve(K, jnp.concatenate([H.T @ y, ip[None]]))[:n]
        return jnp.log(jnp.sum((y - H @ th) ** 2) / jnp.sum(y ** 2)), H @ th / dA

    if fitted:
        return jax.jit(lambda beta: jax.vmap(frame)(beta, BB, j, mask, Ip)[1])

    @jax.jit
    def obj(beta, w):
        return jnp.sum(w * jax.vmap(frame)(beta, BB, j, mask, Ip)[0]) / jnp.sum(w)
    return obj


def power_beta(sd, p):
    return np.stack([sd["R"] ** p[0], sd["R"] ** p[1]], -1)


def fit_power_source(sd, obj, w=None, p0=(1.0, -1.0)):
    w = np.ones(len(sd["Ip"])) if w is None else w
    return minimize(lambda p: float(obj(power_beta(sd, p), w)), list(p0), method="Nelder-Mead",
                    options=dict(xatol=1e-4, fatol=1e-12)).x


def _ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def direct(fit, sel, boot, rng):
    """The power-law law fitted directly (no MLP), with bootstrap CIs over shots."""
    Gs = np.array([direct_gram(s["Gn"]) for s in fit])
    mf = metric_fits(Gs.sum(0))
    a = mf["a"]
    s = float(np.median(ampere_s(fit, power_C(a))))
    bt = []
    for _ in range(B_METRIC):
        pick = rng.choice(len(fit), len(fit))
        m = metric_fits(Gs[pick].sum(0))
        bt.append([m["a"], m["kappa"], m["b"], np.median(ampere_s([fit[i] for i in pick], power_C(m["a"])))])
    bt = np.array(bt)
    a_shot = np.array([metric_fits(G)["a"] for G in Gs])
    sel_mf = metric_fits(np.sum([direct_gram(x["Gn"]) for x in sel], 0))
    sd = source_data(fit, power_C(a, s))
    obj = source_objective(sd)
    p = fit_power_source(sd, obj)
    pb = []
    for _ in range(boot):
        w = np.bincount(rng.choice(len(fit), len(fit)), minlength=len(fit))[sd["shot"]].astype(float)
        pb.append(fit_power_source(sd, obj, w, p0=p))
    pb = np.array(pb).reshape(-1, 2)
    sv = source_data(sel, power_C(a, s))
    ov, w1 = source_objective(sv), np.ones(len(sv["Ip"]))
    sg = source_data(sel, power_C(-1.0))
    og = source_objective(sg)
    return dict(
        a=float(a), c=s / M.MU0, mu0_c=s, p1=float(p[0]), p2=float(p[1]),
        a_ci=_ci(bt[:, 0]), mu0_c_ci=_ci(bt[:, 3]), p1_ci=_ci(pb[:, 0]) if boot else None,
        p2_ci=_ci(pb[:, 1]) if boot else None, n_boot_metric=B_METRIC, n_boot_source=boot,
        vacuum=dict(rel_ss_fitted=mf["ss"], rel_ss_gs=mf["ss_gs"], rel_ss_laplace=1.0,
                    a_per_shot_median=float(np.median(a_shot)),
                    a_per_shot_iqr=[float(np.percentile(a_shot, 25)), float(np.percentile(a_shot, 75))]),
        anisotropy=dict(kappa=mf["kappa"], kappa_ci=_ci(bt[:, 1]), a=mf["a_kappa"], rel_ss=mf["ss_kappa"]),
        height=dict(b_per_m=mf["b"], b_ci=_ci(bt[:, 2]), a=mf["a_b"], rel_ss=mf["ss_b"]),
        heldout=dict(a=sel_mf["a"], kappa=sel_mf["kappa"], b_per_m=sel_mf["b"],
                     mu0_c=float(np.median(ampere_s(sel, power_C(sel_mf["a"])))),
                     source_obj_fitted=float(ov(power_beta(sv, p), w1)),
                     source_obj_gs_exponents=float(ov(power_beta(sv, (1.0, -1.0)), w1)),
                     source_obj_exact_gs=float(og(power_beta(sg, (1.0, -1.0)), w1))))


def shots(out, workers):
    """(fit, select) per-shot reads, cached in out/cache."""
    return (collect(splits.fit_shots(N_SHOTS), Path(out) / "cache", workers),
            collect(splits.select_shots(), Path(out) / "cache", workers))


def build(out, workers=4):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fit, sel = shots(out, workers)
    est = direct(fit, sel, BOOT, np.random.default_rng(0))
    law = {k: est[k] for k in ("a", "c", "p1", "p2")}
    rep = dict(law=law, gs=dict(a=-1.0, c=1.0 / M.MU0, p1=1.0, p2=-1.0), n_shots=len(fit), n_select=len(sel),
               n_frames=int(sum(len(s["Ip"]) for s in fit)), estimate=est)
    (out / "law.json").write_text(json.dumps(law, indent=1) + "\n")
    (out / "law_fit.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1), flush=True)
    return law


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    build(a.out, a.workers)
