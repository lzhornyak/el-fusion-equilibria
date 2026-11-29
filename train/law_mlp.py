"""Validation of train/law.py's form: discovery with no functional form, and its distillation to power laws.

    python -m train.law_mlp --out DIR [--workers 4]

Writes DIR/law_mlp.json (training, distillation: variance explained, residuals, anisotropy, Z-dependence and cross
terms), DIR/metric_mlp.npz and DIR/source_mlp.npz; reuses train.law's per-shot cache (DIR/cache, same shots).  The MLPs
are not used at inference (fitted only on DIII-D, R ~ 1-2.4 m), and nothing here enters law.json.

  metric   m~(R, Z) = L L^T, L = [[e^u, 0], [v, e^w]], (u, v, w) = MLP((R - 1.3) / 1, Z / 1.5): symmetric positive
           definite and nothing else; softplus, width 16, depth 2, last layer zero (starts flat, m~ = I).  Loss: the
           vacuum residual sum_nodes C^T G_n C / t_n^2 (law.JETS Gram per node; t = trace / 2, so the residual is
           relative to the metric's size and blind to its overall scale) plus the gauge (data-weighted mean log t)^2.
           Scale: Ampere (median over frames).
  source   beta(R, Z) = MLP (same form, 2 outputs, random start) in j = sum_k beta_k(R, Z) f_k(psi_n), the f_k per frame
           on the profile basis closed on Ip (law.source_objective), under the distilled metric: inside the plasma the
           metric MLP has no data (vacuum rows only) and its extrapolated 0.3% anisotropy, amplified by psi_ZZ, is
           what a source MLP under it learns to undo.
  training L-BFGS on the fit shots; the iterate with the lowest select-shot loss is kept.
  distill  metric: s R^a by least squares on the tensor (Frobenius) over the vacuum-data nodes, weighted by data;
           source: the two-term power-law source fitted to the source MLP's per-frame currents (the MLP as teacher; the
           span of beta_k against power-law pairs and any function of R is reported too).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from elmeq import machine as M

from . import law

WIDTH, DEPTH = 16, 2
ITERS_METRIC, ITERS_SOURCE = 10000, 200
R_C, R_S, Z_S = 1.3, 1.0, 1.5


def init(n_out, rng, last):
    sizes = [2] + [WIDTH] * DEPTH + [n_out]
    return [(rng.normal(size=(m, n)) / np.sqrt(m) * (last if i == DEPTH else 1.0), np.zeros(n))
            for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:]))]


def mlp(ps, R, Z, xp=np):
    h = xp.stack([(R - R_C) / R_S, Z / Z_S], -1)
    for w, b in ps[:-1]:
        h = xp.logaddexp(0.0, h @ w + b)
    return h @ ps[-1][0] + ps[-1][1]


def metric(ps, R, Z, xp=np):
    """(mRR, mRZ, mZZ) of the metric MLP."""
    o = mlp(ps, R, Z, xp)
    eu, ew, v = xp.exp(o[..., 0]), xp.exp(o[..., 2]), o[..., 1]
    return eu * eu, v * eu, v * v + ew * ew


def metric_C(ps, R, Z):
    """(n, 5) divergence coefficients C (law.JETS order) of the metric MLP at points R, Z."""
    import jax
    import jax.numpy as jnp
    f = lambda r, z: jnp.stack(metric(ps, r, z, jnp))
    m = jax.vmap(f)(R, Z)
    dR, dZ = jax.vmap(jax.jacfwd(f, 0))(R, Z), jax.vmap(jax.jacfwd(f, 1))(R, Z)
    return jnp.stack([dR[:, 0] + dZ[:, 1], dR[:, 1] + dZ[:, 2], m[:, 0], m[:, 2], 2 * m[:, 1]], 1)


def lbfgs(loss, sel, ps, iters):
    """Minimise loss(params) from ps; keep the iterate with the lowest sel(params)."""
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    x0, unravel = ravel_pytree(jax.tree.map(jnp.asarray, ps))
    vg = jax.jit(jax.value_and_grad(lambda x: loss(unravel(x))))
    sl = jax.jit(lambda x: sel(unravel(x)))
    best, hist = [float(sl(x0)), np.asarray(x0), 0], []
    start = best[0]

    def cb(x):
        hist.append(float(sl(x)))
        if hist[-1] < best[0]:
            best[:] = [hist[-1], x.copy(), len(hist)]

    def f(x):
        v, g = vg(x)
        return float(v), np.asarray(g, float)
    minimize(f, np.asarray(x0, float), jac=True,
             method="L-BFGS-B", callback=cb, options=dict(maxiter=iters, maxfun=4 * iters, ftol=1e-15, gtol=1e-12))
    out = jax.tree.map(np.asarray, unravel(jnp.asarray(best[1])))
    return out, dict(select_loss=best[0], best_iter=best[2], iters=len(hist), select_loss_start=start)


def _vac(shots):
    G = np.sum([s["Gn"] for s in shots], 0)
    w = np.trace(G, axis1=1, axis2=2)
    nodes = np.flatnonzero(w > 0)
    return G[nodes], nodes, w[nodes] / w[nodes].sum()


def vac_loss(shots):
    """params -> relative vacuum residual + gauge, and the residual alone relative to the flat-metric Laplacian."""
    import jax.numpy as jnp
    G, nodes, wn = _vac(shots)
    Rg, Zg = law.grid_RZ()
    R, Z = jnp.asarray(Rg[nodes]), jnp.asarray(Zg[nodes])
    lap = float(np.sum(G[:, 2, 2] + G[:, 3, 3] + 2 * G[:, 2, 3]))

    def resid(ps):
        C = metric_C(ps, R, Z)
        t = (C[:, 2] + C[:, 3]) / 2
        return jnp.einsum("ni,nij,nj->n", C, G, C).sum() / lap, t

    def loss(ps):
        r, t = resid(ps)
        return r + (jnp.asarray(wn) @ jnp.log(t)) ** 2
    return loss, lambda ps: resid(ps)[0]


def distill_metric(ps, s, shots):
    """s R^a fitted to the learned metric over the vacuum-data nodes (and, for reference, the plasma nodes)."""
    _, nodes, wn = _vac(shots)
    Rg, Zg = law.grid_RZ()
    out = {}
    pl = np.flatnonzero(M.machine("d3d").pl_mask.ravel())
    for name, idx, w in (("vacuum_nodes", nodes, wn), ("plasma_nodes", pl, None)):
        R, Z = Rg[idx], Zg[idx]
        w = np.full(len(idx), 1.0 / len(idx)) if w is None else w
        mRR, mRZ, mZZ = (s * x for x in metric(ps, R, Z))

        def sc(a):
            return np.sum(w * R ** a * (mRR + mZZ)) / (2 * np.sum(w * R ** (2 * a)))

        def res(a):
            f = sc(a) * R ** a
            return np.sum(w * ((mRR - f) ** 2 + 2 * mRZ ** 2 + (mZZ - f) ** 2))
        a = minimize_scalar(res, bounds=(-3, 1), method="bounded", options=dict(xatol=1e-8)).x
        tot = np.sum(w * ((mRR - w @ mRR) ** 2 + 2 * (mRZ - w @ mRZ) ** 2 + (mZZ - w @ mZZ) ** 2))
        lt = np.log((mRR + mZZ) / 2)
        X = np.stack([np.ones_like(R), np.log(R), Z], 1)
        coef = np.linalg.lstsq(X * np.sqrt(w)[:, None], lt * np.sqrt(w), rcond=None)[0]
        Xr = np.stack([(R - R_C) ** k for k in range(7)], 1)
        rr = lt - Xr @ np.linalg.lstsq(Xr * np.sqrt(w)[:, None], lt * np.sqrt(w), rcond=None)[0]
        an = (mZZ - mRR) / (mZZ + mRR)
        cr = mRZ / np.sqrt(mRR * mZZ)
        out[name] = dict(
            a=float(a), mu0_c=float(sc(a)), variance_explained=float(1 - res(a) / tot),
            rel_rms_residual=float(np.sqrt(res(a) / np.sum(w * (mRR ** 2 + 2 * mRZ ** 2 + mZZ ** 2)))),
            anisotropy_mean=float(w @ an), anisotropy_rms=float(np.sqrt(w @ an ** 2)),
            cross_rms=float(np.sqrt(w @ cr ** 2)), cross_max=float(np.abs(cr).max()),
            logtrace_vs_logR_Z=dict(a=float(coef[1]), b_per_m=float(coef[2])),
            z_share_of_logtrace_variance=float((w @ rr ** 2) / (w @ (lt - w @ lt) ** 2)),
            R_range=[float(R.min()), float(R.max())], Z_range=[float(Z.min()), float(Z.max())])
    return out


def _beta(ps, sd, xp=np):
    return mlp(ps, xp.asarray(sd["R"]), xp.asarray(sd["Z"]), xp)


def distill_source(ps, shots, sd):
    """(p1, p2) of the two-term power-law source fitted to the source MLP's per-frame currents (the MLP as teacher),
    plus how much of span{beta_k} over the plasma-data nodes the best power-law pair and any function of R explain."""
    beta = _beta(ps, sd)
    t = dict(sd, j=np.asarray(law.source_objective(sd, fitted=True)(beta)))
    ot, w1 = law.source_objective(t), np.ones(len(sd["Ip"]))
    p = law.fit_power_source(t, ot)
    Rg, Zg = law.grid_RZ()
    cnt = np.zeros(len(Rg))
    for s in shots:
        for rows, _, _ in s["src"]:
            cnt[rows] += 1
    idx = np.flatnonzero(cnt)
    w, R, Z = cnt[idx] / cnt.sum(), Rg[idx], Zg[idx]
    B = mlp(ps, R, Z)
    B = B / np.sqrt(w @ B ** 2)
    tot = np.sum(w[:, None] * (B - w @ B) ** 2)

    def ve(X):
        sw = np.sqrt(w)[:, None]
        A = np.linalg.lstsq(X * sw, B * sw, rcond=None)[0]
        return float(1 - np.sum(w[:, None] * (B - X @ A) ** 2) / tot)
    pw = lambda p: np.stack([R ** p[0], R ** p[1]], 1)
    p_span = minimize(lambda p: -ve(pw(p)), [1.0, -1.0], method="Nelder-Mead",
                      options=dict(xatol=1e-6, fatol=1e-16)).x
    return p, dict(
        p1=float(p[0]), p2=float(p[1]),
        teacher_variance_explained=float(1 - np.exp(ot(law.power_beta(t, p), w1))),
        teacher_variance_explained_gs_exponents=float(1 - np.exp(ot(law.power_beta(t, (1.0, -1.0)), w1))),
        span_best_p=[float(x) for x in p_span], span_variance_explained=ve(pw(p_span)),
        span_variance_explained_distilled=ve(pw(p)), span_variance_explained_gs_exponents=ve(pw((1.0, -1.0))),
        span_variance_explained_any_function_of_R=ve(np.stack([(R - R_C) ** k for k in range(9)], 1)),
        R_range=[float(R.min()), float(R.max())])


def save(path, ps, **meta):
    flat = {f"{k}{i}": np.asarray(x) for i, (w, b) in enumerate(ps) for k, x in (("w", w), ("b", b))}
    np.savez(path, n_layers=len(ps), R_C=R_C, R_S=R_S, Z_S=Z_S, **flat, **meta)


def discover_distill(fit, sel, out):
    import jax.numpy as jnp
    rng = np.random.default_rng(0)
    loss, resid = vac_loss(fit)
    sel_loss, sel_resid = vac_loss(sel)
    ps_m, tm = lbfgs(loss, sel_loss, init(3, rng, 0.0), ITERS_METRIC)
    Rg, Zg = law.grid_RZ()
    C1 = np.asarray(metric_C(ps_m, jnp.asarray(Rg), jnp.asarray(Zg)))
    s = float(np.median(law.ampere_s(fit, C1)))
    save(out / "metric_mlp.npz", ps_m, scale=s, kind="L L^T, L=[[e^u,0],[v,e^w]]; m~ = scale * metric (mu0 m, 1/m)")
    dm = distill_metric(ps_m, s, fit)
    a, mu0_c = dm["vacuum_nodes"]["a"], dm["vacuum_nodes"]["mu0_c"]
    sd, sv = law.source_data(fit, law.power_C(a, mu0_c)), law.source_data(sel, law.power_C(a, mu0_c))
    of, ov = law.source_objective(sd), law.source_objective(sv)
    wf, wv = np.ones(len(sd["Ip"])), np.ones(len(sv["Ip"]))
    ps_s, ts = lbfgs(lambda ps: of(_beta(ps, sd, jnp), wf), lambda ps: ov(_beta(ps, sv, jnp), wv), init(2, rng, 1.0),
                     ITERS_SOURCE)
    save(out / "source_mlp.npz", ps_s, kind="beta_k(R, Z), j = sum_k beta_k f_k(psi_n)")
    p, ds = distill_source(ps_s, fit, sd)
    return dict(
        law=dict(a=a, c=mu0_c / M.MU0, mu0_c=mu0_c, p1=float(p[0]), p2=float(p[1])),
        metric=dict(train=tm, vacuum_rel_ss_fit=float(resid(ps_m)), vacuum_rel_ss_select=float(sel_resid(ps_m)),
                    ampere_mu0_scale=s, distill=dm),
        source=dict(train=ts, distill=ds,
                    select_obj_mlp=float(ov(_beta(ps_s, sv), wv)),
                    select_obj_distilled=float(ov(law.power_beta(sv, p), wv)),
                    select_obj_gs_exponents=float(ov(law.power_beta(sv, (1.0, -1.0)), wv))))


def validate(out, workers=4):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rep = discover_distill(*law.shots(out, workers), out)
    (out / "law_mlp.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    validate(a.out, a.workers)
