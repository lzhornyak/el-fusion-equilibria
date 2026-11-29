"""Build artifacts/models/resistivity.json: the resistivity multiplier of the current diffusion
(elmeq/diffusion.py), fitted through the inference code itself.

    python -m train.resistivity --out <dir> [--workers 6]

The multiplier is softplus(theta . (rho, ln(Te/Te0), log10 nu*, eps, ln q) + b), conductance-normalised
(diffusion._eta); log10 nu* and eps stay masked to 0, so 4 numbers are fitted.  Z_eff 1.5, ln Lambda 17 and T_sep 0.2
are declared constants, not fitted (Z_eff and T_sep inside the tie band of a DIII-D grid, Z_eff in {1, 1.5, 2, 3},
T_sep in {0.1, 0.2, 0.3}); the Sauter resistivity and Redl bootstrap formulas have no fitted coefficient; the grid /
step (elm_nr 96, dt_cadence 4) are the inference values.

Inputs: DIII-D training shots under $ELMEQ_DATA (train/splits: fit_shots(200, 0) to fit, select_shots() reported);
their EFIT maps are the only labels read.  Steps, all in <dir>:
  1. cache/  per shot, the pipeline up to the diffusion (position.prepass, then diffusion.prepass_inputs on
             its maps) and the truth: the enclosed toroidal current I(psi_n) = oint B_p dl / mu0 on the EFIT map's
             surfaces at XL, over its value at psi_n 0.95.  Loss frames: above the Ip cut (train.common), truth
             finite, Thomson on the own-map surfaces finite, after breakdown.
  2.         per frame e^2 = mean over XL of the squared error of the diffusion's enclosed current as the solve
             receives it (predict: clipped to [0, 1], made monotone), over its value at 0.95; the loss is the
             frame mean of log(1 + e^2 / DELTA^2), bounded so that the few marches that go unstable (enclosed
             current far below zero on some shots for some theta, theta = 0 included) cannot dominate it.  Those jumps
             also make it non-smooth, so the fit is derivative-free: Nelder-Mead from the best of 48 Sobol points
             in |w| <= 1, |b| <= 2 with the ln q weight <= 0 (resistivity higher at low q, which damps current
             peaking).  evals.jsonl memoises every loss evaluation (a rerun resumes).  The Nelder-Mead optimum ships.
Outputs: the JSON (the fields inference reads) and fit_summary.json (fit / select losses of theta = 0 and the refit).
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from elmeq import diffusion, gs, position
from elmeq import machine as M
from elmeq import predict as P
from elmeq.profiles import XL
from train import common, splits

import jax
import jax.numpy as jnp

NAME = "resistivity.json"
N_FIT = 200
N_START, MAXFEV = 48, 40
ACTIVE = np.array([0, 1, 4, 5])
FIXED = dict(ZEFF=1.5, LNL=17.0, T_SEP=0.2, elm_nr=96, dt_cadence=4)
DELTA = 0.05


def model_of(p):
    th = np.zeros(6)
    th[ACTIVE] = p
    return dict(theta=[float(v) for v in th], **FIXED)


def _truth(d, maps, geom):
    """(nf, len(XL)) EFIT enclosed current over its value at XL[-1]; NaN rows off the Ip cut or degenerate."""
    out = np.full((len(maps), len(XL)), np.nan)
    for k in common.frames(d):
        if not np.isfinite(maps[k]).all():
            continue
        try:
            S = diffusion.surf_stats(maps[k], geom, gs.flux_bounds(maps[k], geom), XL)
        except Exception:
            continue
        Ienc = S["gradpsi2_R2"] * S["Vp"] / (2 * np.pi * M.MU0)
        out[k] = Ienc / Ienc[-1]
    return out


def _cache_task(stem):
    """One shot's march inputs A, truth and loss-frame mask; None if it has no loss frame."""
    d, maps, _ = common.truth(stem)
    mo = P.Models("d3d")
    pp = position.prepass(P.Shot(d, mo), position.axis_target(d, mo.geom)[:, 0])
    got = diffusion.prepass_inputs(d, mo.geom, *pp, model_of(np.zeros(4))) if pp else None
    rec = None
    if got is not None and got[0] is not None:
        A, surf = got[0], got[1]
        tgt, Te, ne = _truth(d, maps, mo.geom), surf["Te"], surf["ne"]
        ok = (np.isfinite(tgt).all(1) & np.isfinite(Te).all(1) & np.isfinite(ne).all(1)
              & (np.nanmin(np.where(np.isfinite(Te), Te, 0), 1) > 0) & (surf["t"] / 1e3 > A["tg"][0]))
        rec = dict(A=A, tgt=tgt, ok=ok) if ok.any() else None
    return rec


def enclosed(Irec, Gn, NR):
    """diffusion._profile_readout's enclosed current I(psi_n) / Ip on XL as predict hands it to the solve (clipped to
    [0, 1], monotone), over its value at XL[-1]."""
    pr = M.MU0 * Irec[:, 1:] / jnp.maximum(Gn[:, 1:], 1e-12)
    pr = jnp.concatenate([pr[:, :1], pr], 1)
    psi = jnp.concatenate([jnp.zeros((len(pr), 1)), jnp.cumsum(0.5 * (pr[:, 1:] + pr[:, :-1]) / NR, 1)], 1)
    E = jax.vmap(lambda x, I: jnp.interp(jnp.asarray(XL), x, I))(0.995 * psi / psi[:, -1:], Irec) / Irec[:, -1:]
    E = jax.lax.cummax(jnp.clip(E, 0.0, 1.0), axis=1)
    return E / jnp.maximum(E[:, -1:], 1e-3)


_RUN: dict = {}


def _frame_mse(NR, dt):
    """jitted per-frame mean squared error (p, *inputs) -> (n_pad,): diffusion._runner's march with theta traced (one
    compile for all theta), recorded frames padded to a multiple of 128 so that shots share compiles."""
    if (NR, dt) not in _RUN:
        base = model_of(np.zeros(4))
        L = lambda q, qt, qx, c: 0.5 * M.MU0 * jnp.exp(-c[1]) / c[0] * qt ** 2
        Qf = lambda qx, qxt, c: -jnp.exp(c[2] - c[3]) / c[0] * (qxt - c[4])
        with jax.ensure_compile_time_eval():
            ig = diffusion.Integrator(diffusion.Axis(0.0, 1.0, NR + 1), L, dt=dt, dissipation_flux=Qf)
        rn = jnp.asarray(np.linspace(0, 1, NR + 1))

        def mse(p, st, xs, n, sc, rec, Gn, tgt):
            model = dict(base, theta=jnp.zeros(6).at[ACTIVE].set(p))

            def body(c):
                k, st, I = c
                x = jax.tree_util.tree_map(lambda a: a[k], xs)
                eta = diffusion._eta(x, st.qt * sc, model, rn)
                jni = diffusion._jbs(x, st.qt * sc, model, rn) / sc
                coef = jnp.stack([rn, jnp.log(x["gr"]), jnp.log(eta), jnp.log(x["hr"]), jni], 1)
                new = ig.step(st, coef=coef, bc_values=x["bcv"])
                return k + 1, new, I.at[k + 1].set(new.qt)
            I = jnp.zeros((diffusion.N_MAX + 1, NR + 1)).at[0].set(st.qt)
            I = jax.lax.while_loop(lambda c: c[0] < n, body, (0, st, I))[2]
            return jnp.mean((enclosed(I[rec] * sc, Gn, NR) - tgt) ** 2, 1)
        _RUN[(NR, dt)] = jax.jit(mse)
    return _RUN[(NR, dt)]


_SHOTS: dict = {}


def _mse_task(args):
    """Per-frame mean squared errors of one cached shot at active parameters p."""
    cache, stem, p = args
    if stem not in _SHOTS:
        _SHOTS[stem] = common.cached(cache, stem)
    rec = _SHOTS[stem]
    if rec is None:
        return np.zeros(0)
    A, NR = rec["A"], FIXED["elm_nr"]
    st, xs, nt, sc, _, dt = diffusion.march_inputs(A, model_of(np.zeros(4)) | dict(NR=NR))
    ok = np.flatnonzero(rec["ok"])
    pad = lambda a: jnp.asarray(np.pad(np.asarray(a)[ok], [(0, -len(ok) % 128)] + [(0, 0)] * (np.ndim(a) - 1),
                                       mode="edge"))
    f = _frame_mse(NR, float(dt))
    return np.asarray(f(jnp.asarray(p, float), st, xs, jnp.asarray(nt - 1), jnp.asarray(sc),
                        pad(A["rec"]), pad(A["Gn"]), pad(rec["tgt"])))[:len(ok)]


class Loss:
    """Robust frame-mean loss over `stems` (and the plain frame-mean squared error), memoised in a JSON-lines file."""

    def __init__(self, pool, cache, stems, path, tag):
        self.pool, self.cache, self.stems, self.path, self.tag = pool, str(cache), stems, path, tag
        self.memo = {}
        for line in (path.read_text().splitlines() if path.exists() else []):
            e = json.loads(line)
            if e["set"] == tag:
                self.memo[tuple(e["p"])] = (e["loss"], e["mse"])

    def full(self, p):
        key = tuple(round(float(v), 10) for v in p)
        if key not in self.memo:
            e2 = np.concatenate(self.pool.map(_mse_task, [(self.cache, s, key) for s in self.stems]))
            self.memo[key] = (float(np.mean(np.log1p(e2 / DELTA ** 2))), float(np.mean(e2)))
            with open(self.path, "a") as f:
                f.write(json.dumps(dict(set=self.tag, p=key, loss=self.memo[key][0], mse=self.memo[key][1])) + "\n")
            print(f"{self.tag} p {np.round(key, 4)} loss {self.memo[key][0]:.5f} mse {self.memo[key][1]:.3e}",
                  flush=True)
        return self.memo[key]

    def __call__(self, p):
        return self.full(p)[0]


def fit(loss):
    """Nelder-Mead from the best of N_START Sobol points."""
    from scipy.optimize import minimize
    from scipy.stats import qmc
    lo, hi = np.array([-1.0, -1.0, -1.0, -2.0]), np.array([1.0, 1.0, 0.0, 2.0])
    p0 = min(lo + (hi - lo) * qmc.Sobol(4, seed=0).random(N_START), key=loss)
    simplex = p0 + np.vstack([np.zeros(4), 0.2 * np.eye(4)])
    return p0, minimize(loss, p0, method="Nelder-Mead", options=dict(maxfev=MAXFEV, initial_simplex=simplex)).x


def build(out, workers=6):
    out = Path(out)
    cache = out / "cache"
    fit_stems, sel_stems = splits.fit_shots(N_FIT, 0), splits.select_shots()
    common.per_shot(_cache_task, fit_stems + sel_stems, cache, workers)
    with mp.get_context("spawn").Pool(workers) as pool:
        lf = Loss(pool, cache, fit_stems, out / "evals.jsonl", "fit")
        ls = Loss(pool, cache, sel_stems, out / "evals.jsonl", "select")
        p0, p = fit(lf)
        summary = dict(theta=model_of(p)["theta"], start=p0.tolist(), delta=DELTA, fit_shots=fit_stems,
                       **{f"{k}_{nm}": dict(zip(("loss", "mse"), L.full(q))) for nm, L in (("fit", lf), ("select", ls))
                          for k, q in (("zero", np.zeros(4)), ("refit", p))})
    (out / NAME).write_text(json.dumps(model_of(p), indent=1))
    (out / "fit_summary.json").write_text(json.dumps(summary, indent=1))
    print("theta", np.round(model_of(p)["theta"], 4).tolist(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    build(a.out, a.workers)
