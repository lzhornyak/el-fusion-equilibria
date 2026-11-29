"""artifacts/models/profile_head.npz (the profile head, elmeq/head.py) and artifacts/models/mean_shape.npz (its fleet
mean).

Targets are the oracle shapes of train.oracle (theta per ampere) as the 24 shape values on profiles.GRID in the
solve's basis.  The fleet mean is their mean over the fit frames; it is also the shape of the feature pre-pass, so it
is written first and every shot then runs inference's pre-pass on it (position.prepass), its features read off as
predict_shot reads them (head.features).  Errors in variables: the pre-pass reads each feature with an error, measured
on the first N_ERR fit shots as the robust sd (1.4826 x median absolute deviation) of the pre-pass features minus the
same features read off the shot's EFIT maps; the fit set is the fit frames plus COPIES - 1 copies with Gaussian noise
of that sd on the inputs (fixed seed).  One MLP (WIDTH x DEPTH softplus hidden layers), each output bounded as
c + s tanh(.) with c the midpoint and s MARGIN x the half-width of the fit targets' 0.5-99.5 percentile range; inputs
standardised on the fit set, the loss in target standard deviations; full-batch AdamW from a fixed seed, the step with
the lowest select loss kept.  Fit on fit_shots(200, seed 11), every 8th frame above the Ip cut (train.common).

    python -m train.profile_head --out <dir> [--workers 6]

Per-shot oracle shapes, pre-pass features and EFIT-map features are cached in <out>/cache_oracle,
<out>/cache_features and <out>/cache_truth_features; the feature error goes to <out>/feature_sd.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from elmeq import gs, head, position, predict
from elmeq import machine as M
from elmeq import profiles as P

from . import common, oracle, splits

N_SHOTS, SEED = 200, 11
STRIDE = 8
WIDTH, DEPTH = 32, 2
STEPS, LR, WD, EVERY = 6000, 3e-3, 1e-4, 50
MARGIN = 1.2
N_ERR = 100
COPIES, NOISE_SEED = 8, 1


def _oracle(stem):
    geom, _ = gs.load_law(M.machine("d3d"))
    d, psi, _ = common.truth(stem)
    ks = common.frames(d, STRIDE)
    keep, sh, _ = oracle.shapes(P.make_profiles(P.SOLVE_EPS), psi, ks, geom)
    out = np.full((len(ks), 2 * P.K + 2), np.nan)
    out[np.isin(ks, keep)] = sh
    return dict(k=ks, shape=out)


_MO = None


def _init(mean_path):
    global _MO
    _MO = predict.Models("d3d")
    _MO.mean = P.fn_to_theta(_MO.prof, np.load(mean_path)["mean"][None])[0]


def _features(stem):
    d = common.truth(stem)[0]
    shot = predict.Shot(d, _MO)
    pp = position.prepass(shot, position.axis_target(d, _MO.geom)[:, 0])
    return head.features(d, _MO.geom, pp)


def _truth_features(stem):
    """head.features read off the shot's EFIT maps, each frame its own map."""
    d, psi, _ = common.truth(stem)
    fr = np.arange(len(d["times"]))
    return head.features(d, _MO.geom, (fr, psi, [dict(ok=True)] * len(fr)))


def feature_sd(stems, cache):
    """(8,) robust sd of the pre-pass features minus the EFIT-map features at the oracle frames of `stems`."""
    E = []
    for s in stems:
        k = common.cached(cache / "cache_oracle", s)["k"]
        E.append(common.cached(cache / "cache_features", s)[k] - common.cached(cache / "cache_truth_features", s)[k])
    E = np.concatenate(E)
    return 1.4826 * np.nanmedian(np.abs(E - np.nanmedian(E, 0)), 0)


def stack(stems, cache):
    """(features, targets) on the frames of `stems` with a finite oracle shape, in `stems` order.  Features are None
    when no feature cache exists yet (build's first call, for the fleet mean); build computes them for every stem
    before the second."""
    prof = P.make_profiles(P.SOLVE_EPS)
    X, Y = [], []
    for s in stems:
        z = common.cached(cache / "cache_oracle", s)
        ok = np.isfinite(z["shape"]).all(1)
        Y.append(oracle.theta_to_fn(prof, z["shape"][ok]))
        if (cache / "cache_features" / f"{s}.pkl").exists():
            X.append(common.cached(cache / "cache_features", s)[z["k"][ok]])
    return (np.concatenate(X) if X else None), np.concatenate(Y)


def fit(X, Y, Xs, Ys, seed=0):
    """The MLP: {W1, b1, ..., mu, sd, c, s} and its select loss (mean squared error in target standard deviations)."""
    import jax
    import jax.numpy as jnp
    import optax
    jax.config.update("jax_enable_x64", True)
    mu, sd, ym, ys = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-12, Y.mean(0), Y.std(0) + 1e-12
    lo, hi = np.percentile(Y, 0.5, 0), np.percentile(Y, 99.5, 0)
    c, s = 0.5 * (lo + hi), 0.5 * MARGIN * (hi - lo)
    st = lambda A: jnp.asarray(np.where(np.isfinite((A - mu) / sd), (A - mu) / sd, 0.0))
    Z, Zs, T, Ts = st(X), st(Xs), jnp.asarray((Y - ym) / ys), jnp.asarray((Ys - ym) / ys)
    rng = np.random.default_rng(seed)
    dims = [X.shape[1]] + [WIDTH] * DEPTH + [Y.shape[1]]
    params = [(jnp.asarray(rng.normal(size=(a, b)) / np.sqrt(a)), jnp.zeros(b)) for a, b in zip(dims[:-1], dims[1:])]

    def f(p, x):
        for W, b in p[:-1]:
            x = jax.nn.softplus(x @ W + b)
        return (c + s * jnp.tanh(x @ p[-1][0] + p[-1][1]) - ym) / ys

    opt = optax.adamw(LR, weight_decay=WD)
    state = opt.init(params)
    sel = jax.jit(lambda p: jnp.mean((f(p, Zs) - Ts) ** 2))

    @jax.jit
    def step(p, s):
        g = jax.grad(lambda q: jnp.mean((f(q, Z) - T) ** 2))(p)
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s

    best, bp = np.inf, params
    for i in range(STEPS):
        params, state = step(params, state)
        if i % EVERY == EVERY - 1 and (v := float(sel(params))) < best:
            best, bp = v, params
    w = {}
    for i, (W, b) in enumerate(bp, 1):
        w[f"W{i}"], w[f"b{i}"] = np.asarray(W), np.asarray(b)
    return dict(w, mu=mu, sd=sd, c=c, s=s), best


def build(out, workers=6):
    """Fit the head; write profile_head.npz and mean_shape.npz into out."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    fit_stems, sel_stems = splits.fit_shots(N_SHOTS, SEED), splits.select_shots()
    common.per_shot(_oracle, fit_stems + sel_stems, out / "cache_oracle", workers)
    _, Y = stack(fit_stems, out)
    np.savez(out / "mean_shape.npz", mean=Y.mean(0))
    common.per_shot(_features, fit_stems + sel_stems, out / "cache_features", workers,
                    initializer=_init, initargs=(str(out / "mean_shape.npz"),))
    common.per_shot(_truth_features, fit_stems[:N_ERR], out / "cache_truth_features", workers,
                    initializer=_init, initargs=(str(out / "mean_shape.npz"),))
    sd = feature_sd(fit_stems[:N_ERR], out)
    (out / "feature_sd.json").write_text(json.dumps(dict(zip(head.FEATURES, sd.tolist()))))
    print("feature error sd", dict(zip(head.FEATURES, sd.round(4).tolist())))
    X, Y = stack(fit_stems, out)
    rng = np.random.default_rng(NOISE_SEED)
    X = np.concatenate([X] + [X + rng.normal(size=X.shape) * sd for _ in range(COPIES - 1)])
    Y = np.concatenate([Y] * COPIES)
    Xs, Ys = stack(sel_stems, out)
    print(f"fit: {len(Y)} frames ({COPIES} copies); select: {len(Ys)} frames")
    m, loss = fit(X, Y, Xs, Ys)
    print(f"select loss {loss:.4f} (R2 {1 - loss:.3f})")
    np.savez(out / "profile_head.npz", names=np.array(head.FEATURES), **m)
    print(f"wrote {out / 'profile_head.npz'}, {out / 'mean_shape.npz'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    build(a.out, a.workers)
