"""Build artifacts/models/density.npz: the learned density of elmeq/density.py (tied multiplier e^u on the
prescribed p' and FF' currents, renormalised to the prescribed total), trained through the inference code itself.

    python -m train.density --out <dir> [--workers 8]

Inputs: DIII-D training shots under $ELMEQ_DATA (train/splits: fit_shots(160, 0) to fit, select_shots() for every
selection); their EFIT maps are the only labels read.  Steps, all in <dir>:
  dump      dumps/: elmeq.predict.predict_shot on every shot under the identity density (u = 0, so no trained
            density enters), recording per main-pass frame what gs.fixed_point is called with (head theta, Ip, coil
            currents, axis target, enclosed current Gc, density arguments) and where it converged -- for a frame the
            profile-head guard re-solves, the accepted solve -- plus the frame's EFIT map.
  table     table_sd.npz: the density arguments' inference error, per quantity and level: the robust sd (1.4826 x
            median absolute deviation) of the dumped table (g, T_e/T_e0, n_e/n_e0 on XL) minus the same read off
            the frame's EFIT map (Thomson on its surfaces, g from its own enclosed current), on up to 12 frames of
            each of the first N_ERR fit shots.
  fit set   errors in variables: every fit frame (both stages) plus one copy whose table carries that error --
            Gaussian noise of sd table_sd, then the table read at levels shifted by one per-frame psi_n error
            ~ N(0, PSI_SHIFT) and renormalised (T_e/T_e0 = n_e/n_e0 = 1 on the axis, g floored as inference floors
            it); fixed seed.  Select frames stay clean.
  stage 1   stage1/, teacher-forced: the source built at the TRUTH psi_n exactly as gs.fixed_point builds it, the
            density applied, flux from the law's free-boundary solve (linear once psi_n is frozen: LinMap).  Alone it
            does not help end to end (the solved psi_n is not the truth's); it is stage 2's start (measured: a flat
            start, u = 0, ends stage 2 at a higher select loss).
  stage 2   through the fixed point: per frame gs.fixed_point + gs.anderson under the current weights, then the
            implicit-function gradient from a JAX twin of one G evaluation (Twin; equal to G at the iterate, see
            check), (I - dG/dz)^T lam = dL/dz by GMRES.  Held-out loss on the select frames picks the epoch.
Loss (both stages): (1 - R2psi) + relative gradient error inside the truth LCFS; in stage 2 on the emitted map
against the truth moved by minus inference's rigid shift.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from elmeq import data, diffusion, gs, predict
from elmeq import density as Dn
from elmeq import machine as M
from elmeq import profiles as P
from train import common, oracle, splits

N_FIT = 160
EPOCHS1, EPOCHS2 = 60, 20
NPER1, NPER2 = 16, 8
WIDTH = 16
WD = 0.1
N_ERR, NPER_ERR = 80, 12
PSI_SHIFT = 0.05
COPY_SEED = 7
G_FLOOR = 0.02


_REC = []


def _recording(solve_frame):
    def wrapped(self, k, th, Ip, z0, warm, tgt, pr):
        r = solve_frame(self, k, th, Ip, z0, warm, tgt, pr)
        if pr is not None:
            _, z, st, ok = r
            if _REC and _REC[-1]["k"] == k:
                _REC.pop()
            tab = np.full((3, 19), np.nan) if pr["tab"] is None else pr["tab"]
            _REC.append(dict(k=k, Ip=Ip, I=self.I[k], th=th, tgt=np.asarray(tgt, float), Gc=pr["Gc"],
                             prescribe=pr["prescribe"], tab=tab, z=z, ok=ok))
        return r
    return wrapped


def _dump_shot(stem):
    """One shot's recorded frames (empty if none), under the worker's models."""
    d, maps, _ = common.truth(stem)
    _REC.clear()
    predict.predict_shot(d, _W)
    cols = {key: np.stack([np.asarray(r[key]) for r in _REC]) for key in _REC[0]} if _REC else {}
    if _REC:
        cols["truth"] = maps[cols["k"]]
    return cols


def load_frames(dumps, stems, nper):
    """nper frames per shot, evenly over its converged frames with finite density arguments (ends excluded)."""
    out = []
    for stem in stems:
        d = common.cached(dumps, stem)
        use = np.flatnonzero(d["ok"] & np.isfinite(d["tab"]).all((1, 2))) if d else []
        if len(use):
            for i in use[np.unique(np.linspace(0, len(use) - 1, nper + 2)[1:-1].round().astype(int))]:
                out.append(dict({key: v[i] for key, v in d.items()}, stem=stem))
    return out


def _table_err(stem):
    """(n, 3, 19) dumped table minus the EFIT map's, on up to NPER_ERR of the shot's usable frames."""
    z = common.cached(_DUMPS, stem)
    if not z:
        return np.zeros((0, 3, len(P.XL)))
    g, d, xf = _W.geom, data.load(splits.train_file(stem), "d3d"), np.linspace(0, 1, 401)
    use = np.flatnonzero(z["ok"] & np.isfinite(z["tab"]).all((1, 2)))
    E = []
    for i in use[np.linspace(0, len(use) - 1, min(NPER_ERR, len(use))).astype(int)]:
        k, T = int(z["k"][i]), z["truth"][i]
        try:
            ab = gs.flux_bounds(T, g)[:2]
            ts = diffusion.thomson_on_surfaces(d, k, T, g, ab, P.XL)
        except Exception:
            continue
        if ts is None or ts[0][0] <= 0 or ts[1][0] <= 0:
            continue
        xn, j = P.psi_norm(T[g.pl_mask], *ab), oracle.implied_current(T, g)[g.pl_mask]
        inn = xn <= 1
        cum = np.array([j[inn & (xn <= x)].sum() for x in xf])
        gt = (np.interp(P.XL + 0.05, xf, cum) - np.interp(P.XL - 0.05, xf, cum)) / 0.1 / cum[-1]
        E.append(z["tab"][i] - np.stack([np.maximum(gt, G_FLOOR), ts[0] / ts[0][0], ts[1] / ts[1][0]]))
    return np.array(E).reshape(-1, 3, len(P.XL))


def table_sd(dumps, stems, workers):
    """(3, 19) robust sd of the density arguments' inference error (see the module docstring)."""
    common.per_shot(_table_err, stems, dumps.parent / "table_err", workers, initializer=_init,
                    initargs=("table", dumps))
    E = np.concatenate([common.cached(dumps.parent / "table_err", s) for s in stems])
    sd = 1.4826 * np.median(np.abs(E - np.median(E, 0)), 0)
    np.savez(dumps.parent / "table_sd.npz", sd=sd, n=len(E))
    print(f"table error: {len(E)} frames, robust sd (g, Te/Te0, ne/ne0) at psi_n 0.05 / 0.5 / 0.95: "
          f"{np.round(sd[:, [0, 9, 18]], 3).tolist()}", flush=True)
    return sd


def with_noisy_copies(frames, sd, rng):
    """frames + one copy each whose table carries the inference error (module docstring)."""
    extra = []
    for f in frames:
        t = np.array(f["tab"], float) + rng.normal(size=sd.shape) * sd
        dx = rng.normal() * PSI_SHIFT
        t = np.stack([np.interp(P.XL + dx, P.XL, row) for row in t])
        t[1:] /= t[1:, :1]
        t[0] = np.maximum(t[0], G_FLOOR); t[1:, 0] = 1.0
        extra.append(dict(f, tab=t))
    return frames + extra


class LinMap:
    """The law's free-boundary solve for plasma current on the pl_mask nodes: map = L @ b_pl + coil(I), b_pl in A
    per node (gs.fixed_point's solve with the source frozen)."""

    def __init__(self, mo, chunk=256):
        g, ops = mo.geom, mo.ops
        self.g, self.ops = g, ops
        self.pl = np.flatnonzero(g.pl_mask.ravel())
        pc, ps = np.searchsorted(ops.cols, self.pl), np.searchsorted(g.src_idx, self.pl)
        assert (ops.cols[pc] == self.pl).all() and (g.src_idx[ps] == self.pl).all()
        Eb = np.asarray(g.G_bnd)[:, ps]
        self.L = np.zeros((int(np.prod(g.shape)), len(self.pl)))
        for a in range(0, len(self.pl), chunk):
            sl = slice(a, a + chunk)
            c = ops.Kj[:, pc[sl]] + ops.Ke @ Eb[:, sl]
            cj = c.reshape(-1, 4, c.shape[1])[ops.gid].reshape(len(ops.gid), 16, -1)
            self.L[ops.unk_idx, sl] = np.einsum("ij,ijm->im", ops.gw4, cj)
            self.L[ops.edge_idx, sl] = Eb[:, sl]

    def coil(self, I):
        out = np.zeros(self.L.shape[0])
        out[self.ops.unk_idx], out[self.ops.edge_idx] = self.ops.Gvac @ I, self.ops.G_edge @ I
        return out

    def check(self, b_pl, I):
        """max |L b + coil(I) - ops.solve_unk's map| / max |map|."""
        g, ops = self.g, self.ops
        b = np.zeros(g.shape); b.ravel()[self.pl] = b_pl
        edge = g.G_bnd @ b.ravel()[g.src_idx] + ops.G_edge @ I
        ref = ops.embed(ops.solve_unk(b + gs.coil_stamp(g, I), edge, I=I), edge).ravel()
        return float(np.abs(self.L @ b_pl + self.coil(I) - ref).max() / np.abs(ref).max())


def truth_mask(T, g):
    pa, pb = gs.flux_bounds(T, g)
    xn = np.full(g.shape, 2.0)
    xn[g.pl_mask] = P.psi_norm(T[g.pl_mask], pa, pb)
    return g.pl_mask & (xn <= 1.0), (pa, pb)


def tf_arrays(frames, mo, lin):
    """Stacked teacher-forced tensors: base p' / FF' current densities, density features, base total, coil part,
    truth and its LCFS mask (frames whose truth has no usable boundary dropped)."""
    g, prof, dA = mo.geom, mo.prof, mo.geom.hR * mo.geom.hZ
    rows = []
    for fr in frames:
        T = fr["truth"]
        m, ab = truth_mask(T, g)
        if not (np.isfinite(ab).all() and ab[0] > ab[1] and m.sum() > 20):
            continue
        A = P.plasma_design(prof, T, g, ab)
        th = P.scale_to_ip(fr["th"], g, dA, fr["Ip"], A)
        xn = P.psi_norm(T[g.pl_mask], *ab)
        if fr["prescribe"]:
            th = P.prescribe(prof, th, A, xn, dA, fr["Ip"], fr["Gc"])
        Mh = prof.n_basis
        rows.append(dict(jp=A[:, :Mh] @ th[:Mh], jf=A[:, Mh:] @ th[Mh:], F=Dn._features(xn, fr["tab"]),
                         base=float((A @ th).sum() * dA), c=lin.coil(fr["I"]), T=T.ravel(), m=m.ravel() * 1.0))
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def init_params(seed=0):
    rng = np.random.default_rng(seed)
    gl = lambda a, b: rng.normal(size=(a, b)) * np.sqrt(2.0 / (a + b))
    return dict(W1=gl(4, WIDTH), b1=np.zeros(WIDTH), W2=gl(WIDTH, WIDTH), b2=np.zeros(WIDTH),
                W3=np.zeros((WIDTH, 2)), b3=np.zeros(2))


def mlp(Pm, F):
    """JAX twin of elmeq.density._mlp (tied: u from the first output)."""
    import jax
    import jax.numpy as jnp
    h = jax.nn.softplus(jax.nn.softplus(F @ Pm["W1"] + Pm["b1"]) @ Pm["W2"] + Pm["b2"])
    return Dn.U_MAX * jnp.tanh((h @ Pm["W3"] + Pm["b3"])[..., 0] / Dn.U_MAX)


def weights(Pm):
    return {k: np.asarray(Pm[k], float) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}


def save(Pm, path):
    """The artifact's format: the six weight arrays."""
    np.savez(path, **weights(Pm))


def map_loss(g):
    """loss(psi, T, m) on flat maps (leading batch axes allowed)."""
    import jax.numpy as jnp
    hZ, hR = float(g.hZ), float(g.hR)

    def L(psi, T, m):
        sh = T.shape[:-1] + g.shape
        mu = jnp.sum(m * T, -1, keepdims=True) / jnp.sum(m, -1, keepdims=True)
        ge = jnp.gradient((psi - T).reshape(sh), hZ, hR, axis=(-2, -1))
        gT = jnp.gradient(T.reshape(sh), hZ, hR, axis=(-2, -1))
        mm = m.reshape(sh)
        return (jnp.sum(m * (psi - T) ** 2, -1) / jnp.sum(m * (T - mu) ** 2, -1)
                + jnp.sum(mm * (ge[0] ** 2 + ge[1] ** 2), (-2, -1)) / jnp.sum(mm * (gT[0] ** 2 + gT[1] ** 2), (-2, -1)))
    return L


def stage1(fit, sel, lin, g, out, epochs=60, batch=16, lr=3e-3, wd=WD, seed=0):
    """AdamW on the teacher-forced loss; the epoch with the lowest select loss -> weights."""
    import jax
    import jax.numpy as jnp
    import optax
    L, Lmap, dA = jnp.asarray(lin.L), map_loss(g), float(g.hR * g.hZ)

    def loss(Pm, b):
        j = (b["jp"] + b["jf"]) * jnp.exp(mlp(Pm, b["F"]))
        bn = j * dA * (b["base"] / (jnp.sum(j, -1) * dA))[:, None]
        return jnp.mean(Lmap(bn @ L.T + b["c"], b["T"], b["m"]))

    opt = optax.adamw(lr, weight_decay=wd)

    @jax.jit
    def step(Pm, st, b):
        lv, gr = jax.value_and_grad(loss)(Pm, b)
        up, st = opt.update(gr, st, Pm)
        return optax.apply_updates(Pm, up), st, lv

    ev = jax.jit(loss)
    sel = {k: jnp.asarray(v) for k, v in sel.items()}
    Pm = {k: jnp.asarray(v) for k, v in init_params(seed).items()}
    st, rng, n = opt.init(Pm), np.random.default_rng(seed), len(fit["base"])
    best = (float(ev(Pm, sel)), Pm, -1)
    hist = [dict(ep=-1, select=best[0])]
    for ep in range(epochs):
        perm, tl = rng.permutation(n), []
        for i in range(0, n - batch + 1, batch):
            Pm, st, lv = step(Pm, st, {k: jnp.asarray(v[perm[i:i + batch]]) for k, v in fit.items()})
            tl.append(float(lv))
        hist.append(dict(ep=ep, fit=float(np.mean(tl)), select=float(ev(Pm, sel))))
        print("stage1", json.dumps(hist[-1]), flush=True)
        if hist[-1]["select"] < best[0]:
            best = (hist[-1]["select"], Pm, ep)
    (out / "stage1.json").write_text(json.dumps(dict(hist=hist, best_epoch=best[2], n_fit=n,
                                                     n_select=len(sel["base"])), indent=1))
    return weights(best[1])


def presc_of(fr, Pm):
    """predict_shot's presc(k) dict with density weights Pm."""
    return dict(Gc=fr["Gc"], prescribe=bool(fr["prescribe"]), density=weights(Pm), tab=fr["tab"])


def solve_frame(fr, mo, Pm, z0):
    """The frame's fixed point as Shot._solve_frame runs it -> (z, final residual)."""
    G, _ = gs.fixed_point(mo.ops, mo.prof, fr["th"], fr["I"], fr["Ip"], axis_target=tuple(map(float, fr["tgt"])),
                          presc=presc_of(fr, Pm))
    z, hist = gs.anderson(G, z0)
    return z, hist[-1]


def _pb_read(psi, g, pa, pb):
    """psi_b as a linear read of psi: the node, or the inboard-wall point (gs._column_face), whose flux the boundary
    search returned; zero weights (psi_b frozen) if neither matches."""
    w, tol = np.zeros(psi.size), 1e-5 * abs(pa - pb)
    dn = np.where(gs.boundary_domain(g), np.abs(psi - pb), np.inf).ravel()
    wR, wZ = gs._WALL[g.tag][:2]
    dw = np.abs(P.bilin_at(psi, g, wR, wZ) - pb)
    n, i = int(np.argmin(dn)), int(np.argmin(dw))
    if dw[i] <= min(tol, dn[n]):
        ir = int(np.clip(np.searchsorted(g.R, wR[i]) - 1, 0, len(g.R) - 2))
        iz = int(np.clip(np.searchsorted(g.Z, wZ[i]) - 1, 0, len(g.Z) - 2))
        a, b = (wR[i] - g.R[ir]) / g.hR, (wZ[i] - g.Z[iz]) / g.hZ
        for dz, dr, c in ((0, 0, (1 - a) * (1 - b)), (0, 1, a * (1 - b)), (1, 0, (1 - a) * b), (1, 1, a * b)):
            w[(iz + dz) * len(g.R) + ir + dr] += c
    elif dn[n] <= tol:
        w[n] = 1.0
    return w


def frozen(fr, mo, z):
    """The twin's constants at iterate z: the axis control's linear functionals (cv, cr), the axis node, psi_b and
    its read, the prescription's branch (False also when it falls back to the chain); None if degenerate."""
    g, ops, dA = mo.geom, mo.ops, mo.geom.hR * mo.geom.hZ
    tgt = tuple(map(float, fr["tgt"]))
    psi0 = ops.embed(z, np.zeros(len(ops.edge_idx)))
    iz = int(np.clip(np.searchsorted(g.Z, tgt[1]) - 1, 0, len(g.Z) - 2))
    ir = int(np.clip(np.searchsorted(g.R, max(tgt[0], 1e-6)) - 1, 0, len(g.R) - 2))
    w_cv, w_cr = np.zeros(psi0.size), np.zeros(psi0.size)
    for a in range(max(iz - 1, 0), min(iz + 3, len(g.Z))):
        for b in range(max(ir - 1, 0), min(ir + 3, len(g.R))):
            e = np.zeros(g.shape); e[a, b] = 1.0
            w_cv[a * len(g.R) + b], w_cr[a * len(g.R) + b], _ = gs.axis_control(e, g, *tgt)
    psi = psi0 + gs.axis_control(psi0, g, *tgt)[2]
    pa, pb = gs.flux_bounds(psi, g)
    if not (np.isfinite(pa) and np.isfinite(pb) and pa > pb):
        return None
    w_pb = _pb_read(psi, g, pa, pb)
    presc = bool(fr["prescribe"])
    if presc:
        A = P.plasma_design(mo.prof, psi, g, (pa, pb))
        th = P.scale_to_ip(fr["th"], g, dA, fr["Ip"], A)
        presc = P.prescribe(mo.prof, th, A, P.psi_norm(psi[g.pl_mask], pa, pb), dA, fr["Ip"], fr["Gc"]) is not th
    F = dict(w_cv=w_cv, w_cr=w_cr, iax=int(np.argmax(np.where(g.pl_mask, psi, -np.inf))), pb=pb,
             pb_lin=float(w_pb @ psi.ravel()), w_pb=w_pb, th=fr["th"], Ip=fr["Ip"], Gc=fr["Gc"], tab=fr["tab"],
             I=fr["I"])
    return F, presc


class Twin:
    """JAX twin of one gs.fixed_point G evaluation with `frozen`'s constants.  Differentiated: the axis control,
    psi_a, psi_b (its read), psi_n, the Ip closure, the prescription's ridge solve, the density, the solve."""

    def __init__(self, mo, lin):
        import jax.numpy as jnp
        g, ops, prof = mo.geom, mo.ops, mo.prof
        self.nf, self.Mh, self.dA = int(np.prod(g.shape)), prof.n_basis, float(g.hR * g.hZ)
        self.unk, self.edge, self.pl = (jnp.asarray(a) for a in (ops.unk_idx, ops.edge_idx, lin.pl))
        self.Lu, self.Le = jnp.asarray(lin.L[ops.unk_idx]), jnp.asarray(lin.L[ops.edge_idx])
        self.Gvac, self.Gedge = jnp.asarray(ops.Gvac), jnp.asarray(ops.G_edge)
        RG, ZG = np.meshgrid(g.R, g.Z)
        self.cv_f, self.cr_f = jnp.asarray((RG ** 2 / 2.0).ravel()), jnp.asarray((RG ** 2 * ZG).ravel())
        R = P.plasma_R(g)
        k = M.law_constants()
        self.R1, self.R2 = jnp.asarray(R ** k["p1"]), jnp.asarray(R ** k["p2"] / P.MU0)
        self.btab, self.x0, self.hx = jnp.asarray(prof.b), float(prof.x[0]), float(prof.x[1] - prof.x[0])

    def G(self, z, Pm, F, presc):
        """-> (next interior unknowns, border flux, control field)."""
        import jax.numpy as jnp
        Mh, dA = self.Mh, self.dA
        psi = jnp.zeros(self.nf).at[self.unk].set(z)
        ctrl = (F["w_cv"] @ psi) * self.cv_f + (F["w_cr"] @ psi) * self.cr_f
        psi = psi + ctrl
        pa, pb = psi[F["iax"]], F["pb"] + F["w_pb"] @ psi - F["pb_lin"]
        xn = (psi[self.pl] - pa) / (pb - pa)
        f = jnp.clip((jnp.clip(xn, 0.0, P.XMAX - 1e-9) - self.x0) / self.hx, 0.0, self.btab.shape[0] - 1 - 1e-9)
        i = f.astype(jnp.int32)
        a = (f - i)[:, None]
        bb = (1.0 - a) * self.btab[i] + a * self.btab[i + 1]
        Ap, Af = bb * self.R1[:, None], bb * self.R2[:, None]
        th = F["th"]
        th = th * jnp.clip(F["Ip"] / (jnp.sum(Ap @ th[:Mh] + Af @ th[Mh:]) * dA), 0.5, 2.0)
        if presc:
            th = jnp.concatenate([th[:Mh], self._prescribe(Ap, Af, th, xn, F["Ip"], F["Gc"])])
        xc, tab = jnp.clip(xn, 0.0, 1.0), F["tab"]
        u = mlp(Pm, jnp.stack([2 * xc - 1, jnp.interp(xc, P.XL, tab[0]) - 1.0, 2 * jnp.interp(xc, P.XL, tab[1]) - 1,
                               2 * jnp.interp(xc, P.XL, tab[2]) - 1], -1))
        jp, jf = Ap @ th[:Mh], Af @ th[Mh:]
        j = jp * jnp.exp(u) + jf * jnp.exp(u)
        b = j * dA * (jnp.sum(jp + jf) * dA / (jnp.sum(j) * dA))
        return self.Lu @ b + self.Gvac @ F["I"], self.Le @ b + self.Gedge @ F["I"], ctrl

    def _prescribe(self, Ap, Af, th, xn, Ip, Gc):
        """profiles.prescribe's FF' block (its accepted branch)."""
        import jax.numpy as jnp
        Mh, dA = self.Mh, self.dA
        W = (0.5 * (1.0 + jnp.tanh(0.5 * (P.XC[:, None] - xn[None, :]) / P.W_IND))).at[-1].set(1.0)
        w = jnp.ones(len(P.XC)).at[-1].set(3.0)
        Cw = (W @ (Af * dA)) * w[:, None]
        rw = ((Ip * Gc).at[-1].set(Ip) - W @ (Ap * dA) @ th[:Mh]) * w
        Gm = Cw.T @ Cw
        lam = 1e-5 * jnp.trace(Gm) / Mh
        return jnp.linalg.solve(Gm + lam * jnp.eye(Mh), Cw.T @ rw + lam * th[Mh:])

    def emit(self, z, edge, ctrl):
        """Shot._solve_frame's emitted map, before the rigid shift."""
        import jax.numpy as jnp
        return jnp.zeros(self.nf).at[self.unk].set(z).at[self.edge].set(edge) + predict.EMIT_CTRL * ctrl


def shifted_truth(fr, g, psi_e):
    """The truth moved by minus Shot._shift_onto_target's shift of this map."""
    ax = gs.axis_of(psi_e, g)
    dR, dZ = fr["tgt"][0] - ax[0], fr["tgt"][1] - ax[1]
    n = float(np.hypot(dR, dZ))
    if not np.isfinite(n):
        return None
    if n > predict.SHIFT_MAX:
        dR, dZ = dR * predict.SHIFT_MAX / n, dZ * predict.SHIFT_MAX / n
    return gs.rigid_shift(fr["truth"], g, -dR, -dZ)


class Worker:
    """Per process: models, the twin and its jitted value / VJP functions (one trace per prescription branch)."""

    def __init__(self):
        import jax
        assert jax.config.jax_enable_x64, "float64 JAX expected (import elmeq before jax)"
        self.mo = predict.Models("d3d")
        self.tw = Twin(self.mo, LinMap(self.mo))
        Lmap, tw = map_loss(self.mo.geom), self.tw
        self.fn = {}
        for presc in (False, True):
            def loss(z, Pm, F, T, m, presc=presc):
                _, edge, ctrl = tw.G(z, Pm, F, presc)
                return Lmap(tw.emit(z, edge, ctrl), T, m)
            self.fn[presc] = dict(
                G=jax.jit(lambda z, Pm, F, presc=presc: tw.G(z, Pm, F, presc)),
                vg=jax.jit(jax.value_and_grad(loss, argnums=(0, 1))),
                vjp_z=jax.jit(lambda z, Pm, F, v, presc=presc: jax.vjp(lambda y: tw.G(y, Pm, F, presc)[0], z)[1](v)[0]),
                vjp_P=jax.jit(lambda z, Pm, F, v, presc=presc: jax.vjp(lambda Q: tw.G(z, Q, F, presc)[0], Pm)[1](v)[0]))

    def consts(self, fr, z):
        import jax.numpy as jnp
        r = frozen(fr, self.mo, z)
        return (None, None) if r is None else ({k: jnp.asarray(v) for k, v in r[0].items()}, r[1])

    def frame(self, fr, z0, Pm, grad=True):
        """-> (loss, grad, z): the frame's fixed point under Pm, its loss, the IFT gradient (None where a step
        fails; z, the next warm start, only once the loss exists)."""
        import jax.numpy as jnp
        from scipy.sparse.linalg import LinearOperator, gmres
        z, res = solve_frame(fr, self.mo, Pm, z0)
        if not (np.isfinite(z).all() and res <= predict.TOL_ACCEPT):
            return None, None, None
        F, presc = self.consts(fr, z)
        if F is None:
            return None, None, None
        fn, Pj, zj = self.fn[presc], {k: jnp.asarray(v) for k, v in weights(Pm).items()}, jnp.asarray(z)
        g = self.mo.geom
        Ts = shifted_truth(fr, g, np.asarray(self.tw.emit(zj, *fn["G"](zj, Pj, F)[1:])).reshape(g.shape))
        m, ab = truth_mask(Ts, g) if Ts is not None else (None, (np.nan, np.nan))
        if not (np.isfinite(ab).all() and m.sum() > 20):
            return None, None, None
        lv, (gz, gP) = fn["vg"](zj, Pj, F, jnp.asarray(Ts.ravel()), jnp.asarray(m.ravel() * 1.0))
        if not grad:
            return float(lv), None, z
        A = LinearOperator((len(z), len(z)), dtype=float,
                           matvec=lambda v: v - np.asarray(fn["vjp_z"](zj, Pj, F, jnp.asarray(v))))
        lam, info = gmres(A, np.asarray(gz), rtol=1e-6, restart=60, maxiter=20)
        if info != 0 or not np.isfinite(lam).all():
            return float(lv), None, z
        gPi = fn["vjp_P"](zj, Pj, F, jnp.asarray(lam))
        return float(lv), {k: np.asarray(gP[k] + gPi[k]) for k in gP}, z


_W = None
_DUMPS = None


def _init(kind, dumps=None):
    global _W, _DUMPS
    M.MACHINES["d3d"]["r_ion"] = 1.0
    if kind == "dump":
        predict.Shot._solve_frame = _recording(predict.Shot._solve_frame)
        _W = predict.Models("d3d")
        _W.dens = weights(init_params())
    elif kind == "table":
        _W, _DUMPS = predict.Models("d3d"), dumps
    else:
        _W = Worker()


def _frame_task(args):
    return _W.frame(*args)


def stage2(fit, sel, Pm, out, workers, epochs=20, batch=16, lr=1e-3, wd=WD, seed=0):
    """AdamW on IFT gradients from Pm; each epoch scored by its held-out loss through the loop on the select frames
    (epoch -1: Pm itself); the best -> weights."""
    import optax
    Pm = weights(Pm)
    opt = optax.adamw(lr, weight_decay=wd)
    st, rng = opt.init(Pm), np.random.default_rng(seed)
    zf, zs = [fr["z"] for fr in fit], [fr["z"] for fr in sel]
    hist = []
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=("fit",)) as pool:
        def held_out():
            ls = [r[0] for r in pool.map(_frame_task, [(fr, zs[i], Pm, False) for i, fr in enumerate(sel)])]
            return float(np.mean([v for v in ls if v is not None])), sum(v is None for v in ls)
        h, nd = held_out()
        hist.append(dict(ep=-1, select=h, sel_dropped=nd))
        best = (h, Pm, -1)
        for ep in range(epochs):
            perm, el, nd = rng.permutation(len(fit)), [], 0
            for i in range(0, len(perm), batch):
                idx = perm[i:i + batch]
                grads = []
                for j, (lv, gr, z) in zip(idx, pool.map(_frame_task, [(fit[j], zf[j], Pm, True) for j in idx])):
                    if z is not None:
                        zf[j] = z
                    if gr is None:
                        nd += 1
                    else:
                        grads.append(gr); el.append(lv)
                if grads:
                    up, st = opt.update({k: np.mean([g[k] for g in grads], 0) for k in grads[0]}, st, Pm)
                    Pm = {k: np.asarray(v) for k, v in optax.apply_updates(Pm, up).items()}
            h, snd = held_out()
            hist.append(dict(ep=ep, fit=float(np.mean(el)), dropped=nd, select=h, sel_dropped=snd))
            print("stage2", json.dumps(hist[-1]), flush=True)
            save(Pm, out / f"stage2_ep{ep}.npz")
            if h < best[0]:
                best = (h, Pm, ep)
            (out / "stage2.json").write_text(json.dumps(dict(hist=hist, best_epoch=best[2], n_fit=len(fit),
                                                             n_select=len(sel)), indent=1))
    return best[1]


def check(dumps, Pm, n=6):
    """The twin against gs.fixed_point's G at dumped converged iterates (relative max error), and one frame's IFT
    directional derivative against a central difference of the loop loss with the shifted truth held fixed."""
    import jax.numpy as jnp
    w = Worker()
    frames = load_frames(dumps, splits.select_shots(), 2)
    for fr in frames[:n]:
        G, st = gs.fixed_point(w.mo.ops, w.mo.prof, fr["th"], fr["I"], fr["Ip"],
                               axis_target=tuple(map(float, fr["tgt"])), presc=presc_of(fr, Pm))
        ref = G(fr["z"])
        F, presc = w.consts(fr, fr["z"])
        zt, et, _ = w.fn[presc]["G"](jnp.asarray(fr["z"]), {k: jnp.asarray(v) for k, v in weights(Pm).items()}, F)
        print("twin", fr["stem"], int(fr["k"]), float(np.abs(np.asarray(zt) - ref).max() / np.abs(ref).max()),
              float(np.abs(np.asarray(et) - st["edge"]).max() / np.abs(st["edge"]).max()), flush=True)
    fr, Pm = frames[0], weights(Pm)
    _, gr, z = w.frame(fr, fr["z"], Pm)
    F, presc = w.consts(fr, z)
    g = w.mo.geom
    Ts = shifted_truth(fr, g, np.asarray(w.tw.emit(jnp.asarray(z), *w.fn[presc]["G"](jnp.asarray(z), Pm, F)[1:]))
                       .reshape(g.shape))
    m = truth_mask(Ts, g)[0]
    T, mj, Lmap = jnp.asarray(Ts.ravel()), jnp.asarray(m.ravel() * 1.0), map_loss(g)

    def loop_loss(Q):
        zz, _ = solve_frame(fr, w.mo, Q, z)
        F2, p2 = w.consts(fr, zz)
        return float(Lmap(w.tw.emit(jnp.asarray(zz), *w.fn[p2]["G"](jnp.asarray(zz), Q, F2)[1:]), T, mj))
    d = {k: np.random.default_rng(1).normal(size=v.shape) for k, v in Pm.items()}
    eps = 1e-3
    fd = (loop_loss({k: Pm[k] + eps * d[k] for k in d}) - loop_loss({k: Pm[k] - eps * d[k] for k in d})) / (2 * eps)
    print("ift", float(sum((gr[k] * d[k]).sum() for k in d)), "fd", fd, flush=True)


def build(out, workers=8):
    out = Path(out)
    dumps = out / "dumps"
    fit_stems, sel_stems = splits.fit_shots(N_FIT, 0), splits.select_shots()
    common.per_shot(_dump_shot, fit_stems + sel_stems, dumps, workers, initializer=_init, initargs=("dump",))
    sd, rng = table_sd(dumps, fit_stems[:N_ERR], workers), np.random.default_rng(COPY_SEED)
    mo = predict.Models("d3d")
    lin = LinMap(mo)
    fit, sel = with_noisy_copies(load_frames(dumps, fit_stems, NPER1), sd, rng), load_frames(dumps, sel_stems, NPER1)
    print("LinMap check", lin.check(np.random.default_rng(0).normal(size=len(lin.pl)) * 1e3, fit[0]["I"]), flush=True)
    s1 = out / "stage1"
    s1.mkdir(exist_ok=True)
    Pm = stage1(tf_arrays(fit, mo, lin), tf_arrays(sel, mo, lin), lin, mo.geom, s1, epochs=EPOCHS1)
    save(Pm, s1 / "density.npz")
    Pm = stage2(with_noisy_copies(load_frames(dumps, fit_stems, NPER2), sd, rng), load_frames(dumps, sel_stems, NPER2),
                Pm, out, max(workers - 1, 1), epochs=EPOCHS2)
    save(Pm, out / "density.npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check", help="instead of building: verify the twin and the IFT gradient for this model "
                                    "(needs <out>/dumps)")
    a = ap.parse_args()
    if a.check:
        check(Path(a.out) / "dumps", dict(np.load(a.check)))
    else:
        build(a.out, a.workers)
