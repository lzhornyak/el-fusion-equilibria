"""One shot in, psi(R, Z) + q95 / betaN out.  Input-only: coil currents, Ip, TF current, Thomson, geometry.

     radial target     Thomson centroid (position.axis_target);
     profile shape     the profile head (head.py) on a pre-pass of the scan frames solved on the fleet-mean shape;
     vertical setpoint force-balance scan on a strided frame subset (position.balance_z), whose first
                       pass (pinned at Z = 0) is also the geometry source of
     current profile   the ELM resistive diffusion from breakdown (diffusion.from_prepass): its enclosed
                       current is prescribed on the FF' block of every frame, the learned density
                       redistributes it (density), Ip-closed;
     main pass         every frame solved at (R target, Z setpoint), the control field partly emitted,
                       the map rigidly shifted onto the target, guarded, time-smoothed;
     scalars           q95 / betaN read off each frame's own (shifted, unsmoothed) map (readout), then q95
                       shrunk toward the shot median.
"""
from __future__ import annotations

from functools import cached_property

import numpy as np

from . import data as D
from . import density, diffusion, gs, head, position, readout
from . import machine as M
from . import profiles as P

TOL_ACCEPT = 1e-4
EMIT_CTRL = 0.5
SHIFT_MAX = 0.10
SMOOTH_WIN = 13
Q95_LAMBDA = 0.85
Q95_HEAD_MAX = 12.24


class Models:
    """Per-machine, shot-independent objects, and the pipeline's two switches (defaults: the reference configuration):
    guard, the profile head's validity guard (Shot.solve) in the vertical scan's pre-pass and the main pass;
    identity_density, no learned density (the prescribed current solved as it is, no redistribution)."""

    def __init__(self, tag, guard=True, identity_density=False):
        self.geom, self.ops = gs.load_law(M.machine(tag))
        self.prof = P.make_profiles(P.SOLVE_EPS)
        self.guard, self.identity_density = guard, identity_density

    @cached_property
    def mean(self):
        return P.manifold_mean()

    @cached_property
    def head(self):
        return head.ProfileHead(self.geom)

    @cached_property
    def flux_model(self):
        return diffusion.load_resistivity_model()

    @cached_property
    def dens(self):
        return None if self.identity_density else density.load_model()


class Shot:
    def __init__(self, d, models):
        self.d, self.mo = d, models
        self.I = np.asarray(d["I"], float)
        self.shapes = np.tile(models.mean, (len(d["times"]), 1))

    def solve(self, frames, target, seeds=None, presc=None, main=False, guard=False):
        """One pass over `frames`.  target(k) -> (R, Z) pin or None; presc(k) -> prescription dict or None.
        main=False: a vertical-scan pass; main=True: the emitted pass (scalars read off each frame's map, then the maps
        are time-smoothed).  guard=True: a frame on the head's shape whose own map reads q95 > Q95_HEAD_MAX lies beyond
        the head's DIII-D training plasmas; it is re-solved on the fleet-mean shape, which it keeps for the rest of the
        shot (prescription, density and position unchanged).
        Returns (psi (n, nZ, nR) physical, info list, converged iterates for warm starts)."""
        d, mo = self.d, self.mo
        g, ops = mo.geom, mo.ops
        frames = np.asarray(frames)
        psi_out = np.zeros((len(frames),) + g.shape)
        info = []
        seed_out = [None] * len(frames)
        for i, k in enumerate(frames):
            Ip = float(d["Ip"][k])
            if seeds is not None and seeds[i] is not None:
                z0 = seeds[i]
            else:
                z0 = gs.seed_blob(ops, self.I[k], Ip)
            tgt = target(k)
            pr = presc(k) if presc is not None else None
            warm = seed_out[i - 1] if i > 0 else None
            while True:
                shape = self.shapes[k] if np.isfinite(self.shapes[k]).all() else mo.mean
                psi, z, st, ok = self._solve_frame(k, shape * max(Ip, 1.0), Ip, z0, warm, tgt, pr)
                psi, ax = self._shift_onto_target(psi, tgt)
                sc = self._frame_scalars(psi, st, k) if main or guard else {"q95": np.nan, "betaN": np.nan}
                if not (guard and sc["q95"] > Q95_HEAD_MAX and not np.array_equal(shape, mo.mean)):
                    break
                self.shapes[k] = mo.mean
            if ok:
                seed_out[i] = z
            psi_out[i] = psi
            info.append(dict(q95=sc["q95"], betaN=sc["betaN"], ok=bool(ok), ax_R=ax[0], cr=float(st.get("cr", 0.0))))
        _replace_failed(psi_out, info)
        if main:
            psi_out = _time_smooth(psi_out)
            readout.shrink(info, "q95", Q95_LAMBDA)
        return psi_out, info, seed_out

    def _solve_frame(self, k, th, Ip, z0, warm, tgt, pr):
        """Frame k from iterate z0; a frame failing the guard is re-solved once from `warm` (the previous frame's
        converged equilibrium).  A pinned frame whose map's maximum lies beyond SHIFT_MAX of its pin also fails: the
        pin did not take (early ramp-up: the coils' flux peaks at the divertor, ~1.2 m away).  -> (psi, z, state, ok)."""
        g, ops, prof = self.mo.geom, self.mo.ops, self.mo.prof

        def attempt(z):
            G, st = gs.fixed_point(ops, prof, th, self.I[k], Ip, axis_target=tgt, presc=pr)
            z, hist = gs.anderson(G, z)
            psi = ops.embed(z, st["edge"])
            if "ctrl" in st:
                psi = psi + EMIT_CTRL * st["ctrl"]
            ok = gs.guard(psi, g) and np.isfinite(hist[-1]) and hist[-1] <= TOL_ACCEPT
            if ok and tgt is not None:
                ax = gs.axis_of(psi, g)
                ok = bool(np.hypot(ax[0] - tgt[0], ax[1] - tgt[1]) <= SHIFT_MAX)
            return psi, z, st, ok

        r = attempt(z0)
        if not r[3] and warm is not None:
            r = attempt(warm)
        return r

    def _shift_onto_target(self, psi, tgt):
        """Rigid shift of the map's axis onto the target, capped at SHIFT_MAX.  -> (psi, axis before the shift)."""
        g = self.mo.geom
        ax = (np.nan, np.nan)
        if tgt is not None:
            ax = gs.axis_of(psi, g)
            dR = tgt[0] - ax[0]
            dZ = tgt[1] - ax[1]
            n = float(np.hypot(dR, dZ))
            if np.isfinite(n) and n > 0:
                if n > SHIFT_MAX:
                    dR, dZ = dR * SHIFT_MAX / n, dZ * SHIFT_MAX / n
                psi = gs.rigid_shift(psi, g, dR, dZ)
        return psi, ax

    def _frame_scalars(self, psi, st, k):
        g = self.mo.geom
        try:
            ab_ro = tuple(float(v) for v in gs.flux_bounds(psi, g)[:2])
        except Exception:
            ab_ro = st["ab"]
        return readout.q95_betaN(psi, g, self.d, int(k), ab_ro)


def _replace_failed(psi_out, info):
    """In place: a failed frame is replaced by its nearest good neighbour."""
    good = np.flatnonzero([r["ok"] for r in info])
    if 0 < len(good) < len(info):
        for i, r in enumerate(info):
            if not r["ok"]:
                j = good[int(np.argmin(np.abs(good - i)))]
                psi_out[i] = psi_out[j]


def _time_smooth(psi_out, w=SMOOTH_WIN):
    """Centred box filter of width w along time, per pixel, ends edge-padded."""
    if len(psi_out) <= 2:
        return psi_out
    ker = np.ones(w) / w
    pad = (w // 2, w - 1 - w // 2)
    sm = np.empty_like(psi_out)
    for a_ in range(psi_out.shape[1]):
        for b_ in range(psi_out.shape[2]):
            sm[:, a_, b_] = np.convolve(np.pad(psi_out[:, a_, b_], pad, mode="edge"), ker, mode="valid")
    return sm


def predict_shot(d, models):
    """-> (psi (T, nZ, nR) physical, info per frame)."""
    g = models.geom
    shot = Shot(d, models)
    tgt = position.axis_target(d, g)
    shot.shapes = models.head.predict_shot(d, position.prepass(shot, tgt[:, 0]))
    z_bal, prepass = position.balance_z(shot, tgt[:, 0])
    if np.isfinite(z_bal):
        target = (lambda k: (float(tgt[k, 0]), float(z_bal)))
    else:
        target = (lambda k: (float(tgt[k, 0]), float(tgt[k, 1])))

    gtab = diffusion.from_prepass(d, g, *prepass, models.flux_model) if prepass else None

    def presc(k):
        if gtab is None:
            return None
        gg, Ie, Te, ne = gtab
        if not np.isfinite(gg[k]).all():
            return None
        gi = np.maximum(gg[k], 0.02)
        if np.isfinite(Ie[k]).all():
            Gc = np.concatenate([np.maximum.accumulate(np.clip(Ie[k], 0.0, 1.0)), [1.0]])
        else:
            Gc = P.cumulative(gi)
        return dict(Gc=Gc, prescribe=bool(np.isfinite(shot.shapes[k]).all()), density=models.dens,
                    tab=density.arg_tables(gi, Te[k], ne[k]))

    psi, info, _ = shot.solve(np.arange(len(d["times"])), target, presc=presc, main=True, guard=models.guard)
    return psi, info


def emit(d, psi, info):
    """The stored float32 maps and the gap-filled q95 / betaN, exactly as written into a submission part."""
    stored = np.stack([D.to_stored(d, p) for p in psi]).astype("float32")
    q = np.array([r["q95"] for r in info], "float32")
    b = np.array([r["betaN"] for r in info], "float32")
    for arr in (q, b):
        readout.fill_gaps(arr)
    return stored, q, b
