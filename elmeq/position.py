"""Plasma position: the radial target from Thomson, the vertical setpoint from force balance.

  R target   Thomson p_e centroid per frame (smoothed, gap-filled; DIII-D: offset + ridge-head calibration).
  Z          one setpoint per shot: solve a strided frame subset pinned at each grid Z and take the argmin, on a
             481-point linear interpolation of the grid, of the summed squared residual vertical control amplitude
             cr over the frames.
"""
from __future__ import annotations

import numpy as np

from . import machine as M
from . import profiles as P

SCAN_STRIDE = 4
SCAN_IP_FRAC = 0.6
Z_EXTENT = 0.21
SMOOTH_FRAMES = 3


def _centroid(w, x, frac=0.5):
    w = np.asarray(w, float)
    x = np.asarray(x, float)
    ok = np.isfinite(w) & np.isfinite(x) & (w > 0)
    if ok.sum() < 3:
        return np.nan
    w, x = w[ok], x[ok]
    m = w >= frac * w.max()
    if m.sum() < 2:
        m = w >= 0.3 * w.max()
    if m.sum() < 2 or w[m].sum() <= 0:
        return np.nan
    return float((w[m] * x[m]).sum() / w[m].sum())


def _centroid_p2(w, x):
    """p^2-weighted centroid over every valid chord: weights the core where nested surfaces' midplane centres
    approach the magnetic axis (the plain p-weighted centroid is pulled inboard by the Shafranov shift's radial
    decay), with a smooth taper instead of the half-max cut's chord flicker."""
    w = np.asarray(w, float)
    x = np.asarray(x, float)
    ok = np.isfinite(w) & np.isfinite(x) & (w > 0)
    if ok.sum() < 3:
        return np.nan
    w2 = (w[ok] / w[ok].max()) ** 2
    return float((w2 * x[ok]).sum() / w2.sum())


def _pick(d, coord):
    """The Thomson system with the widest spread in `coord`: (kind, p, x) or None."""
    best, best_spread = None, 0.0
    for kind in ("core", "edge"):
        got = P.thomson_pe(d, kind)
        if got is None:
            continue
        pe, R, Z = got
        x = R if coord == "R" else Z
        if not np.isfinite(x).any():
            continue
        spread = float(np.nanmax(x) - np.nanmin(x))
        if spread > best_spread:
            best, best_spread = (kind, pe, x), spread
    return best if best_spread > 1e-3 else None


def _head_features(d):
    """Per-frame features of the DIII-D axis head, as defined when it was trained: Ip [MA], then per coordinate
    (R, Z) the half-max p_e (width, peakedness, fraction of chords; no fallback threshold, unlike _centroid), the
    coil currents [MA], 1."""
    n = len(d["times"])
    got = {c: _pick(d, c) for c in "RZ"}
    out = []
    for k in range(n):
        f = [float(d["Ip"][k]) / 1e6]
        for c in "RZ":
            g_ = got[c]
            if g_ is None:
                f += [0.0, 0.0, 0.0]
                continue
            _, pe, x = g_
            w = np.asarray(pe[k], float)
            ok = np.isfinite(w) & np.isfinite(x) & (w > 0)
            if ok.sum() < 3:
                f += [0.0, 0.0, 0.0]
                continue
            w, xx = w[ok], np.asarray(x)[ok]
            m = w >= 0.5 * w.max()
            cen = (w[m] * xx[m]).sum() / w[m].sum()
            f += [float(np.sqrt((w[m] * (xx[m] - cen) ** 2).sum() / w[m].sum())),
                  float(w.max() / max(w.mean(), 1e-30)), float(m.sum()) / len(w)]
        out.append(f + list(np.asarray(d["I"][k], float) / 1e6) + [1.0])
    return np.asarray(out, float)


def axis_target(d, geom, calibrated=True):
    """(n, 2) target (R, Z) per frame: Thomson centroid, gap-filled, SMOOTH_FRAMES box-smoothed; Z only
    where a Thomson system has vertical spread (else 0); the machine's calibration (offset, then head) applied
    if `calibrated`.
    The radial estimator is the machine's r_est: "halfmax" (half-max p_e centroid) or "pe2" (p_e^2-weighted)."""
    cfg = M.MACHINES[geom.tag]
    r_est = cfg["r_est"]
    t = np.asarray(d["times"], float)
    n = len(t)
    raw = np.full((n, 2), np.nan)
    picks = {c: _pick(d, c) for c in "RZ"}
    for j, coord in enumerate("RZ"):
        got = picks[coord]
        if got is None:
            continue
        _, pe, x = got
        cen = _centroid_p2 if (coord == "R" and r_est == "pe2") else _centroid
        for k in range(n):
            raw[k, j] = cen(pe[k], x)
    ser = np.empty_like(raw)
    fb = M.plasma_centroid(geom)
    for j in range(2):
        v = raw[:, j]
        ok = np.isfinite(v)
        if not ok.any():
            ser[:, j] = fb[j]
            continue
        v = np.interp(t, t[ok], v[ok])
        w = SMOOTH_FRAMES
        v = np.convolve(np.pad(v, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
        ser[:, j] = v
    if calibrated and cfg["axis_calibration"]:
        with np.load(cfg["axis_calibration"]) as z:
            ser = ser - np.array([float(z["dR"]), float(z["dZ"])])[None, :]
            ser = ser - (_head_features(d) / z["scale"]) @ z["W"]
    if picks["Z"] is None:
        ser[:, 1] = 0.0
    ser[:, 1] = np.where(np.isfinite(ser[:, 1]), ser[:, 1], 0.0)
    return ser


def z_grid(geom):
    hz = float(abs(geom.Z[1] - geom.Z[0]))
    n = int(np.ceil(2 * Z_EXTENT / hz)) + 1
    n += (n % 2 == 0)
    return tuple(round(float(v), 6) for v in np.linspace(-Z_EXTENT, Z_EXTENT, n))


def prepass(shot, R, guard=False):
    """The scan frames solved pinned at (R, Z = 0): (frames, maps, info), None if no frame passes the Ip cut.
    `shot.solve` runs the frame pass (with its profile-head guard if `guard`); `R` (n,) is the radial pin per frame."""
    d = shot.d
    n = len(d["times"]); ip = np.abs(np.asarray(d["Ip"], float))
    ipk = float(np.nanmax(ip)) if np.isfinite(ip).any() else 0.0
    fr = np.array([k for k in range(0, n, SCAN_STRIDE) if ip[k] > SCAN_IP_FRAC * ipk])
    if len(fr) == 0:
        return None
    psi, info, _ = shot.solve(fr, lambda k: (float(R[k]), 0.0) if np.isfinite(R[k]) else None, guard=guard)
    return fr, psi, info


def balance_z(shot, R):
    """Shot-level Z setpoint.  `shot.solve` runs the frame pass; `R` (n,) is the radial pin per frame.
    Returns (z, prepass): the Z = 0 pre-pass (frames, maps, info) is the geometry source of the current
    diffusion (None if no frame passes the Ip cut)."""
    n = len(shot.d["times"])
    pp = prepass(shot, R, guard=shot.mo.guard)
    if pp is None:
        return np.nan, None
    fr, _, info_R = pp
    Rs = np.array([i["ax_R"] for i in info_R], float)
    okR = np.isfinite(Rs)
    if okR.sum() >= 3:
        Rfull = np.full(n, np.nan); Rfull[fr[okR]] = Rs[okR]
        R = np.where(np.isfinite(Rfull), Rfull, np.interp(np.arange(n), fr[okR], Rs[okR]))

    grid = np.asarray(z_grid(shot.mo.geom), float)
    CR = np.full((len(grid), len(fr)), np.nan)
    prev = None
    for j, z0 in enumerate(grid):
        pin = (lambda k, z0=z0: (float(R[k]), float(z0)) if np.isfinite(R[k]) else None)
        _, info, prev = shot.solve(fr, pin, seeds=prev)
        CR[j] = [i["cr"] for i in info]
    ok = np.isfinite(CR).all(0)
    if ok.sum() == 0:
        return np.nan, pp
    zf = np.linspace(grid[0], grid[-1], 481)
    S = np.zeros_like(zf)
    for i in np.flatnonzero(ok):
        S += np.interp(zf, grid, CR[:, i]) ** 2
    return float(zf[int(np.argmin(S))]), pp
