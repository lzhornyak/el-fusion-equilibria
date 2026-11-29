"""Scalars from our own map.

  q95    contour integral F/(2 pi) \\oint dl / (R |grad psi|) on the psi_n = 0.95 surface;
  betaN  200 mu0 r_ion <p_e> a / (B0 Ip[MA]), <p_e> the volume average of Thomson p_e mapped on our psi_n.
"""
from __future__ import annotations

import numpy as np

from . import gs
from . import machine as M
from . import profiles as P


def closed_contour(psi, geom, level):
    """(R, Z) of the longest closed contour of psi at `level` enclosing the axis (maximum on the plasma domain)."""
    from matplotlib.path import Path as _Path
    from skimage.measure import find_contours
    nz, nr = psi.shape
    ia = int(np.argmax(np.where(geom.pl_mask & gs.domain_mask(geom), psi, -np.inf)))
    axis = (geom.R[ia % nr], geom.Z[ia // nr])
    best, best_len = None, 0.0
    for c in find_contours(psi, level):
        R = np.interp(c[:, 1], np.arange(nr), geom.R)
        Z = np.interp(c[:, 0], np.arange(nz), geom.Z)
        if np.hypot(R[0] - R[-1], Z[0] - Z[-1]) > 2 * geom.hR:
            continue
        if len(R) < 4 or not _Path(np.column_stack([R, Z])).contains_point(axis):
            continue
        L = float(np.sum(np.hypot(np.diff(R), np.diff(Z))))
        if L > best_len:
            best, best_len = (R, Z), L
    return best


def contour_q(psi, geom, level, F):
    """F/(2 pi) \\oint dl/(R |grad psi|) on the longest closed contour at `level` enclosing the axis."""
    best = closed_contour(psi, geom, level)
    if best is None:
        return np.nan
    pz, pr = np.gradient(psi, geom.Z, geom.R)
    gmag = np.hypot(pr, pz)
    R, Z = best
    gi = P.bilin_at(gmag, geom, R, Z)
    dl = np.hypot(np.diff(R), np.diff(Z))
    Rm = 0.5 * (R[1:] + R[:-1])
    gm = np.maximum(0.5 * (gi[1:] + gi[:-1]), 1e-12)
    return float(F / (2 * np.pi) * np.sum(dl / (Rm * gm)))


def _pvol(psi, d, k, geom, ab):
    """Volume-averaged Thomson p_e on our psi_n (monotone in psi_n, zero beyond the last chord)."""
    ts = P.thomson_points(d, k)
    if ts is None:
        return np.nan
    Rc, Zc, pe = ts
    xn = P.psi_norm(P.bilin_at(psi, geom, Rc, Zc), *ab)
    m = np.isfinite(xn) & (xn >= 0) & (xn <= 1.05) & np.isfinite(pe) & (pe > 0)
    if m.sum() < 6:
        return np.nan
    o = np.argsort(xn[m])
    x, pp = xn[m][o], pe[m][o]
    xg = P.psi_norm(psi, *ab)
    reg = (xg >= 0) & (xg <= 1) & geom.pl_mask
    if reg.sum() < 20:
        return np.nan
    RG, _ = np.meshgrid(geom.R, geom.Z)
    dV = 2 * np.pi * RG * geom.hR * geom.hZ
    pg = np.interp(np.clip(xg[reg], 0, 1), x, pp, left=pp[0], right=0.0)
    return float((pg * dV[reg]).sum() / dV[reg].sum())


def q95_betaN(psi, geom, d, k, ab):
    """q95 and betaN of one map (physical psi, (psi_a, psi_b) of that map); NaN where undefined."""
    out = dict(q95=np.nan, betaN=np.nan)
    F0 = M.f0_scale(geom.tag) * float(d["Itf"][k])
    Ip = float(d["Ip"][k])
    if not np.isfinite(F0) or F0 == 0.0:
        return out
    pa, pb = ab
    if not (np.isfinite(pa) and np.isfinite(pb) and pa > pb):
        return out
    lc = closed_contour(psi, geom, pa + 0.999 * (pb - pa))
    if lc is None:
        return out
    R = np.asarray(lc[0])
    a_ = 0.5 * (R.max() - R.min())
    R0 = 0.5 * (R.max() + R.min())
    if not (np.isfinite(a_) and a_ > 0 and R0 > 0):
        return out
    B0 = abs(F0) / max(R0, 1e-6)
    q = contour_q(psi, geom, pa + 0.95 * (pb - pa), abs(F0))
    out["q95"] = float(abs(q)) if np.isfinite(q) else np.nan
    pv = _pvol(psi, d, k, geom, ab)
    if np.isfinite(pv):
        out["betaN"] = float(200.0 * M.MU0 * M.r_ion(geom.tag) * pv * a_ / (B0 * abs(Ip) / 1e6))
    return out


def shrink(info, key, lam):
    """Shrink a per-shot scalar series toward its median: c + lam (v - c) (>= 3 finite values)."""
    v = np.array([r[key] for r in info], float)
    ok = np.isfinite(v)
    if ok.sum() < 3:
        return
    c = float(np.median(v[ok]))
    for r, nv in zip(info, c + lam * (v - c)):
        r[key] = float(nv)


def fill_gaps(arr):
    """In place: NaN entries of a per-shot series by linear interpolation in frame index."""
    ok = np.isfinite(arr)
    if ok.all():
        return arr
    if not ok.any():
        arr[:] = 0.0
        return arr
    x = np.arange(len(arr))
    arr[~ok] = np.interp(x[~ok], x[ok], arr[ok])
    return arr
