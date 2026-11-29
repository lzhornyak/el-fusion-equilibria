"""The plasma source: flux-function basis for p'(psi_n) and FF'(psi_n), the Ip closure, the shape
values of the profile head (head.py) and the enclosed-current prescription.

j_phi = f1(x) R^p1 + f2(x) R^p2 / mu0 with the law's source exponents (p1, p2) from artifacts/law/law.json
(M.law_constants; Grad-Shafranov's p' and FF' blocks at (1, -1)), each block a linear combination of the mollified
basis x^k (1 - x) (k < K) plus one pedestal column; theta = (first-block coefficients, second-block coefficients).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import machine as M

MU0 = M.MU0
XMAX = 1.6
NX = 2048
E_CHARGE = 1.602176634e-19
K = 10
SOLVE_EPS = 0.005
MEAN_SHAPE = f"{M.MODELS}/mean_shape.npz"


def _sigmoid(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))


@dataclass(frozen=True, eq=False)
class Profiles:
    x: np.ndarray
    b: np.ndarray

    @property
    def n_basis(self):
        return self.b.shape[1]


def make_profiles(eps, x_ped=0.95, w_ped=0.04):
    x = np.linspace(0.0, XMAX, NX)
    cols = [x ** k * (1.0 - x) for k in range(K)]
    cols.append(-0.5 / w_ped / np.cosh((x_ped - x) / w_ped) ** 2)
    b = np.stack(cols, 1)
    b = b * _sigmoid((1.0 - x) / eps)[:, None]
    return Profiles(x=x, b=b)


def _cols(prof, tab, xq):
    x = prof.x
    f = (np.asarray(xq, float) - x[0]) / (x[1] - x[0])
    f = np.clip(f, 0.0, len(x) - 1 - 1e-9)
    i = f.astype(np.intp)
    a = (f - i)[..., None]
    return (1.0 - a) * tab[i] + a * tab[i + 1]


def psi_norm(psi, psi_a, psi_b):
    return (psi - psi_a) / (psi_b - psi_a)


_PL_R: dict = {}


def plasma_R(geom):
    if geom.tag not in _PL_R:
        v = np.meshgrid(geom.R, geom.Z)[0][geom.pl_mask]
        v.flags.writeable = False
        _PL_R[geom.tag] = v
    return _PL_R[geom.tag]


def plasma_design(prof, psi, geom, psi_ab):
    """(n_plasma, 2M) design matrix: j_phi at the plasma nodes = A @ theta."""
    xn = psi_norm(psi[geom.pl_mask], psi_ab[0], psi_ab[1])
    R = plasma_R(geom)
    bb = _cols(prof, prof.b, np.clip(xn, 0.0, XMAX - 1e-9))
    k = M.law_constants()
    return np.concatenate([bb * (R ** k["p1"])[..., None], bb * (R ** k["p2"] / MU0)[..., None]], -1)


def nodal_current(theta, geom, dA, A):
    out = np.zeros(geom.shape)
    out[geom.pl_mask] = (A @ theta) * dA
    return out


def bilin_at(f, geom, R, Z):
    ir = np.clip(np.searchsorted(geom.R, R) - 1, 0, len(geom.R) - 2)
    iz = np.clip(np.searchsorted(geom.Z, Z) - 1, 0, len(geom.Z) - 2)
    a = (R - geom.R[ir]) / geom.hR
    b = (Z - geom.Z[iz]) / geom.hZ
    return ((1 - a) * (1 - b) * f[iz, ir] + a * (1 - b) * f[iz, ir + 1]
            + (1 - a) * b * f[iz + 1, ir] + a * b * f[iz + 1, ir + 1])


def thomson_points(d, k):
    """Frame k's Thomson (R, Z, p_e [Pa]) over core + edge, valid chords only; None if none."""
    out = []
    for kind in ("core", "edge"):
        Te, ne = d.get(f"{kind}_Te"), d.get(f"{kind}_ne")
        if Te is None or ne is None:
            continue
        R = np.asarray(d.get(f"{kind}_R", []), float)
        Z = np.asarray(d.get(f"{kind}_Z", []), float)
        n = Te.shape[1]
        if len(R) != n or len(Z) != n:
            continue
        pe = np.asarray(Te[k], float) * np.asarray(ne[k], float) * E_CHARGE
        ok = np.isfinite(pe) & (pe > 0) & np.isfinite(R) & np.isfinite(Z)
        if ok.any():
            out.append((R[ok], Z[ok], pe[ok]))
    if not out:
        return None
    return tuple(np.concatenate(x) for x in zip(*out))


def scale_to_ip(theta, geom, dA, Ip, A, clip=(0.5, 2.0)):
    """Ip closure: theta rescaled to the plasma current."""
    tot = float(nodal_current(theta, geom, dA, A).sum())
    if tot == 0:
        return theta
    return theta * float(np.clip(Ip / tot, clip[0], clip[1]))


GRID = np.linspace(0.02, 0.98, 12)


def _bsub(prof):
    return np.stack([np.interp(GRID, prof.x, prof.b[:, j]) for j in range(prof.n_basis)], 1)


def fn_to_theta(prof, y, ridge=1e-6):
    """Shape-function values (p' and FF' on GRID, 24) -> theta in `prof`'s basis (ridged least squares)."""
    B = _bsub(prof); Mp = prof.n_basis; n = B.shape[0]
    G = B.T @ B; G = G + ridge * np.trace(G) / Mp * np.eye(Mp)
    P = np.linalg.solve(G, B.T)
    y = np.asarray(y, float)
    return np.concatenate([(P @ y[:, :n].T).T, (P @ y[:, n:].T).T], 1)


def manifold_mean():
    """Fleet-mean profile shape (theta / Ip): the shape of the profile head's feature pre-pass."""
    return fn_to_theta(make_profiles(SOLVE_EPS), np.load(MEAN_SHAPE)["mean"][None])[0]


def thomson_pe(d, kind):
    """(T_e n_e, R, Z) of one Thomson system (T_e n_e ~ p_e, without the e factor), R / Z NaN-filled or resized
    to the channel count; None if absent."""
    Te, ne = d.get(f"{kind}_Te"), d.get(f"{kind}_ne")
    if Te is None or ne is None:
        return None
    R = np.asarray(d.get(f"{kind}_R", []), float)
    Z = np.asarray(d.get(f"{kind}_Z", []), float)
    n = Te.shape[1]
    if len(R) != n:
        R = np.full(n, np.nan) if len(R) == 0 else np.resize(R, n)
    if len(Z) != n:
        Z = np.full(n, np.nan) if len(Z) == 0 else np.resize(Z, n)
    return Te * ne, R, Z


XL = np.linspace(0.05, 0.95, 19)
XC = np.concatenate([XL, [1.0]])
W_IND = 0.01


def cumulative(g19):
    """g = (dI/dpsi_n)/Ip on the 19 levels -> Gc on XC with Gc(1) = 1 (flat inside 0.05, linear edge)."""
    sl = (g19[-1] - g19[-2]) / (XL[-1] - XL[-2])
    xx = np.concatenate([[0.0], XL, [1.0]])
    gg = np.concatenate([[g19[0]], g19, [max(g19[-1] + sl * (1 - XL[-1]), 0.0)]])
    xf = np.linspace(0, 1, 401); gf = np.interp(xf, xx, gg)
    cf = np.concatenate([[0.0], np.cumsum(0.5 * (gf[1:] + gf[:-1]) * np.diff(xf))])
    cf /= cf[-1]
    return np.interp(XC, xf, cf)


def prescribe(prof, th_chain, Adm, xn, dA, Ip, Gc):
    """FF' block such that the soft-binned enclosed current matches Ip * Gc on XC; the p' block is kept.
    Falls back to the chain's theta when the solve is not trustworthy."""
    Mp = prof.n_basis
    W = 0.5 * (1.0 + np.tanh(0.5 * (XC[:, None] - xn[None, :]) / W_IND))
    W[-1] = 1.0
    Cp = W @ (Adm[:, :Mp] * dA); Cf = W @ (Adm[:, Mp:] * dA)
    tgt = Ip * Gc.copy(); tgt[-1] = Ip
    thp = th_chain[:Mp]; thf0 = th_chain[Mp:]
    w = np.ones(len(XC)); w[-1] = 3.0
    rhs = tgt - Cp @ thp
    Cw = Cf * w[:, None]; rw = rhs * w
    G = Cw.T @ Cw; lam = 1e-5 * np.trace(G) / Mp
    thf = np.linalg.solve(G + lam * np.eye(Mp), Cw.T @ rw + lam * thf0)
    fit = float(np.linalg.norm(Cf @ thf - rhs) / max(np.linalg.norm(tgt), 1e-30))
    out = np.concatenate([thp, thf])
    tot = float((Adm @ out).sum() * dA)
    if not np.isfinite(out).all() or not (0.8 * Ip < tot < 1.25 * Ip) or fit > 0.05:
        return th_chain
    return out
