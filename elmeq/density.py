"""The learned constitutive density (artifacts/models/density.npz): flux-function multipliers on the prescribed
p' and FF' parts of the plasma current,

    j = j_p' exp(u) + j_FF' exp(v),   (u, v) = U_MAX tanh(MLP(psi_n, g, T_e/T_e0, n_e/n_e0) / U_MAX),

tied (u = v) and renormalised to the frame's own prescribed total ("base" closure): the density only
redistributes current.  Arguments from the frame's diffusion g and the pre-pass Thomson mapping.
"""
from __future__ import annotations

import numpy as np

from . import machine as M
from .profiles import XL

U_MAX = 1.0


def load_model(path=f"{M.MODELS}/density.npz"):
    d = np.load(path)
    return {k: np.asarray(d[k], float) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}


def _mlp(P, F):
    sp = lambda z: np.logaddexp(0.0, z)
    h = sp(F @ P["W1"] + P["b1"]); h = sp(h @ P["W2"] + P["b2"])
    o = h @ P["W3"] + P["b3"]
    o = np.stack([o[..., 0], o[..., 0]], -1)
    return U_MAX * np.tanh(o / U_MAX)


def _features(x, tab):
    xc = np.clip(x, 0.0, 1.0)
    return np.stack([2 * xc - 1, np.interp(xc, XL, tab[0]) - 1.0, 2 * np.interp(xc, XL, tab[1]) - 1,
                     2 * np.interp(xc, XL, tab[2]) - 1], -1)


def arg_tables(g19, Te19, ne19):
    """(3, 19) argument table (g, T_e/T_e0, n_e/n_e0), or None when not finite."""
    g19, Te19, ne19 = (np.asarray(a, float) for a in (g19, Te19, ne19))
    if not (np.isfinite(g19).all() and np.isfinite(Te19).all() and np.isfinite(ne19).all()):
        return None
    if Te19[0] <= 0 or ne19[0] <= 0:
        return None
    return np.stack([g19, Te19 / Te19[0], ne19 / ne19[0]])


def correct_current(P, Adm, th, xn, tab, dA):
    """Plasma load on the pl_mask nodes [A] of the density at the iterate's psi_n; None if degenerate."""
    Mh = Adm.shape[1] // 2
    uv = _mlp(P, _features(xn, tab))
    j = (Adm[:, :Mh] @ th[:Mh]) * np.exp(uv[:, 0]) + (Adm[:, Mh:] @ th[Mh:]) * np.exp(uv[:, 1])
    tot = float(j.sum() * dA)
    if not np.isfinite(tot) or tot == 0.0:
        return None
    base = float((Adm @ th).sum() * dA)
    return j * dA * (base / tot)
