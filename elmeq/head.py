"""The profile head: per-frame profile shape theta / Ip from dimensionless properties of the plasma itself, read off a
pre-pass solved on the fleet-mean shape (position.prepass): its boundary's own size and shape, the vacuum field and
plasma current in Shafranov units, Thomson T_e, n_e on its flux surfaces (diffusion.surfaces).  Nothing machine-
specific enters, so the DIII-D-trained head reads a MAST plasma by what it is.
"""
from __future__ import annotations

import numpy as np

from . import diffusion, gs, readout
from . import machine as M
from . import profiles as P

MU0 = M.MU0
E = P.E_CHARGE
EDGE = 0.995
XL = P.XL


def _geometry(psi, geom):
    """(R0, Z0, a, kappa, delta_u, delta_l, L_pol) of the psi_n = EDGE contour; None if there is none."""
    pa, pb = gs.flux_bounds(psi, geom)[:2]
    c = readout.closed_contour(psi, geom, pa + EDGE * (pb - pa))
    if c is None:
        return None
    R, Z = c
    a = 0.5 * (R.max() - R.min()); R0 = 0.5 * (R.max() + R.min())
    return (R0, 0.5 * (Z.max() + Z.min()), a, (Z.max() - Z.min()) / (2 * a), (R0 - R[np.argmax(Z)]) / a,
            (R0 - R[np.argmin(Z)]) / a, float(np.sum(np.hypot(np.diff(R), np.diff(Z)))))


_GR: dict = {}


def _dpsi_dR(geom, I, R, Z):
    """Vacuum d psi / dR at (R, Z) for coil currents I."""
    if geom.tag not in _GR:
        _GR[geom.tag] = np.gradient(geom.G_coil, geom.R, axis=2)
    Gr = _GR[geom.tag]
    return float(sum(I[c] * P.bilin_at(Gr[c], geom, R, Z) for c in range(len(I))))


def _vol_avg(x, V, Vt):
    """Volume average of x on XL given V on XL and the total volume Vt."""
    return (x[0] * V[0] + np.trapezoid(x, V) + x[-1] * (Vt - V[-1])) / Vt


FEATURES = ("lam", "qcyl", "bpe", "fgw", "ipfrac", "kappa", "du", "dl")


def features(d, geom, pp):
    """(n, 8) per frame, geometry from the nearest pre-pass map (R0, a, kappa, delta of its psi_n = EDGE contour),
    everything else the frame's own; NaN where the pre-pass has no usable map (all frames if pp is None):
      lam     beta_p + l_i / 2 by Shafranov's vertical field, B_v = mu0 Ip / (4 pi R0) (ln(8 R0 / (a sqrt kappa)) - 3/2
              + beta_p + l_i / 2), B_v the coils' vacuum field at the boundary's centre
      qcyl    log10 cylindrical safety factor pi a^2 (1 + kappa^2) F / (mu0 R0^2 Ip), F from the TF current
      bpe     log10 electron beta_poloidal, volume-averaged T_e n_e on the flux surfaces over B_p = mu0 Ip / L_pol
      fgw     log10 Greenwald fraction of the volume-averaged n_e
      ipfrac  Ip over the shot's peak (the discharge phase)
      kappa, du, dl  elongation and upper / lower triangularity of the boundary"""
    n = len(d["times"])
    out = np.full((n, len(FEATURES)), np.nan)
    surf = diffusion.surfaces(d, geom, *pp) if pp is not None else None
    if surf is None:
        return out
    geo = {j: _geometry(np.asarray(pp[1][j], float), geom) for j in np.unique(surf["map"])}
    Ip = np.asarray(d["Ip"], float); aIp = np.maximum(np.abs(Ip), 1e3)
    I = np.asarray(d["I"], float); F = surf["F"]
    out[:, 4] = np.abs(Ip) / np.nanmax(np.abs(Ip))
    nx = len(XL)
    for k in range(n):
        g = geo[surf["map"][k]]
        if g is None:
            continue
        R0, Z0, a, kap, du, dl, L = g
        Bz = _dpsi_dR(geom, I[k], R0, Z0) / R0
        out[k, 0] = -Bz * 4 * np.pi * R0 / (MU0 * Ip[k]) - (np.log(8 * R0 / (a * np.sqrt(kap))) - 1.5)
        out[k, 1] = np.log10(np.pi * a * a * (1 + kap ** 2) * F[k] / (MU0 * R0 ** 2 * aIp[k]))
        out[k, 5:8] = kap, du, dl
        Te, ne = surf["Te"][k], surf["ne"][k]
        V, Vt = surf["s_vol"][k, :nx], surf["s_vol"][k, nx + 1]
        if np.isfinite(Te).all() and np.isfinite(ne).all() and np.isfinite(V).all() and np.isfinite(Vt):
            out[k, 2] = np.log10(2 * MU0 * _vol_avg(E * Te * ne, V, Vt) / (MU0 * aIp[k] / L) ** 2)
            out[k, 3] = np.log10(_vol_avg(ne, V, Vt) / 1e20 / (aIp[k] / 1e6 / (np.pi * a * a)))
    return out


def _mlp(m, X):
    Z = (X - m["mu"]) / m["sd"]
    h = np.where(np.isfinite(Z), Z, 0.0)
    for i in range(1, m["depth"] + 1):
        h = np.logaddexp(0.0, h @ m[f"W{i}"] + m[f"b{i}"])
    o = m["depth"] + 1
    return m["c"] + m["s"] * np.tanh(h @ m[f"W{o}"] + m[f"b{o}"])


class ProfileHead:
    """Per-frame profile shape theta / Ip: an MLP (softplus hidden layers) on standardised features -> the 24 shape
    values on profiles.GRID, each bounded as c + s tanh(.) around the DIII-D fit range; names, weights, input
    statistics and (c, s) in artifacts/models/profile_head.npz."""

    def __init__(self, geom, path=f"{M.MODELS}/profile_head.npz"):
        with np.load(path) as z:
            self.m = {k: z[k] for k in z.files}
        assert tuple(str(s) for s in self.m["names"]) == FEATURES, f"{path}: features {self.m['names']}"
        self.m["depth"] = len([k for k in self.m if k.startswith("W")]) - 1
        self.geom, self.basis = geom, P.make_profiles(P.SOLVE_EPS)

    def predict_shot(self, d, pp):
        """(n, 2M) theta / Ip for every frame from the feature pre-pass pp (position.prepass on the fleet mean)."""
        return P.fn_to_theta(self.basis, _mlp(self.m, features(d, self.geom, pp)))
