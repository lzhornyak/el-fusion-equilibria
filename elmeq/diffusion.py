"""Flux-space current profile from 1-D resistive current diffusion since breakdown (the ELM object).

Per frame, the solve's own pre-pass map supplies the flux-surface geometry (V', <|grad psi|^2/R^2>, <1/R^2>,
...) and Thomson on those surfaces supplies T_e, n_e.  The enclosed current I(rho, t) then diffuses from
breakdown under Ohm's law with a Sauter-Spitzer resistivity times the learned resistivity multiplier (softplus of
a linear model, artifacts/models/resistivity.json), plus the parameter-free Redl bootstrap source where Thomson
measures the profile.  Formulas: O. Sauter, C. Angioni and Y.R. Lin-Liu, Phys. Plasmas 6 (1999) 2834, erratum 9
(2002) 5140 (neoclassical conductivity); A. Redl et al., Phys. Plasmas 28 (2021) 022502 (bootstrap current).  The
ELM root step (elmeq.elm1d, Radau, Rayleigh dissipation) integrates it; the read-out is g = (dI/dpsi_n)/Ip and the
enclosed current I(psi_n)/Ip on the diffusion's own flux.
"""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np

from . import gs
from . import data as D, machine as M
from .elm1d import Axis, Integrator, State1D
from .profiles import E_CHARGE, XL

jax.config.update("jax_default_matmul_precision", "highest")

MU0 = M.MU0
XL_FINE = np.array([0.98, 0.995])
SKEYS = ["Vp", "inv_R2", "Rav", "Rin", "Rout", "vol", "int_dl_R2Bp", "gradpsi2_R2"]
N_MAX = 8192


def load_resistivity_model(path=f"{M.MODELS}/resistivity.json"):
    with open(path) as f:
        return json.load(f)


def _contour(psin, geom, lv, ra, za):
    from skimage import measure
    best = None
    for c in measure.find_contours(psin, lv):
        zz = np.interp(c[:, 0], np.arange(len(geom.Z)), geom.Z)
        rr = np.interp(c[:, 1], np.arange(len(geom.R)), geom.R)
        if np.hypot(rr[0] - rr[-1], zz[0] - zz[-1]) > 0.02:
            continue
        if not (rr.min() < ra < rr.max() and zz.min() < za < zz.max()):
            continue
        if best is None or len(rr) > len(best[0]):
            best = (rr, zz)
    return best


def surf_stats(psi, geom, pab, levels):
    """Flux-surface averages on closed psi_n contours enclosing the axis."""
    from scipy.interpolate import RegularGridInterpolator as RGI
    pa, pb = pab
    psin = (pa - psi) / (pa - pb)
    dR = np.gradient(psi, geom.R, axis=1); dZ = np.gradient(psi, geom.Z, axis=0)
    fR = RGI((geom.Z, geom.R), dR, bounds_error=False, fill_value=None)
    fZ = RGI((geom.Z, geom.R), dZ, bounds_error=False, fill_value=None)
    iz, ir = np.unravel_index(np.argmax(np.where(geom.pl_mask, psi, -np.inf)), psi.shape)
    ra, za = geom.R[ir], geom.Z[iz]
    S = {k: np.full(len(levels), np.nan) for k in SKEYS}
    for i, lv in enumerate(levels):
        c = _contour(psin, geom, lv, ra, za)
        if c is None:
            continue
        rr, zz = c
        rm = 0.5 * (rr + np.roll(rr, -1)); zm = 0.5 * (zz + np.roll(zz, -1))
        dl = np.hypot(np.roll(rr, -1) - rr, np.roll(zz, -1) - zz)
        g = np.hypot(fR(np.stack([zm, rm], 1)), fZ(np.stack([zm, rm], 1)))
        Bp = np.maximum(g / rm, 1e-9)
        w = dl / Bp; W = w.sum()
        S["Vp"][i] = 2 * np.pi * W
        S["inv_R2"][i] = np.sum(w / rm ** 2) / W
        S["Rav"][i] = np.sum(w * rm) / W
        S["gradpsi2_R2"][i] = np.sum(w * g ** 2 / rm ** 2) / W
        S["int_dl_R2Bp"][i] = np.sum(dl / (rm ** 2 * Bp))
        S["Rin"][i], S["Rout"][i] = rr.min(), rr.max()
        a2 = 0.5 * np.sum(rr * np.roll(zz, -1) - np.roll(rr, -1) * zz)
        cr = np.sum((rr + np.roll(rr, -1)) * (rr * np.roll(zz, -1) - np.roll(rr, -1) * zz)) / (6 * a2)
        S["vol"][i] = 2 * np.pi * cr * abs(a2)
    return S


def thomson_on_surfaces(d, k, psi, geom, psi_ab, levels):
    """Frame k's Thomson T_e, n_e on psi_n levels of `psi` (monotone isotonic fits); None if < 8 chords."""
    from scipy.interpolate import RegularGridInterpolator
    from sklearn.isotonic import IsotonicRegression
    pa, pb = psi_ab
    f = RegularGridInterpolator((geom.Z, geom.R), psi, bounds_error=False, fill_value=None)
    Rs, Zs, Ts, Ns = [], [], [], []
    for kind in ("core", "edge"):
        Te, ne = d.get(f"{kind}_Te"), d.get(f"{kind}_ne")
        if Te is None:
            continue
        R = np.asarray(d.get(f"{kind}_R", []), float); Z = np.asarray(d.get(f"{kind}_Z", []), float)
        if len(R) != Te.shape[1]:
            continue
        if len(Z) != Te.shape[1]:
            Z = np.zeros(len(R))
        te, nn = np.asarray(Te[k], float), np.asarray(ne[k], float)
        ok = np.isfinite(te) & np.isfinite(nn) & (te > 0) & (nn > 0) & np.isfinite(R)
        Rs.append(R[ok]); Zs.append(Z[ok]); Ts.append(te[ok]); Ns.append(nn[ok])
    if not Rs:
        return None
    R, Z, T, N = (np.concatenate(x) for x in (Rs, Zs, Ts, Ns))
    x = (pa - f(np.stack([Z, R], 1))) / (pa - pb)
    m = np.isfinite(x) & (x < 1.05)
    if m.sum() < 8:
        return None
    irT = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(x[m], T[m])
    irN = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(x[m], N[m])
    return irT.predict(levels), irN.predict(levels)


def _raw_ip_check(ti, ip_raw, tfa, Ipa):
    """The raw Ip trace (on its clock ti) in amperes, and whether it agrees with the EFIT-clock Ip
    (median relative deviation < 5%) -- a quality check, not a time-axis correction."""
    ipr = np.abs(np.where(np.isfinite(ip_raw), ip_raw, 0.0)) * D.KA_TO_A
    r = np.interp(tfa, ti, ipr, left=0, right=0)
    dev = np.median(np.abs(r / np.maximum(Ipa, 1.0) - 1))
    return ipr, bool(dev < 0.05)


def _trapped_fraction(eps):
    eps = np.clip(eps, 1e-6, 0.999)
    return 1.0 - (1.0 - eps) ** 2 / (np.sqrt(1.0 - eps ** 2) * (1.0 + 1.46 * np.sqrt(eps)))


def _node_fields(surf, model):
    """Per-frame surface stats + Thomson -> node fields on the rho grid (bad frames copied from the nearest good
    one), and the good frames; None if fewer than two."""
    NR = model["NR"]; T_SEP = model["T_SEP"]; nl = len(XL)
    rn = np.linspace(0, 1, NR + 1); rc = 0.5 * (rn[1:] + rn[:-1])
    nf = len(surf["t"]); s = lambda k: surf[f"s_{k}"]
    with np.errstate(all="ignore"):
        Vb = s("vol")[:, -1]
        rho_l = np.sqrt(s("vol") / Vb[:, None])
        G_l = s("gradpsi2_R2") * s("Vp") ** 2 / (4 * np.pi * rho_l * Vb[:, None])
        H_l = rho_l * Vb[:, None] * s("inv_R2") / np.pi
        eps_l = (s("Rout") - s("Rin")) / (s("Rout") + s("Rin"))
        F = surf["F"]
        qm_l = F[:, None] * s("int_dl_R2Bp") / (2 * np.pi)
        Te, ne = surf["Te"], surf["ne"]
        good = (np.isfinite(rho_l).all(1) & np.isfinite(G_l).all(1) & np.isfinite(H_l).all(1) & np.isfinite(Te).all(1)
                & np.isfinite(ne).all(1) & np.isfinite(eps_l).all(1) & np.isfinite(qm_l).all(1)
                & (np.nanmin(np.where(np.isfinite(Te), Te, 0), 1) > 0) & np.isfinite(F)
                & np.all(np.diff(rho_l, axis=1) > 0, 1))
    if good.sum() < 2:
        return None
    fk = np.flatnonzero(good)
    A = {k: np.zeros((nf, NR + 1)) for k in ("Gn", "Hn")}
    A.update({k: np.zeros((nf, NR)) for k in ("Hc", "Tc")})
    A.update({k: np.zeros((nf, NR + 1)) for k in ("Tn", "nn", "ftn", "qn", "epn", "Rn", "ir2n")})
    for i in fk:
        r = np.concatenate([[0.0], rho_l[i]]); r[-1] = 1.0
        g_r = G_l[i] / rho_l[i]; h_r = H_l[i] / rho_l[i]
        A["Gn"][i] = rn * np.interp(rn, r, np.concatenate([[g_r[0]], g_r]))
        A["Hn"][i] = rn * np.interp(rn, r, np.concatenate([[h_r[0]], h_r]))
        A["Hc"][i] = rc * np.interp(rc, r, np.concatenate([[h_r[0]], h_r]))
        rt = np.concatenate([[0.0], rho_l[i, :nl], [1.0]])
        te = np.concatenate([[Te[i, 0]], Te[i], [max(T_SEP * Te[i, -1], 10.0)]])
        nn = np.concatenate([[ne[i, 0]], ne[i], [ne[i, -1] * 0.5]])
        A["Tc"][i] = np.exp(np.interp(rc, rt, np.log(np.maximum(te, 5.0))))
        A["Tn"][i] = np.exp(np.interp(rn, rt, np.log(np.maximum(te, 5.0))))
        A["nn"][i] = np.interp(rn, rt, np.maximum(nn, 1e17))
        A["epn"][i] = np.interp(rn, r, np.concatenate([[0.0], eps_l[i]]))
        A["ftn"][i] = _trapped_fraction(np.clip(A["epn"][i], 1e-4, 0.99))
        A["qn"][i] = np.maximum(np.interp(rn, r, np.concatenate([[qm_l[i, 0]], qm_l[i]])), 0.5)
        A["Rn"][i] = np.interp(rn, r, np.concatenate([[s("Rav")[i, 0]], s("Rav")[i]]))
        A["ir2n"][i] = np.interp(rn, r, np.concatenate([[s("inv_R2")[i, 0]], s("inv_R2")[i]]))
    A["rts"] = np.where(good, rho_l[:, nl - 1], np.nan)
    A["rts"] = np.interp(np.arange(nf), fk, A["rts"][fk])
    for k in A:
        for i in range(nf):
            if not good[i]:
                A[k][i] = A[k][fk[np.argmin(np.abs(fk - i))]]
    A["F"] = np.interp(np.arange(nf), fk, F[fk])
    return A, fk


def _time_grid(d, surf, fk, model):
    """The breakdown-to-last-frame time grid: raw Ip before the first EFIT frame, the Thomson T_e0 history
    scaling the pre-phase, and the interpolation / record indices into the node fields."""
    ti, ipraw, tt, Te0r = d["raw_ip_te0"]
    tf = surf["t"] / 1e3
    tfa = np.asarray(d["times"], float) / 1e3; Ipa = np.abs(np.asarray(d["Ip"], float))
    okI = np.isfinite(Ipa); tfa, Ipa = tfa[okI], Ipa[okI]
    ipr, raw_ok = _raw_ip_check(ti, ipraw, tfa, Ipa)
    ipmax = np.nanmax(Ipa)
    t_brk = 0.0
    if raw_ok:
        lo = np.flatnonzero((ipr < 0.02 * ipmax) & (ti < tfa[0]))
        if len(lo):
            tb = float(ti[lo[-1]])
            seg = (ti >= tb) & (ti <= tfa[0])
            jump = np.max(np.abs(np.diff(ipr[seg]))) if seg.sum() > 1 else np.inf
            if jump < 0.1 * ipmax and tb < 0.05:
                t_brk = tb
            else:
                raw_ok = False
    t_brk = min(t_brk, tfa[0] - 0.02)
    dt = float(np.median(np.diff(np.asarray(d["times"], float)))) / 1e3 / float(model["dt_cadence"])
    tg = np.arange(t_brk, tf[-1] + 0.5 * dt, dt)
    Ipg = np.interp(tg, tfa, Ipa)
    pre_ip = tg < tfa[0]
    Ipg[pre_ip] = np.interp(tg[pre_ip], ti, ipr) if raw_ok else Ipa[0] * (tg[pre_ip] - t_brk) / (tfa[0] - t_brk)
    Ipg = np.maximum(Ipg, 1e3)
    t_v = tf[fk]
    j1 = np.clip(np.searchsorted(t_v, tg), 1, len(fk) - 1)
    w = np.clip((tg - t_v[j1 - 1]) / (t_v[j1] - t_v[j1 - 1]), 0.0, 1.0)
    i0, i1 = fk[j1 - 1], fk[j1]
    pre = tg < t_v[0]
    w[pre] = 0.0; i0[pre] = fk[0]; i1[pre] = fk[0]
    Tsc = np.ones(len(tg)); wsh = np.ones(len(tg))
    okT = np.isfinite(Te0r) & (Te0r > 5) & (tt >= t_brk - 0.01) & (tt <= t_v[0] + 0.05)
    if pre.any():
        if okT.sum() >= 3:
            from scipy.ndimage import median_filter
            Tm = median_filter(Te0r[okT], size=min(5, okT.sum()), mode="nearest")
            r0 = float(np.interp(t_v[0], tt[okT], Tm))
            T_pre = np.interp(tg[pre], tt[okT], Tm) / max(r0, 1.0)
            ip_first = np.interp(tt[okT][0], tg, Ipg)
            early = tg[pre] < tt[okT][0]
            T_pre[early] = (Tm[0] / max(r0, 1.0)) * np.interp(tg[pre][early], tg, Ipg) / max(ip_first, 1.0)
        else:
            T_pre = np.interp(tg[pre], tg, Ipg) / max(np.interp(t_v[0], tg, Ipg), 1.0)
        Tsc[pre] = np.clip(T_pre, 0.0, 3.0)
        wsh[pre] = (tg[pre] - t_brk) / max(t_v[0] - t_brk, 1e-6)
    rec = np.clip(np.round((tf - t_brk) / dt).astype(int), 0, len(tg) - 1)
    return dict(tg=tg, Ip=Ipg, i0=i0, i1=i1, w=w, Tsc=Tsc, wsh=wsh, rec=rec)


def prep(d, surf, model):
    """Node fields on the rho grid plus the diffusion's time grid; None if fewer than two good frames."""
    got = _node_fields(surf, model)
    if got is None:
        return None
    A, fk = got
    A.update(_time_grid(d, surf, fk, model))
    return A


def _bootstrap_redl(ne, Te, dne, dTe, q, R, eps, ft, Z):
    """<j_bs B>/F from Redl et al. 2021 (T_i = T_e, n_i = n_e / Z): no fitted coefficient."""
    ni = ne / Z; Ti = 1.0 * Te
    lnLe = 31.3 - jnp.log(jnp.sqrt(ne) / Te)
    lnLii = 30.0 - jnp.log(Z ** 3 * jnp.sqrt(ni) / Ti ** 1.5)
    e15 = eps ** 1.5
    nue = 6.921e-18 * q * R * ne * Z * lnLe / (Te ** 2 * e15)
    nui = 4.90e-18 * q * R * ni * Z ** 4 * lnLii / (Ti ** 2 * e15)
    sq = jnp.sqrt
    X31 = ft / (1 + (0.67 * (1 - 0.7 * ft) * sq(nue)) / (0.56 + 0.44 * Z)
                + (0.52 + 0.086 * sq(nue)) * (1 + 0.87 * ft) * nue / (1 + 1.13 * sq(Z - 1)))
    Zf = Z ** 1.2 - 0.71
    L31 = (1 + 0.15 / Zf) * X31 - 0.22 / Zf * X31 ** 2 + 0.01 / Zf * X31 ** 3 + 0.06 / Zf * X31 ** 4
    X32e = ft / (1 + 0.23 * (1 - 0.96 * ft) * sq(nue) / sq(Z)
                 + 0.13 * (1 - 0.38 * ft) * nue / Z ** 2
                 * (sq(1 + 2 * sq(Z - 1)) + ft ** 2 * sq((0.075 + 0.25 * (Z - 1) ** 2) * nue)))
    F32ee = ((0.1 + 0.6 * Z) * (X32e - X32e ** 4) / (Z * (0.77 + 0.63 * (1 + (Z - 1) ** 1.1)))
             + 0.7 / (1 + 0.2 * Z) * (X32e ** 2 - X32e ** 4 - 1.2 * (X32e ** 3 - X32e ** 4))
             + 1.3 / (1 + 0.5 * Z) * X32e ** 4)
    X32i = ft / (1 + 0.87 * (1 + 0.39 * ft) * sq(nue) / (1 + 2.95 * (Z - 1) ** 2)
                 + 1.53 * (1 - 0.37 * ft) * nue * (2 + 0.375 * (Z - 1)))
    F32ei = (-(0.4 + 1.93 * Z) / (Z * (0.8 + 0.6 * Z)) * (X32i - X32i ** 4)
             + 5.5 / (1.5 + 2 * Z) * (X32i ** 2 - X32i ** 4 - 0.8 * (X32i ** 3 - X32i ** 4))
             - 1.3 / (1 + 0.5 * Z) * X32i ** 4)
    L32 = F32ee + F32ei
    a0 = (-(0.62 + 0.055 * (Z - 1)) * (1 - ft)
          / ((0.53 + 0.17 * (Z - 1)) * (1 - (0.31 - 0.065 * (Z - 1)) * ft - 0.25 * ft ** 2)))
    al = (((a0 + 0.7 * Z * sq(ft * nui)) / (1 + 0.18 * sq(nui)) - 0.002 * nui ** 2 * ft ** 6)
          / (1 + 0.004 * nui ** 2 * ft ** 6))
    L34 = L31
    pe = E_CHARGE * ne * Te; pi = E_CHARGE * ni * Ti
    dlnn = dne / ne; dlnT = dTe / Te
    return -(L31 * (pe + pi) * dlnn + pe * (L31 + L32) * dlnT + pi * (L31 + al * L34) * dlnT)


def _eta(S_n, I_prev, model, rn):
    """Sauter-Spitzer resistivity x the learned multiplier softplus(theta . (rho, lnT, log10 nu*, eps, lnq) + b)
    (the nu* and eps weights fixed at 0), conductance-normalised."""
    Z = model["ZEFF"]; LNL = model["LNL"]
    nz = 0.58 + 0.74 / (0.76 + Z)
    T0 = S_n["T0"]
    Te = S_n["Tsc"] * T0 * (S_n["Tn"] / T0) ** S_n["wsh"]
    Te5 = jnp.maximum(Te, 5.0)
    ft, ep = S_n["ftn"], S_n["epn"]
    nue = jnp.maximum(6.921e-18 * S_n["qmn"] * S_n["Rn"] * S_n["nn"] * Z * LNL
                      / (Te5 ** 2 * jnp.maximum(ep, 1e-3) ** 1.5), 1e-4)
    X = ft / (1 + (0.55 - 0.1 * ft) * jnp.sqrt(nue) + 0.45 * (1 - ft) * nue / Z ** 1.5)
    sr = 1 - (1 + 0.36 / Z) * X + 0.59 / Z * X ** 2 - 0.23 / Z * X ** 3
    eta = 1.0 / (1.9012e4 * Te5 ** 1.5 / (Z * nz * LNL) * sr)
    qn = S_n["F"] * S_n["Hn"][1:] * S_n["Gn"][1:] / (2 * jnp.pi * MU0 * jnp.maximum(I_prev[1:], 1.0))
    qn = jnp.maximum(jnp.concatenate([qn[:1], qn]), 0.3)
    T0c = S_n["Tsc"] * T0
    theta = jnp.asarray(model["theta"], float)
    fl = jnp.stack([rn, jnp.log(Te / T0c), jnp.log10(nue), ep, jnp.log(qn)], -1)
    z = fl @ theta[:-1] + theta[-1] + np.log(np.e - 1.0)
    m = jax.nn.softplus(z)
    wt = jnp.full(len(rn), 1.0).at[0].set(0.5).at[-1].set(0.5)
    wsig = wt * S_n["Hn"] / eta
    m = m * jnp.sum(wsig / m) / jnp.sum(wsig)
    return eta * m


def _jbs(S_n, I_prev, model, rn):
    """Bootstrap source dI_bs/drho = (V'/2 pi) <j_bs B>/F at the nodes, only where Thomson measures the
    profile (after the pre-phase, inside the outermost Thomson level); zero at the axis."""
    Z = model["ZEFF"]
    T0 = S_n["T0"]
    Te = jnp.maximum(S_n["Tsc"] * T0 * (S_n["Tn"] / T0) ** S_n["wsh"], 5.0)
    ne = jnp.maximum(S_n["nn"], 1e17)
    dr = rn[1] - rn[0]
    d = lambda y: jnp.concatenate([(y[1:2] - y[:1]) / dr, (y[2:] - y[:-2]) / (2 * dr),
                                   (y[-1:] - y[-2:-1]) / dr])
    Ipos = jnp.maximum(I_prev, 1e-3 * jnp.max(I_prev))
    dpsi = S_n["Gn"] / (MU0 * Ipos)
    eps = jnp.clip(S_n["epn"], 1e-3, 0.99)
    jb = _bootstrap_redl(ne, Te, d(ne) * dpsi, d(Te) * dpsi, S_n["qmn"], S_n["Rn"], eps, S_n["ftn"], Z)
    J = S_n["Hn"] / S_n["ir2n"] * jb
    J = jnp.where(S_n["wsh"] >= 1.0, J, 0.0)
    J = jnp.where(rn <= S_n["rts"], J, 0.0)
    return J.at[0].set(0.0)


_RUN: dict = {}


def _runner(NR, dt, model):
    """jitted march over the padded step buffer: (state, inputs, n, current unit) -> I per step."""
    key = (NR, float(dt), json.dumps(model, sort_keys=True))
    if key not in _RUN:
        ax = Axis(start=0.0, end=1.0, n=NR + 1)
        L = lambda q, qt, qx, c: 0.5 * MU0 * jnp.exp(-c[1]) / c[0] * qt ** 2
        Qf = lambda qx, qxt, c: -jnp.exp(c[2] - c[3]) / c[0] * (qxt - c[4])
        with jax.ensure_compile_time_eval():
            ig = Integrator(ax, L, dt=float(dt), dissipation_flux=Qf)
        rnj = jnp.asarray(np.linspace(0, 1, NR + 1))

        def one(st, x, sc):
            Ip_ = st.qt * sc
            eta = _eta(x, Ip_, model, rnj)
            jni = _jbs(x, Ip_, model, rnj) / sc
            cols = [rnj, jnp.log(x["gr"]), jnp.log(eta), jnp.log(x["hr"]), jni]
            return ig.step(st, coef=jnp.stack(cols, 1), bc_values=x["bcv"])

        @jax.jit
        def run(st, xs, n, sc):
            def body(c):
                k, st, I = c
                x = jax.tree_util.tree_map(lambda a: a[k], xs)
                new = one(st, x, sc)
                return k + 1, new, I.at[k].set(new.qt)
            return jax.lax.while_loop(lambda c: c[0] < n, body, (0, st, jnp.zeros((N_MAX, NR + 1))))[2]
        _RUN[key] = run
    return _RUN[key]


def march_inputs(A, model):
    """The march's initial state, padded per-step inputs, step count, current unit, initial I and step size."""
    NR = model["NR"]
    rn = np.linspace(0, 1, NR + 1)
    w = A["w"][:, None]; i0, i1 = A["i0"], A["i1"]
    fr = lambda X: (1 - w) * X[i0] + w * X[i1]
    Gn, Hn = A["Gn"], A["Hn"]
    gr = np.concatenate([Gn[:, 1:2] / rn[1], Gn[:, 1:] / rn[1:]], 1)
    hr = np.concatenate([Hn[:, 1:2] / rn[1], Hn[:, 1:] / rn[1:]], 1)
    N = dict(Tn=A["Tn"], nn=A["nn"], ftn=A["ftn"], qmn=A["qn"], epn=A["epn"], Rn=A["Rn"], ir2n=A["ir2n"],
             rts=np.repeat(np.asarray(A["rts"], float)[:, None], A["ir2n"].shape[1], 1))
    S = dict(gr=fr(gr), hr=fr(hr), Gn=fr(Gn), Hn=fr(Hn), T0=fr(A["Tc"][:, :1])[:, 0],
             F=fr(np.asarray(A["F"], float)[:, None])[:, 0], Tsc=A["Tsc"], wsh=A["wsh"], Ip=A["Ip"],
             **{k: fr(v) for k, v in N.items()})
    tg = A["tg"]
    S["Qb"] = np.concatenate([[0.0], np.cumsum(0.5 * (A["Ip"][1:] + A["Ip"][:-1]) * np.diff(tg))])
    dt = float(tg[1] - tg[0]); nt = len(tg)
    if nt - 1 > N_MAX:
        raise ValueError(f"{nt - 1} diffusion steps > N_MAX {N_MAX}")
    sc = float(np.max(A["Ip"]))
    Hc0 = A["Hc"][A["i0"][0]]
    cum = np.concatenate([[0.0], np.cumsum(Hc0 / NR)])
    I0 = A["Ip"][0] / sc * cum / cum[-1]
    Ix0 = A["Ip"][0] / sc * A["Hn"][A["i0"][0]] / cum[-1]
    st = State1D(q=jnp.zeros(NR + 1), qt=jnp.asarray(I0), qx=jnp.zeros(NR + 1), qxt=jnp.asarray(Ix0))
    pad = lambda a: np.concatenate([a, np.repeat(a[-1:], N_MAX - (nt - 1), 0)])
    keys = ("gr", "hr", "Gn", "Hn", "Tn", "T0", "nn", "ftn", "qmn", "epn", "Rn", "F", "Tsc", "wsh",
            "ir2n", "rts")
    xs = {k: jnp.asarray(pad(np.asarray(S[k][1:], float))) for k in keys}
    bcv = np.zeros((nt - 1, 2, 4)); bcv[:, 1, 0] = S["Qb"][1:] / sc; bcv[:, 1, 1] = S["Ip"][1:] / sc
    xs["bcv"] = jnp.asarray(pad(bcv))
    return st, xs, nt, sc, I0, dt


def simulate(A, model):
    """Diffuse from breakdown; the enclosed current I(rho) at each frame's record step."""
    if not jax.config.jax_enable_x64:
        raise RuntimeError("elmeq needs float64 JAX: set JAX_ENABLE_X64=1 (import elmeq before jax)")
    st, xs, nt, sc, I0, dt = march_inputs(A, model)
    I = _runner(model["NR"], dt, model)(st, xs, jnp.asarray(nt - 1), jnp.asarray(sc))
    I = np.concatenate([I0[None], np.asarray(I)[:nt - 1]]) * sc
    return I[A["rec"]]


def _profile_readout(A, Irec, NR):
    """g = (dI/dpsi_n)/Ip on XL and the enclosed current I(psi_n)/Ip on XL, psi_n from the
    diffusion's own flux (rho = 1 <-> psi_n 0.995)."""
    from scipy.ndimage import uniform_filter1d
    dr = 1.0 / NR
    G = np.zeros((len(Irec), len(XL))); E = np.zeros((len(Irec), len(XL)))
    for i, I in enumerate(Irec):
        Gn = A["Gn"][i]
        pr = MU0 * I[1:] / np.maximum(Gn[1:], 1e-12)
        pr = np.concatenate([pr[:1], pr])
        psi = np.concatenate([[0.0], np.cumsum(0.5 * (pr[1:] + pr[:-1]) * dr)])
        xn = 0.995 * psi / psi[-1]
        xx = np.linspace(0, 0.995, 400); Iu = np.interp(xx, xn, I)
        gg = uniform_filter1d(np.gradient(Iu, xx) / I[-1], 9, mode="nearest")
        G[i] = np.interp(XL, xx, gg)
        E[i] = np.interp(XL, xn, I) / I[-1]
    return G, E


def surfaces(d, geom, pf, maps, info):
    """Per-frame surface stats and Thomson (T_e, n_e on XL): each frame's geometry from the nearest-in-time good
    pre-pass map (frames `pf`), its Thomson its own; surf["map"] the index of that map.  None when fewer than two
    pre-pass maps are good."""
    ok = [i for i, r in enumerate(info) if r["ok"] and np.isfinite(maps[i]).all()]
    if len(ok) < 2:
        return None
    pf = np.asarray(pf, int); t_pf = np.asarray(d["times"], float)[pf[ok]]
    levels = np.concatenate([XL, XL_FINE])
    cache = {}
    nf = len(d["times"])
    surf = {f"s_{k}": np.full((nf, len(levels)), np.nan) for k in SKEYS}
    surf["Te"] = np.full((nf, len(XL)), np.nan); surf["ne"] = np.full((nf, len(XL)), np.nan)
    surf["map"] = np.zeros(nf, int)
    for k in range(nf):
        j = ok[int(np.argmin(np.abs(t_pf - float(d["times"][k]))))]
        surf["map"][k] = j
        try:
            if j not in cache:
                psi = np.asarray(maps[j], float); pab = gs.flux_bounds(psi, geom)
                cache[j] = (psi, pab, surf_stats(psi, geom, pab, levels))
            psi, pab, S = cache[j]
            for kk in SKEYS:
                surf[f"s_{kk}"][k] = S[kk]
            ts = thomson_on_surfaces(d, k, psi, geom, pab, XL)
            if ts is not None:
                surf["Te"][k], surf["ne"][k] = ts[0], ts[1]
        except Exception:
            pass
    surf["t"] = np.array(d["times"], float)
    surf["F"] = np.abs(M.f0_scale(d["tag"]) * np.asarray(d["Itf"], float))
    return surf


def prepass_inputs(d, geom, pf, maps, info, model):
    """The diffusion's per-shot inputs: (A, surf, model on the ELM grid), A from prep (None if fewer than two good
    frames), surf from surfaces.  None when fewer than two pre-pass maps are good."""
    surf = surfaces(d, geom, pf, maps, info)
    if surf is None:
        return None
    model = dict(model, NR=int(model["elm_nr"]))
    return prep(d, surf, model), surf, model


def from_prepass(d, geom, pf, maps, info, model):
    """g, the enclosed current Ie, and Thomson (T_e, n_e) on XL for every frame of the shot (prepass_inputs).
    None when fewer than two pre-pass maps are good."""
    got = prepass_inputs(d, geom, pf, maps, info, model)
    if got is None:
        return None
    A, surf, model = got
    if A is None:
        nan = np.full((len(surf["t"]), len(XL)), np.nan)
        g, Ie = nan, nan.copy()
    else:
        g, Ie = _profile_readout(A, simulate(A, model), model["NR"])
    return g, Ie, surf["Te"], surf["ne"]
