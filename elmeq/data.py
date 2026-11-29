"""Shot loading: one competition parquet row -> plain input arrays on the EFIT clock (no labels are read).

Conventions (physical frame): the magnetic axis is a psi MAXIMUM and Ip > 0.  Coil currents are flipped with
the plasma current (Grad-Shafranov is linear in all currents together); psi_stored = psi_sign * psi_phys.
data_fixes.py is the starter kit's errata module, vendored unmodified (including its demo).
"""
from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import machine as M

KA_TO_A = 1e3


def _dense(v):
    if isinstance(v, np.ndarray) and v.dtype == object:
        try:
            return np.stack([_dense(e) for e in v])
        except ValueError:
            return v
    return np.asarray(v)


def _needs_ip_fix(cfg):
    """DIII-D: Ip has its own clock, corrected by the official starter-kit fix (data_fixes, errata #6)."""
    return cfg["ip_times"] != "magnetics_time"


def _ip_clock_shift(s, cfg):
    """DIII-D Ip time axis via the official starter-kit fix (data_fixes.fix_d3d_ip_times, errata #6), expressed
    as the shift _resample applies."""
    tk, mk = cfg["ip_times"], "magnetics_time"
    if not _needs_ip_fix(cfg) or tk not in s or mk not in s:
        return 0.0
    from .data_fixes import fix_d3d_ip_times
    t = _dense(s[tk]).astype(float)
    if not len(t) or not np.isfinite(np.asarray(_dense(s[cfg["ip_channel"]]), float)).any():
        return 0.0
    return float(t[0]) - float(np.asarray(fix_d3d_ip_times(s), float)[0])


def _resample(s, name, t_out, tname, shift=0.0):
    """Column `name` interpolated onto t_out (+ shift) on its clock `tname`, kA -> A; zeros if < 2 finite samples."""
    v = _dense(s[name]).astype(float)
    t = _dense(s[tname]).astype(float)
    n = min(len(t), len(v))
    ok = np.isfinite(v[:n])
    if ok.sum() < 2:
        return np.zeros(len(t_out))
    return np.interp(t_out + shift, t[:n][ok], v[:n][ok]) * KA_TO_A


def breakdown_index(times, Ip):
    a = np.abs(np.asarray(Ip, float))
    if not np.isfinite(a).any() or a.max() <= 0:
        return 0
    hit = np.flatnonzero(a > 0.10 * a.max())
    return int(max(0, (hit[0] - 1) if len(hit) else 0))


def _thomson(s, t):
    """Core / edge Te, ne on the EFIT clock (nearest pulse within the coarser cadence) + chord positions.
    Edge chords: positions from the chord table for DIII-D (TS_tangential); MAST's edge system has radii only
    (thomson_edge_spatial) and no Z, so consumers that need Z skip it, and the current diffusion maps it at Z = 0."""
    out = {}
    nm = np.asarray(s.get("thomson_chord_name", []))
    cR = np.asarray(s.get("thomson_chord_R", []), float)
    cZ = np.asarray(s.get("thomson_chord_Z", []), float)
    for kind in ("core", "edge"):
        tk, ek = f"thomson_{kind}_times", f"thomson_{kind}_Te"
        if tk not in s or ek not in s:
            continue
        tt = _dense(s[tk]).astype(float)
        te = _dense(s[ek]).astype(float)
        ne = _dense(s[f"thomson_{kind}_ne"]).astype(float)
        if te.ndim != 2:
            continue
        nR = len(np.asarray(s.get(f"thomson_{kind}_R", s.get(f"thomson_{kind}_spatial", []))))
        if kind == "core" and nR and te.shape[1] == nR + 1:
            from .data_fixes import align_mast_thomson_core
            _, te, ne = align_mast_thomson_core({"thomson_core_R": s[f"thomson_{kind}_R"], "thomson_core_Te": te,
                                                 "thomson_core_ne": ne})
            te, ne = np.asarray(te, float), np.asarray(ne, float)
        TE = np.full((len(t), te.shape[1]), np.nan)
        NE = np.full((len(t), te.shape[1]), np.nan)
        win = max(np.median(np.diff(t)) if len(t) > 1 else 0.0,
                  np.median(np.diff(tt)) if len(tt) > 1 else 0.0)
        for k, tkk in enumerate(t if len(tt) else []):
            j = int(np.argmin(np.abs(tt - tkk)))
            if abs(tt[j] - tkk) <= win:
                TE[k], NE[k] = te[j], ne[j]
        out[f"{kind}_Te"], out[f"{kind}_ne"] = TE, NE
        sel = np.array([str(n).startswith("TS_core") if kind == "core" else str(n).startswith("TS_tangential")
                        for n in nm]) if len(nm) else np.zeros(0, bool)
        out[f"{kind}_R"] = cR[sel] if sel.any() else np.asarray(
            s.get(f"thomson_{kind}_R", s.get(f"thomson_{kind}_spatial", [])), float)
        out[f"{kind}_Z"] = cZ[sel] if sel.any() else np.zeros(0)
    return out


def _raw_ip_te0(s, tag):
    """The raw Ip trace on its (officially corrected) clock [s] and the core Thomson T_e0 history (95th
    percentile over chords) on its own clock [s]: the current diffusion's pre-EFIT inputs."""
    cfg = M.MACHINES[tag]
    if _needs_ip_fix(cfg):
        from .data_fixes import fix_d3d_ip_times
        ti = np.asarray(fix_d3d_ip_times(s), float) / 1e3
    else:
        ti = np.asarray(s[cfg["ip_times"]], float) / 1e3
    ip = np.asarray(s[cfg["ip_channel"]], float)
    tt = np.asarray(s["thomson_core_times"], float) / 1e3
    T = _dense(s["thomson_core_Te"]).astype(float)
    if T.ndim == 2 and T.shape[0] != len(tt) and T.shape[1] == len(tt):
        T = T.T
    T = np.where(np.isfinite(T) & (T > 0) & (T < 2e4), T, np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Te0 = np.nanpercentile(T, 95, axis=1)
    return ti, ip, tt, Te0


def load(path, tag):
    """A competition parquet file -> the shot dict."""
    row = pd.read_parquet(path).iloc[0]
    s = {k: (np.asarray(v) if isinstance(v, (list, np.ndarray)) else v) for k, v in row.items()}
    cfg = M.MACHINES[tag]
    g = M.machine(tag)
    t = _dense(s["efit_times"]).astype(float)
    I = np.stack([_resample(s, c, t, "magnetics_time") for c in g.channels], 1)
    ip = _resample(s, cfg["ip_channel"], t, cfg["ip_times"], _ip_clock_shift(s, cfg))
    s_ip = float(np.sign(ip[int(np.argmax(np.abs(ip)))])) if np.any(ip) else 1.0
    I = I * s_ip
    out = dict(tag=tag, times=t, I=I, Ip=np.abs(ip), raw_ip_te0=_raw_ip_te0(s, tag), psi_sign=g.psi_sign,
               brk=breakdown_index(t, ip), Itf=_resample(s, cfg["tf_channel"], t, "magnetics_time"))
    out.update(_thomson(s, t))
    return out


def to_stored(d, psi_phys):
    return d["psi_sign"] * np.asarray(psi_phys)


def test_files(tag, split="public"):
    """The submission stream in its fixed order (hash-checked): split "public" (Development) or "private" (Final
    phase), from $ELMEQ_DATA/<split directory>."""
    cfg = M.MACHINES[tag]
    files = sorted((Path(M.DATA) / cfg["split"][split]).glob("*.parquet"))
    assert len(files) == cfg["n_shots"][split], f"{tag}: expected {cfg['n_shots'][split]} {split}-test files"
    h = hashlib.sha256("\n".join(f.name for f in files).encode()).hexdigest()
    assert h == cfg["test_sha"][split], f"{tag}: {split}-test file list or order changed"
    return files
