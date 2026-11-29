"""Machine description: grid, coils, masks and the per-machine constants (the Green's functions come with the law).

Everything machine-specific lives in MACHINES (data splits and columns, TF turns, calibration files, constants)
or in its tag's cached geometry file; nothing else in the package branches on the machine tag.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

MU0 = 4e-7 * np.pi
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS = os.environ.get("ELMEQ_ARTIFACTS", os.path.join(REPO, "artifacts"))
GEOM = os.path.join(ARTIFACTS, "geometry")
OPS = os.path.join(ARTIFACTS, "law")
LAW = os.path.join(OPS, "law.json")
MODELS = os.path.join(ARTIFACTS, "models")
DATA = os.environ.get("ELMEQ_DATA", os.path.join(REPO, "data"))

MACHINES = {
    "d3d": dict(
        split=dict(public="diii_d_public_test", private="diii_d_private_test"),
        n_shots=dict(public=874, private=879),
        test_sha=dict(public="60044953b7f9828935e412dec7e79d8469dd4844f69611243be87e06ff540470",
                      private="2ee1d8ae89ae81bf9dd9aa66e2570e11136ffc4cc259d329962a1020e77b4b83"),
        ip_channel="magnetics_plasma_current", ip_times="magnetics_plasma_current_times",
        tf_channel="magnetics_bcoil", n_tf=144,
        axis_calibration=f"{MODELS}/axis_calibration_d3d.npz",
        domain=f"{GEOM}/d3d_domain.npz",
        boundary="domain",
        r_est="halfmax",
        r_ion=f"{MODELS}/ion_ratio_d3d.json"),
    "mast": dict(
        split=dict(public="mast_public_test", private="mast_private_test"),
        n_shots=dict(public=1206, private=1205),
        test_sha=dict(public="b6f72a2bb34e095147f06f38b59993bc01b9f632c9b648b890e7779ec4b5da3e",
                      private="e06312a18489fbdc512e20747e7d84f8bb7e9d618392ce64936d4eabcbf00add"),
        ip_channel="magnetics_plasma_current", ip_times="magnetics_time",
        tf_channel="magnetics_tf_current", n_tf=24,
        axis_calibration=None,
        domain=None,
        boundary="grid",
        r_est="pe2",
        r_ion=2.571),
}


@dataclass(frozen=True, eq=False)
class Geom:
    tag: str
    R: np.ndarray
    Z: np.ndarray
    channels: list
    stamp: np.ndarray
    edge_idx: np.ndarray
    src_idx: np.ndarray
    pl_mask: np.ndarray
    psi_sign: float
    wall_R: np.ndarray
    wall_Z: np.ndarray
    wall_mask: np.ndarray
    G_coil: np.ndarray = None
    G_bnd: np.ndarray = None

    @property
    def hR(self):
        return float(self.R[1] - self.R[0])

    @property
    def hZ(self):
        return float(self.Z[1] - self.Z[0])

    @property
    def shape(self):
        return (len(self.Z), len(self.R))

    @property
    def unk_mask(self):
        m = np.zeros(self.shape, bool)
        m[1:-1, 1:-1] = True
        return m


_CACHE: dict = {}


def machine(tag) -> Geom:
    if tag not in _CACHE:
        z = np.load(os.path.join(GEOM, f"{tag}.npz"))
        _CACHE[tag] = Geom(tag=tag, R=z["R"], Z=z["Z"], channels=[str(c) for c in z["channels"]],
                           stamp=z["stamp"], edge_idx=z["edge_idx"], src_idx=z["src_idx"], pl_mask=z["pl_mask"],
                           psi_sign=float(z["psi_sign"]), wall_R=z["wall_R"], wall_Z=z["wall_Z"],
                           wall_mask=z["wall_mask"])
    return _CACHE[tag]


def law_constants():
    """The equilibrium law, written by train.law: metric m = c R^a (c in SI units, Grad-Shafranov 1/mu0) and source
    exponents p1, p2 (j_phi = R^p1 f1(psi_n) + R^p2 f2(psi_n)); keys exactly a, c, p1, p2."""
    if "law" not in _CACHE:
        with open(LAW) as f:
            k = json.load(f)
        assert sorted(k) == ["a", "c", "p1", "p2"], f"{LAW}: keys {sorted(k)}"
        _CACHE["law"] = {n: float(v) for n, v in k.items()}
    return _CACHE["law"]


def r_ion(tag):
    """betaN's total-to-electron pressure ratio: MACHINES' constant, or the {"r_ion": ...} file it names."""
    v = MACHINES[tag]["r_ion"]
    if isinstance(v, str):
        if v not in _CACHE:
            with open(v) as f:
                _CACHE[v] = float(json.load(f)["r_ion"])
        v = _CACHE[v]
    return float(v)


def f0_scale(tag):
    """F = R B_phi per ampere of TF column current: mu0 n_tf / 2 pi."""
    return float(MU0 * MACHINES[tag]["n_tf"] / (2 * np.pi))


def plasma_centroid(geom):
    RG, ZG = np.meshgrid(geom.R, geom.Z)
    return float(RG[geom.pl_mask].mean()), float(ZG[geom.pl_mask].mean())
