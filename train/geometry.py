"""Build artifacts/geometry/{d3d,mast}.npz -- grid, poloidal coil channels and their in-grid current stamps, border
and plasma-source indices, plasma mask, psi storage sign, first-wall polygon and mask (what machine.machine reads) --
and {d3d,mast}_filaments.npz: every coil filament (channel index, R, Z, amperes per unit column current), from which
the law compiler builds the coil fields.

    python -m train.geometry --out <dir>

Inputs (no label is read):
  * $ELMEQ_DATA: grid and coil table of one shot (first diii_d_train / mast_public_test file); nothing else.
  * train/inputs/d3d_ecoil.csv: ECOILA's filaments, the E-coil elements of EFIT's machine description (see its
    header).  The dataset ships ECOILA as one lumped rectangle of unknown turns; the machine file's circuit ratios
    replace it: ECOILA's 48 single-turn elements at weight 2 (ECOILB, co-located, carries the same current) and the
    26 outboard elements at 1.  No fitted number.
  * first walls.  DIII-D: train/inputs/d3d_wall.csv, freegs 0.8.2.  MAST (_coil_wall): the region the in-vessel
    coils leave free -- outboard, at each height the inner face of the innermost P3-P6 coil starting at or below it
    (P5, the lowest, also bounds the midplane band); inboard, the centre-column face at the design R0 - a = 0.20 m
    (MAST_R0_A); top and bottom, the ends of the solenoid the column carries.  Each half (Z > 0, Z < 0) from its
    own coils.  gs._column_face reads wall_R itself.
  * MAST solenoid row weight 0.5 (two parallel paths through the four layers): one row per turn (1.0) implies
    flux swings on test inputs well above MAST's designed ~1 Vs (Sykes et al., IAEA FEC 2000, OV4/1), and of
    0.25 / 0.5 / 1.0 only 0.5 gives a flat-top loop voltage matching neoclassical (Sauter) resistivity from
    Thomson T_e, as on DIII-D.
"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np

from elmeq import machine as M

INPUTS = Path(__file__).resolve().parent / "inputs"

MACHINES = {
    "d3d": dict(
        split="diii_d_train", psi_sign=-1.0,
        poloidal=[f"magnetics_F{i}{s}" for s in "AB" for i in range(1, 10)] + ["magnetics_ECOILA"],
        row_weight={},
        elements={"magnetics_ECOILA": [(1, 2.0), (3, 1.0), (4, 1.0), (5, 1.0), (6, 1.0)]}),
    "mast": dict(
        split="mast_public_test", psi_sign=+1.0,
        poloidal=[f"magnetics_p{i}{s}_current" for i in range(2, 7) for s in "lu"] + ["magnetics_sol_current"],
        row_weight={"magnetics_sol_current": 0.5},
        elements={},
        wall=dict(out=[f"magnetics_p{i}{{}}_current" for i in range(3, 7)], cap="magnetics_sol_current")),
}
MAST_R0_A = 0.85 - 0.65
PL_ERODE = 2
COLS = ["efit_grid_R", "efit_grid_Z", "coil_input_column", "coil_R", "coil_Z", "coil_width", "coil_height"]


def _table(name):
    with open(INPUTS / name) as f:
        rows = list(csv.DictReader(r for r in f if not r.startswith("#")))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def _subfilaments(r0, z0, w, h, hR, hZ):
    """One shipped rectangle as nr x nz filaments, resolution set by its size in cells; (R, Z, weight each)."""
    nr = int(np.clip(np.ceil(2.0 * w / hR) + 1, 1, 32))
    nz = int(np.clip(np.ceil(2.0 * h / hZ) + 1, 1, 192))
    rr = r0 + (np.arange(nr) + 0.5) / nr * w - 0.5 * w
    zz = z0 + (np.arange(nz) + 0.5) / nz * h - 0.5 * h
    RR, ZZ = np.meshgrid(rr, zz, indexing="ij")
    return RR.ravel(), ZZ.ravel(), 1.0 / (nr * nz)


def _deposit(out, fr, fz, amp, R, Z):
    """Bilinear (Q1 load vector) deposition of filament currents onto the nodes; out-of-grid filaments are dropped
    without renormalising (a coil straddling the grid edge keeps only its in-grid part)."""
    nZ, nR = out.shape
    fx = (fr - R[0]) / (R[1] - R[0])
    fy = (fz - Z[0]) / (Z[1] - Z[0])
    ok = (fx >= 0) & (fx <= nR - 1) & (fy >= 0) & (fy <= nZ - 1)
    fx, fy, amp = fx[ok], fy[ok], amp[ok]
    ir = np.clip(fx.astype(int), 0, nR - 2)
    iz = np.clip(fy.astype(int), 0, nZ - 2)
    a, b = fx - ir, fy - iz
    np.add.at(out, (iz, ir), amp * (1 - a) * (1 - b))
    np.add.at(out, (iz, ir + 1), amp * a * (1 - b))
    np.add.at(out, (iz + 1, ir), amp * (1 - a) * b)
    np.add.at(out, (iz + 1, ir + 1), amp * a * b)


def _erode(mask, n):
    out = mask.copy()
    for _ in range(n):
        p = np.pad(out, 1, constant_values=False)
        out = out & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return out


def _coil_wall(cfg, cols, cR, cZ, cW, cH):
    """MAST first-wall polygon (R, Z), counter-clockwise from the bottom of the column face (rule: module docstring)."""
    def faces(name, s):
        i = np.array([c == name.format(s) for c in cols])
        return float((cR - cW / 2)[i].min()), float((np.abs(cZ) - cH / 2)[i].min())

    half = {}
    for s, sgn in (("l", -1.0), ("u", 1.0)):
        coils = sorted((faces(n, s) for n in cfg["out"]), key=lambda c: c[1])
        i = np.array([c == cfg["cap"] for c in cols]) & (np.sign(cZ) == sgn)
        cap = float((np.abs(cZ) + cH / 2)[i].max())
        r = coils[0][0]
        pts = [(r, 0.0)]
        for ri, zi in coils[1:]:
            if ri < r and zi < cap:
                pts += [(r, zi), (ri, zi)]
                r = ri
        pts += [(r, cap), (MAST_R0_A, cap)]
        half[s] = [(R, sgn * z + 0.0) for R, z in pts]
    pts = half["l"][::-1] + half["u"] + [half["l"][-1]]
    pts = [p for i, p in enumerate(pts) if i == 0 or p != pts[i - 1]]
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def _row(tag):
    import pandas as pd
    return pd.read_parquet(sorted((Path(M.DATA) / MACHINES[tag]["split"]).glob("*.parquet"))[0], columns=COLS).iloc[0]


def grid(tag):
    row = _row(tag)
    return np.asarray(row["efit_grid_R"], float), np.asarray(row["efit_grid_Z"], float)


def machine(tag):
    """(geometry dict, filament dict) of one machine."""
    from matplotlib.path import Path as MplPath

    cfg = MACHINES[tag]
    row = _row(tag)
    R = np.asarray(row["efit_grid_R"], float)
    Z = np.asarray(row["efit_grid_Z"], float)
    nZ, nR = len(Z), len(R)
    hR, hZ = float(R[1] - R[0]), float(Z[1] - Z[0])
    RG, ZG = np.meshgrid(R, Z)

    cols = [str(c) for c in np.asarray(row["coil_input_column"])]
    cR, cZ, cW, cH = (np.asarray(row[k], float) for k in ("coil_R", "coil_Z", "coil_width", "coil_height"))
    channels = cfg["poloidal"]
    missing = set(channels) - set(cols)
    if missing:
        raise ValueError(f"{tag}: coil table is missing {sorted(missing)}")

    S = np.zeros((len(channels), nZ, nR))
    fil = []
    for ci, ch in enumerate(channels):
        if ch in cfg["elements"]:
            el = _table(f"{tag}_ecoil.csv")
            groups = [(el["R"][i:i + 1], el["Z"][i:i + 1], np.full(1, w)) for g, w in cfg["elements"][ch]
                      for i in np.flatnonzero(el["group"] == g)]
        else:
            rows = [i for i, c in enumerate(cols) if c == ch]
            w_row = cfg["row_weight"].get(ch, 1.0 / len(rows))
            groups = []
            for i in rows:
                fr, fz, wsub = _subfilaments(cR[i], cZ[i], cW[i], cH[i], hR, hZ)
                groups.append((fr, fz, np.full(len(fr), w_row * wsub)))
        for fr, fz, amp in groups:
            _deposit(S[ci], fr, fz, amp, R, Z)
        fil.append((np.full(sum(len(g[0]) for g in groups), ci), *(np.concatenate(x) for x in zip(*groups))))
    fil = dict(zip(("ch", "R", "Z", "amp"), (np.concatenate(x) for x in zip(*fil))))

    if "wall" in cfg:
        wR, wZ = _coil_wall(cfg["wall"], cols, cR, cZ, cW, cH)
    else:
        wall = _table(f"{tag}_wall.csv")
        wR, wZ = wall["R"], wall["Z"]
    inside = MplPath(np.column_stack([wR, wZ])).contains_points(
        np.column_stack([RG.ravel(), ZG.ravel()])).reshape(nZ, nR)
    src_mask = inside.copy()
    src_mask[0, :] = src_mask[-1, :] = src_mask[:, 0] = src_mask[:, -1] = False
    edge = ~np.pad(np.ones((nZ - 2, nR - 2), bool), 1, constant_values=False)
    geom = dict(R=R, Z=Z, channels=np.array(channels), stamp=S,
                edge_idx=np.flatnonzero(edge.ravel()), src_idx=np.flatnonzero(src_mask.ravel()),
                wall_R=wR, wall_Z=wZ, wall_mask=inside, pl_mask=_erode(src_mask, PL_ERODE),
                psi_sign=np.float64(cfg["psi_sign"]))
    return geom, fil


def build(out):
    os.makedirs(out, exist_ok=True)
    for tag in MACHINES:
        geom, fil = machine(tag)
        np.savez_compressed(os.path.join(out, f"{tag}.npz"), **geom)
        np.savez(os.path.join(out, f"{tag}_filaments.npz"), **fil)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    build(ap.parse_args().out)
