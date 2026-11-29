"""The free-boundary equilibrium solve on the machine grid, with the learned law.

  interior   the law's box operator: psi_unknowns = Kj @ b + Ke @ edge, with the coil VACUUM split
             (the coils' own vacuum flux added exactly, only the plasma part through the operator);
  boundary   the law's free-boundary closure: edge = G_bnd @ plasma current + G_edge @ coil currents;
  position   the two Delta*-free control fields cv R^2/2 + cr R^2 Z pin the axis at a target (R, Z);
  root       Anderson-accelerated fixed point on the interior unknowns.
"""
from __future__ import annotations

import dataclasses
import os

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, label, map_coordinates

from . import density
from . import machine as M
from . import profiles as P

_DOM: dict = {}
_FB: dict = {}
_WALL: dict = {}
_CTRL: dict = {}
_LABEL_STRUCT = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)


def load_law(geom):
    """(geometry, Ops) of the learned law.  Its file carries the box operator and the law's own free-boundary
    closure (solved on all of space): the border response G_bnd and coil fields G_coil, set on the geometry.
    The file is compiled from artifacts/law/law.json by `python -m elmeq.law`."""
    path = f"{M.OPS}/elmop_{geom.tag}_s4law.npz"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: compile it with `python -m elmeq.law`")
    law = np.load(path)
    for k in ("R", "Z", "edge_idx"):
        assert np.array_equal(law[k], getattr(geom, k)), f"law file and geometry disagree on {k}"
    geom = dataclasses.replace(geom, G_bnd=np.asarray(law["G_bnd"]), G_coil=np.asarray(law["G_coil"]))
    return geom, Ops(geom, law)


class Ops:
    """Geometry-only solve operators (no plasma)."""

    def __init__(self, geom, law):
        self.geom = geom
        self.unk_idx = np.flatnonzero(geom.unk_mask.ravel())
        self.edge_idx = geom.edge_idx
        nch = len(geom.channels)
        self.G_edge = np.asarray(geom.G_coil).reshape(nch, -1)[:, geom.edge_idx].T.copy()
        dA = float(geom.hR * geom.hZ)
        sup = np.zeros(np.prod(geom.shape), bool)
        sup[geom.src_idx] = True
        sup |= (np.abs(geom.stamp).sum(0) > 0).ravel()
        self.cols, self.sup = np.flatnonzero(sup), sup
        self.Kj = np.ascontiguousarray(law["Kj"][:, self.cols] / dA)
        self.Ke = np.asarray(law["Ke"])
        gid, gw = law["gid"][self.unk_idx], law["gw"][self.unk_idx]
        self.gid, self.gw4 = gid, gw.reshape(len(gid), 16)
        self.Gvac = np.ascontiguousarray(np.asarray(geom.G_coil).reshape(nch, -1)[:, self.unk_idx].T)
        self.stamp_u = np.where(geom.unk_mask[None], geom.stamp, 0.0).reshape(nch, -1)

    def embed(self, x_unk, edge):
        nZ, nR = self.geom.shape
        flat = np.zeros(nZ * nR)
        flat[self.unk_idx] = x_unk
        flat[self.edge_idx] = edge
        return flat.reshape(nZ, nR)

    def solve_unk(self, b_full, edge, I=None):
        """Interior unknowns for nodal source b_full (A per node, coils included) and border flux edge.
        With coil currents I the coils' stamp and border flux are removed from the operator's input and their
        exact vacuum flux added back (the vacuum split); without, the source must lie on the operator's support."""
        bf = np.asarray(b_full, float).ravel()
        edge = np.asarray(edge, float)
        if I is not None:
            I_ = np.asarray(I, float)
            return self._apply(bf - self.stamp_u.T @ I_, edge - self.G_edge @ I_) + self.Gvac @ I_
        assert not np.any(bf[~self.sup])
        return self._apply(bf, edge)

    def _apply(self, b, edge):
        c = self.Kj @ b[self.cols] + self.Ke @ edge
        cj = c.reshape(-1, 4)[self.gid].reshape(len(self.gid), 16)
        return np.einsum("ij,ij->i", self.gw4, cj)


def coil_stamp(geom, I):
    return np.where(geom.unk_mask, np.einsum("cij,c->ij", geom.stamp, np.asarray(I, float)), 0.0)


def seed_blob(ops, I, Ip, frac=0.35):
    """Cold start: the flux of a Gaussian current blob carrying Ip at the plasma-region centre."""
    g = ops.geom
    RG, ZG = np.meshgrid(g.R, g.Z)
    m = g.pl_mask
    r0, z0 = M.plasma_centroid(g)
    sr = frac * float(RG[m].max() - RG[m].min())
    sz = frac * float(ZG[m].max() - ZG[m].min())
    blob = np.exp(-0.5 * (((RG - r0) / sr) ** 2 + ((ZG - z0) / sz) ** 2))
    blob = np.where(m, blob, 0.0)
    b = blob * (Ip / blob.sum())
    src = b + coil_stamp(g, I)
    edge = g.G_bnd @ b.ravel()[g.src_idx] + ops.G_edge @ np.asarray(I, float)
    return ops.embed(ops.solve_unk(src, edge), edge).ravel()[ops.unk_idx]


def domain_mask(geom):
    """Where flux surfaces may close.  DIII-D: the envelope of the TRAINING set's boundaries (MACHINES "domain",
    built by train/envelope.py).  MAST (label-free): the first-wall interior plus the first node layer
    beyond the wall surface (the wall lies between the last inner node and that layer, so a surface "touches" it
    only on reaching the layer)."""
    if geom.tag not in _DOM:
        p = M.MACHINES[geom.tag]["domain"]
        if p:
            _DOM[geom.tag] = np.asarray(np.load(p)["env_mask"], bool)
        else:
            _DOM[geom.tag] = binary_dilation(np.asarray(geom.wall_mask, bool), iterations=1)
    return _DOM[geom.tag]


def boundary_domain(geom):
    """Where the boundary search may run (MACHINES "boundary").  "grid" (MAST): the whole computational grid -- the
    release is diverted-only, so the last closed surface is set by topology (surfaces open through the X-point and
    escape to the grid edge), not by first-wall contact; the inboard column contact is resolved separately
    (_column_face).  "domain" (DIII-D): domain_mask."""
    return np.ones(geom.shape, bool) if M.MACHINES[geom.tag]["boundary"] == "grid" else domain_mask(geom)


def _fb_domain(geom):
    if geom.tag not in _FB:
        dom = boundary_domain(geom)
        rim = dom & ~binary_erosion(dom, iterations=1, border_value=0)
        ry, rx = np.nonzero(rim)
        yy, xx = np.nonzero(dom)
        bbox = (int(yy.min()), int(yy.max()) + 1, int(xx.min()), int(xx.max()) + 1)
        _FB[geom.tag] = (dom, ry, rx, geom.pl_mask & dom, bbox)
    return _FB[geom.tag]


def flux_bounds(psi, geom, n_iter=24):
    """(psi_axis, psi_boundary): psi_b is the lowest level whose super-level set component containing the
    axis does not reach the rim of the search domain (boundary_domain; X-point or contact, by connectivity).
    The inboard column face is then resolved below the grid spacing as the highest flux on it on the axis side
    (_column_face; a node-level cut reads psi_b ~one cell inside)."""
    dom, rim_y, rim_x, plm, w = _fb_domain(geom)
    p = np.where(plm, psi, -np.inf)
    ia = int(np.argmax(p))
    psi_a = float(p.ravel()[ia])
    az, ar = np.unravel_index(ia, psi.shape)
    sd = dom[w[0]:w[1], w[2]:w[3]]
    sp = psi[w[0]:w[1], w[2]:w[3]]
    saz, sar = az - w[0], ar - w[2]
    sel = ((rim_y >= w[0]) & (rim_y < w[1]) & (rim_x >= w[2]) & (rim_x < w[3]))
    srim = (rim_y[sel] - w[0]) * (w[3] - w[2]) + (rim_x[sel] - w[2])

    def touches(L):
        reg = (sp > L) & sd
        if not reg[saz, sar]:
            return True
        lab, _ = label(reg, structure=_LABEL_STRUCT)
        return bool((lab.ravel()[srim] == lab[saz, sar]).any())

    lo = float(np.min(psi[dom]))
    hi = psi_a - 1e-12
    if touches(hi):
        return psi_a, psi_a - max(1e-6, 1e-3 * abs(psi_a))
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if touches(mid):
            lo = mid
        else:
            hi = mid
    hi = _column_face(psi, geom, hi, psi_a, (az, ar))
    return psi_a, float(hi)


def _column_face(psi, geom, hi, psi_a, ax, ds=0.005):
    """max(hi, the highest flux on the inboard wall segment whose cell lies in the axis component of the in-wall
    super-level set at hi -- so private-flux points beyond an X-point never count)."""
    if geom.tag not in _WALL:
        R, Z = np.asarray(geom.wall_R, float), np.asarray(geom.wall_Z, float)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(R), np.diff(Z)))])
        t = np.linspace(0.0, s[-1], int(s[-1] / ds) + 1)
        wR, wZ = np.interp(t, s, R), np.interp(t, s, Z)
        inb = wR <= R.min() + 1e-3
        wR, wZ = wR[inb], wZ[inb]
        ir = np.clip(np.searchsorted(geom.R, wR) - 1, 0, len(geom.R) - 2)
        iz = np.clip(np.searchsorted(geom.Z, wZ) - 1, 0, len(geom.Z) - 2)
        wm = binary_dilation(np.asarray(geom.wall_mask, bool), iterations=1)
        _WALL[geom.tag] = (wR, wZ, wm, iz, ir)
    wR, wZ, wm, iz, ir = _WALL[geom.tag]
    pw = P.bilin_at(psi, geom, wR, wZ)
    lab, _ = label((psi > hi) & wm, structure=_LABEL_STRUCT)
    a = lab[ax]
    side = (lab[iz, ir] == a) | (lab[iz + 1, ir] == a) | (lab[iz, ir + 1] == a) | (lab[iz + 1, ir + 1] == a)
    ok = (a > 0) & side & (pw > hi) & (pw < psi_a)
    return float(pw[ok].max()) if ok.any() else hi


def axis_of(psi, geom):
    """Sub-cell maximum of psi on the plasma region (parabolic refinement)."""
    p = np.where(geom.pl_mask, psi, -np.inf)
    iz, ir = np.unravel_index(int(np.argmax(p)), p.shape)
    iz = int(np.clip(iz, 1, p.shape[0] - 2))
    ir = int(np.clip(ir, 1, p.shape[1] - 2))

    def ref(a, b, c):
        d = a - 2 * b + c
        return 0.0 if abs(d) < 1e-30 else np.clip(0.5 * (a - c) / d, -1, 1)
    dr = ref(psi[iz, ir - 1], psi[iz, ir], psi[iz, ir + 1])
    dz = ref(psi[iz - 1, ir], psi[iz, ir], psi[iz + 1, ir])
    return (float(geom.R[ir] + dr * geom.hR), float(geom.Z[iz] + dz * geom.hZ))


def guard(psi, geom):
    """Structural checks on our own map (True if all pass): finite, axis above the border, exactly one maximum
    inside the (2x eroded) plasma domain (domain_mask)."""
    if not np.isfinite(psi).all():
        return False
    pa = float(np.where(geom.pl_mask, psi, -np.inf).max())
    if not pa > float(psi.ravel()[geom.edge_idx].min()):
        return False
    cand = binary_erosion(domain_mask(geom), iterations=2, border_value=0)
    c = cand[1:-1, 1:-1]
    p9 = psi[1:-1, 1:-1]
    loc = (c & (p9 >= psi[:-2, 1:-1]) & (p9 >= psi[2:, 1:-1])
           & (p9 >= psi[1:-1, :-2]) & (p9 >= psi[1:-1, 2:])
           & (p9 >= psi[:-2, :-2]) & (p9 >= psi[2:, 2:])
           & (p9 >= psi[:-2, 2:]) & (p9 >= psi[2:, :-2]))
    return int(loc.sum()) == 1


def rigid_shift(psi, geom, dR, dZ):
    """Translate the map by (dR, dZ) with a cubic interpolant (no smoothing)."""
    nz, nr = psi.shape
    zz, rr = np.mgrid[0:nz, 0:nr].astype(float)
    return map_coordinates(psi, [zz - dZ / geom.hZ, rr - dR / geom.hR], order=3, mode="nearest")


def _stencil(x):
    """np.gradient's interior coefficients on grid x: (uniform, a, b, c) (uniform: a = the spacing)."""
    dx = np.diff(x)
    if (dx == dx[0]).all():
        return (True, dx[0], None, None)
    dx1, dx2 = dx[:-1], dx[1:]
    return (False, -(dx2) / (dx1 * (dx1 + dx2)), (dx2 - dx1) / (dx1 * dx2), dx1 / (dx2 * (dx1 + dx2)))


def _grad_1d(f, x, stencil, i):
    """np.gradient(f, x)[i] at one index."""
    uni, a, b, c = stencil
    if i == 0:
        return (f[1] - f[0]) / (x[1] - x[0])
    if i == len(x) - 1:
        return (f[-1] - f[-2]) / (x[-1] - x[-2])
    if uni:
        return (f[i + 1] - f[i - 1]) / (2. * a)
    return a[i - 1] * f[i - 1] + b[i - 1] * f[i] + c[i - 1] * f[i + 1]


def axis_control(psi, geom, ra, za):
    """(cv, cr, field): the Delta*-free control field cv R^2/2 + cr R^2 Z whose addition puts a stationary
    point of psi at (ra, za); cv is the residual radial force mismatch, cr the vertical one."""
    if geom.tag not in _CTRL:
        RG, ZG = np.meshgrid(geom.R, geom.Z)
        _CTRL[geom.tag] = (RG ** 2, ZG, _stencil(geom.Z), _stencil(geom.R))
    RG2, ZG, stZ, stR = _CTRL[geom.tag]
    ra = max(float(ra), 1e-6)
    Z, R = geom.Z, geom.R
    iz = int(np.clip(np.searchsorted(Z, za) - 1, 0, len(Z) - 2))
    ir = int(np.clip(np.searchsorted(R, ra) - 1, 0, len(R) - 2))
    pz = np.empty((2, 2)); pr = np.empty((2, 2))
    for u in (0, 1):
        for v in (0, 1):
            pz[u, v] = _grad_1d(psi[:, ir + v], Z, stZ, iz + u)
            pr[u, v] = _grad_1d(psi[iz + u], R, stR, ir + v)
    d0, d1 = (za - Z[iz]) / (Z[iz + 1] - Z[iz]), (ra - R[ir]) / (R[ir + 1] - R[ir])
    w00 = (1 - d0) * (1 - d1); w01 = (1 - d0) * d1
    w10 = d0 * (1 - d1); w11 = d0 * d1
    p_r, p_z = (float(f[0, 0] * w00 + f[0, 1] * w01 + f[1, 0] * w10 + f[1, 1] * w11) for f in (pr, pz))
    cr = -p_z / (ra * ra)
    cv = -(p_r + 2.0 * ra * za * cr) / ra
    return cv, cr, cv * RG2 / 2.0 + cr * RG2 * ZG


def anderson(G, z0, m=5, beta=0.5, n_iter=60, tol=1e-7):
    """Anderson-accelerated fixed point z = G(z); returns (last G(z), relative-residual history)."""
    z = np.asarray(z0, float).copy()
    gz = z
    Zs, Fs, hist = [], [], []
    for _ in range(n_iter):
        gz = G(z)
        f = gz - z
        rn = float(np.linalg.norm(f) / max(np.linalg.norm(gz), 1e-30))
        hist.append(rn)
        if rn < tol:
            break
        Zs.append(z.copy()); Fs.append(f.copy())
        if len(Zs) > m + 1:
            Zs.pop(0); Fs.pop(0)
        k = len(Zs)
        if k == 1:
            z = z + beta * f
            continue
        dF = np.stack([Fs[i + 1] - Fs[i] for i in range(k - 1)], 1)
        dZ = np.stack([Zs[i + 1] - Zs[i] for i in range(k - 1)], 1)
        A = dF.T @ dF
        A += 1e-12 * np.trace(A) / max(len(A), 1) * np.eye(len(A))
        gamma = np.linalg.solve(A, dF.T @ f)
        z = z + beta * f - (dZ + beta * dF) @ gamma
    return gz, hist


def fixed_point(ops, prof, theta, I, Ip, axis_target=None, presc=None):
    """G(z) and its state dict for one frame.

    Each evaluation: pin the iterate's axis (control field), read (psi_a, psi_b), build the source
    from the profile shape closed on Ip, optionally replace the FF' block by the enclosed-current
    prescription and apply the learned density (`presc`: dict Gc, prescribe, density (None: none), tab), then solve the
    interior with the Green's border.  The returned field excludes the control (the source is taken
    from the pinned field)."""
    g = ops.geom
    dA = g.hR * g.hZ
    I = np.asarray(I, float)
    ext = ops.G_edge @ I
    stamp_out = coil_stamp(g, I)
    n_edge = len(ops.edge_idx)
    state = {}

    def G(z):
        psi = ops.embed(z, np.zeros(n_edge))
        if axis_target is not None:
            _, cr, ctrl = axis_control(psi, g, *axis_target)
            psi = psi + ctrl
            state.update(cr=cr, ctrl=ctrl)
        ab = flux_bounds(psi, g)
        Adm = P.plasma_design(prof, psi, g, ab)
        th = P.scale_to_ip(theta, g, dA, Ip, Adm)
        bp = None
        pa, pb = ab
        if presc is not None and np.isfinite(pa) and np.isfinite(pb) and pa > pb:
            xn = P.psi_norm(psi[g.pl_mask], pa, pb)
            if presc["prescribe"]:
                th = P.prescribe(prof, th, Adm, xn, dA, float(Ip), presc["Gc"])
            if presc["tab"] is not None and presc["density"] is not None:
                bp = density.correct_current(presc["density"], Adm, th, xn, presc["tab"], dA)
        jp = (Adm @ th) * dA if bp is None else bp
        b = np.zeros(g.shape); b[g.pl_mask] = jp; b = b + stamp_out
        edge = g.G_bnd @ (b - stamp_out).ravel()[g.src_idx] + ext
        state.update(ab=ab, edge=edge)
        return ops.solve_unk(b, edge, I=I)

    return G, state
