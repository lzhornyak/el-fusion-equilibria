"""Compile the equilibrium law into the solve's operator files: artifacts/law/elmop_<tag>_s4law.npz from the law's
constants artifacts/law/law.json (M.law_constants; one law, both machines; the files differ only by grid, border and
coil geometry).

    W[psi] = 1/2 int grad(psi)^T m(R, Z) grad(psi) dR dZ - mu0 int j psi dR dZ,   m = mu0 c R^a I
    (units 1/m; exact Grad-Shafranov is a = -1, c = 1/mu0: m = I / R)

  box        the machine grid's coarse (stride-4) bicubic Hermite space: interior jets c = Kj b + Ke edge, with the
             border jets read off a cubic spline of the border flux along each face; psi = E c on the fine nodes
             (E = the Hermite gather gid, gw);
  closure    the same energy on all of space (graded Hermite domain, psi = 0 far away, regular on the axis): border
             flux per ampere at each plasma node (G_bnd) and each coil's flux on the grid (G_coil), the coils as the
             circular filaments of artifacts/geometry/<tag>_filaments.npz.

    python -m elmeq.law        # both machines, 1 to 3 minutes on one core

Each output's content hash (of the array contents) is printed next to COMPILED, the reference build's.  BLAS kernels
differ between CPU types and move the closure in the 12th digit, so the hashes match only on an AVX-512 CPU in the
locked environment (README).  The operator files are not shipped: compile them once before predicting, and again
after a change to law.json or the geometry.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from . import machine as M

STRIDE, NQ = 4, 6
R_OUT, Z_OUT = 40.0, 40.0
COMPILED = dict(d3d="80abde27af465f02f9f4180dde82df20eed56f633b6bbb067e717a46e3892ff4",
                mast="6253baf8146d85b511ea2597dbdd4529d58dc42f8f8711b41099613520957962")
_H = [lambda s: 1 - 3 * s**2 + 2 * s**3, lambda s: s - 2 * s**2 + s**3, lambda s: 3 * s**2 - 2 * s**3,
      lambda s: -s**2 + s**3]
_dH = [lambda s: -6 * s + 6 * s**2, lambda s: 1 - 4 * s + 3 * s**2, lambda s: 6 * s - 6 * s**2,
       lambda s: -2 * s + 3 * s**2]


def law_path(tag):
    return os.path.join(M.OPS, f"elmop_{tag}_s4law.npz")


def metric():
    """(R, Z) -> (mRR, mRZ, mZZ) of the law's metric mu0 c R^a I."""
    k = M.law_constants()
    s, a = M.MU0 * k["c"], k["a"]
    return lambda R, Z: (s * R ** a, 0.0 * R, s * R ** a)


def _quad():
    xq, wq = np.polynomial.legendre.leggauss(NQ)
    return 0.5 * (xq + 1), 0.5 * wq


def _stiffness(PR, PZ, W, mRR, mRZ, mZZ, sub):
    """Element matrices (cells, 16, 16); sub "aq" (shared cell shape) or "caq" (per-cell shape)."""
    s = f"{sub},{sub.replace('a', 'b')},cq->cab"
    return (np.einsum(s, PR, PR, mRR * W) + np.einsum(s, PZ, PZ, mZZ * W)
            + np.einsum(s, PR, PZ, mRZ * W) + np.einsum(s, PZ, PR, mRZ * W))


def hermite_gather(Rf, Zf, Rc, Zc):
    """Fine nodes ((Z, R) flat) -> 4 coarse corner ids (i * ny + j) and (4 corners, 4 jets) bicubic Hermite weights
    for jets [psi, psi_R, psi_Z, psi_RZ]."""
    h, k = Rc[1] - Rc[0], Zc[1] - Zc[0]
    RR, ZZ = np.meshgrid(Rf, Zf)
    i = np.clip(np.floor((RR - Rc[0]) / h + 1e-9).astype(int), 0, len(Rc) - 2)
    j = np.clip(np.floor((ZZ - Zc[0]) / k + 1e-9).astype(int), 0, len(Zc) - 2)
    u, v = (RR - Rc[i]) / h, (ZZ - Zc[j]) / k
    ids, W = [], []
    for di, fu0, fu1 in ((0, _H[0], _H[1]), (1, _H[2], _H[3])):
        for dj, fv0, fv1 in ((0, _H[0], _H[1]), (1, _H[2], _H[3])):
            ids.append((i + di) * len(Zc) + (j + dj))
            W.append(np.stack([fu0(u) * fv0(v), h * fu1(u) * fv0(v), k * fu0(u) * fv1(v),
                               h * k * fu1(u) * fv1(v)], -1))
    return np.stack(ids, -1).reshape(-1, 4), np.stack(W, -2).reshape(-1, 4, 4)


def border_jets(ring, R, Z):
    """(nR, nZ, 4) jets [psi, psi_R, psi_Z, 0] of a border field (nZ, nR map, interior ignored): psi and its
    tangential derivative from a cubic spline along each face."""
    from scipy.interpolate import CubicSpline
    out = np.zeros((len(R), len(Z), 4))
    for i, col in ((0, ring[:, 0]), (len(R) - 1, ring[:, -1])):
        out[i, :, 0], out[i, :, 2] = col, CubicSpline(Z, col)(Z, 1)
    for j, row in ((0, ring[0, :]), (len(Z) - 1, ring[-1, :])):
        out[:, j, 0], out[:, j, 1] = row, CubicSpline(R, row)(R, 1)
    return out


def box_ops(geom, m):
    """(Kj, Ke, gid, gw) of the box: coarse jets c = Kj (b / dA) + Ke edge for nodal current b (A per fine node)."""
    Rf, Zf = np.asarray(geom.R, float), np.asarray(geom.Z, float)
    Rc, Zc = Rf[::STRIDE], Zf[::STRIDE]
    nx, ny = len(Rc), len(Zc)
    n = nx * ny * 4
    h, k = Rc[1] - Rc[0], Zc[1] - Zc[0]
    xq, wq = _quad()
    U, V = np.meshgrid(xq, xq, indexing="ij")
    W = (np.outer(wq, wq) * h * k).ravel()
    PR, PZ, loc = [], [], []
    for a in (0, 1):
        for b in (0, 1):
            for q in (0, 1):
                for p in (0, 1):
                    loc.append(((a, b), p + 2 * q))
                    PR.append(_dH[2 * a + p](U) * h ** p / h * _H[2 * b + q](V) * k ** q)
                    PZ.append(_H[2 * a + p](U) * h ** p * _dH[2 * b + q](V) * k ** q / k)
    PR, PZ = np.stack(PR).reshape(16, -1), np.stack(PZ).reshape(16, -1)
    cells = [(i, j) for i in range(nx - 1) for j in range(ny - 1)]
    dof = np.array([[((i + a) * ny + (j + b)) * 4 + jet for (a, b), jet in loc] for i, j in cells])
    qR = np.array([Rc[i] + U.ravel() * h for i, j in cells])
    qZ = np.array([Zc[j] + V.ravel() * k for i, j in cells])
    Kc = _stiffness(PR, PZ, W, *m(qR, qZ), "aq")
    A = sp.csr_matrix((Kc.ravel(), (np.repeat(dof, 16, axis=1).ravel(), np.tile(dof, (1, 16)).ravel())),
                      shape=(n, n))
    fix = np.zeros((nx, ny, 4), bool)
    fix[0, :, 0] = fix[-1, :, 0] = fix[:, 0, 0] = fix[:, -1, 0] = True
    fix[0, :, 2] = fix[-1, :, 2] = True
    fix[:, 0, 1] = fix[:, -1, 1] = True
    fix = fix.reshape(-1)
    fr, fx = np.flatnonzero(~fix), np.flatnonzero(fix)
    edge = np.asarray(geom.edge_idx)
    cfix = np.zeros((len(fx), len(edge)))
    for e in range(len(edge)):
        ring = np.zeros(len(Rf) * len(Zf))
        ring[edge[e]] = 1.0
        cfix[:, e] = border_jets(ring.reshape(len(Zf), len(Rf)), Rf, Zf)[::STRIDE, ::STRIDE].reshape(-1)[fx]
    gid, gw = hermite_gather(Rf, Zf, Rc, Zc)
    nf = len(Rf) * len(Zf)
    Et = sp.csr_matrix((gw.reshape(-1), (np.repeat(np.arange(nf), 16),
                                         (gid[:, :, None] * 4 + np.arange(4)[None, None, :]).reshape(-1))),
                       shape=(nf, n)).T.tocsr()
    lu = spl.splu(A[fr][:, fr].tocsc())
    Kj = np.zeros((n, nf))
    Kj[fr] = lu.solve(np.asarray((M.MU0 * Et[fr]).todense())) * float(geom.hR * geom.hZ)
    Ke = np.zeros((n, len(edge)))
    Ke[fx] = cfix
    Ke[fr] = -lu.solve(np.asarray(A[fr][:, fx] @ cfix))
    return Kj, Ke, gid, gw


def graded(core_lo, core_hi, h, lo, hi, ratio=1.25):
    """Nodes: uniform spacing h on [core_lo, core_hi], geometric growth outward to [lo, hi]."""
    x = list(np.arange(core_lo, core_hi + 1e-9, h))
    d = h
    while x[-1] < hi - 1e-9:
        d *= ratio
        x.append(min(x[-1] + d, hi))
    d = h
    while x[0] > lo + 1e-9:
        d *= ratio
        x.insert(0, max(x[0] - d, lo))
    return np.asarray(x)


class AllSpace:
    """The energy on all of space: graded bicubic Hermite domain, psi = 0 on the far boundary, all jets 0 on the axis."""

    def __init__(self, m, h=0.05, core=3.0):
        self.Rn, self.Zn = graded(0.0, core, h, 0.0, R_OUT), graded(-core, core, h, -Z_OUT, Z_OUT)
        nx, ny = len(self.Rn), len(self.Zn)
        self.ny, self.n = ny, nx * ny * 4
        xq, wq = _quad()
        U, V = np.meshgrid(xq, xq, indexing="ij")
        Uf, Vf = U.ravel(), V.ravel()
        ii, jj = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        h_c, k_c = np.diff(self.Rn)[ii][:, None], np.diff(self.Zn)[jj][:, None]
        PR, PZ, dof = [], [], []
        for a in (0, 1):
            for b in (0, 1):
                for q in (0, 1):
                    for p in (0, 1):
                        dof.append(((ii + a) * ny + (jj + b)) * 4 + (p + 2 * q))
                        PR.append(_dH[2 * a + p](Uf)[None] * h_c ** p / h_c * _H[2 * b + q](Vf)[None] * k_c ** q)
                        PZ.append(_H[2 * a + p](Uf)[None] * h_c ** p * _dH[2 * b + q](Vf)[None] * k_c ** q / k_c)
        dof = np.stack(dof, 1)
        Kc = _stiffness(np.stack(PR, 1), np.stack(PZ, 1), np.outer(wq, wq).ravel()[None] * h_c * k_c,
                        *m(self.Rn[ii][:, None] + Uf[None] * h_c, self.Zn[jj][:, None] + Vf[None] * k_c), "caq")
        A = sp.csr_matrix((Kc.ravel(), (np.repeat(dof, 16, axis=1).ravel(), np.tile(dof, (1, 16)).ravel())),
                          shape=(self.n, self.n))
        fix = np.zeros((nx, ny, 4), bool)
        fix[0, :, :] = True
        fix[-1, :, 0] = fix[:, 0, 0] = fix[:, -1, 0] = True
        fix[-1, :, 2] = True
        fix[:, 0, 1] = fix[:, -1, 1] = True
        self.fr = np.flatnonzero(~fix.reshape(-1))
        self.lu = spl.splu(A.tocsr()[self.fr][:, self.fr].tocsc())

    def solve(self, F):
        """psi coefficients for load columns F (n, m) [mu0 * phi(x) * I]."""
        F = np.asarray(F, float)
        X = np.zeros((self.n,) + F.shape[1:])
        X[self.fr] = self.lu.solve(F[self.fr])
        return X

    def basis_at(self, R, Z):
        """Sparse (n_pts, n) evaluation matrix of the Hermite interpolant at points (R, Z)."""
        R, Z = np.asarray(R, float).ravel(), np.asarray(Z, float).ravel()
        i = np.clip(np.searchsorted(self.Rn, R) - 1, 0, len(self.Rn) - 2)
        j = np.clip(np.searchsorted(self.Zn, Z) - 1, 0, self.ny - 2)
        h, k = self.Rn[i + 1] - self.Rn[i], self.Zn[j + 1] - self.Zn[j]
        u, v = (R - self.Rn[i]) / h, (Z - self.Zn[j]) / k
        rows, cols, vals = [], [], []
        for a in (0, 1):
            for b in (0, 1):
                for q in (0, 1):
                    for p in (0, 1):
                        rows.append(np.arange(len(R)))
                        cols.append(((i + a) * self.ny + (j + b)) * 4 + p + 2 * q)
                        vals.append(_H[2 * a + p](u) * h ** p * _H[2 * b + q](v) * k ** q)
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(R), self.n))


def closure(B, geom):
    """(G_bnd, G_coil): border flux per ampere at each plasma node, and each coil channel's flux on the grid."""
    RG, ZG = np.meshgrid(np.asarray(geom.R, float), np.asarray(geom.Z, float))
    Ev = B.basis_at(RG, ZG)
    edge, src = np.asarray(geom.edge_idx), np.asarray(geom.src_idx)
    Fs = (M.MU0 * B.basis_at(RG.ravel()[src], ZG.ravel()[src]).T).tocsc()
    Ee = Ev[edge]
    G_bnd = np.zeros((len(edge), len(src)))
    for i in range(0, len(src), 256):
        G_bnd[:, i:i + 256] = Ee @ B.solve(Fs[:, i:i + 256].toarray())
    f = np.load(os.path.join(M.GEOM, f"{geom.tag}_filaments.npz"))
    sel = [f["ch"] == c for c in range(len(geom.channels))]
    Fc = np.stack([M.MU0 * (B.basis_at(f["R"][s], f["Z"][s]).T @ f["amp"][s]) for s in sel], 1)
    return G_bnd, (Ev @ B.solve(Fc)).T.reshape(len(sel), *geom.shape)


def content_sha256(path):
    """Hash of an npz's keys, dtypes, shapes and array bytes."""
    s = hashlib.sha256()
    with np.load(path) as d:
        for k in sorted(d.files):
            a = np.ascontiguousarray(d[k])
            s.update(f"{k}|{a.dtype.str}|{a.shape}|".encode())
            s.update(a.tobytes())
    return s.hexdigest()


def compile_all(tags=("d3d", "mast")):
    t0 = time.time()
    m = metric()
    B = AllSpace(m)
    for tag in tags:
        geom = M.machine(tag)
        G_bnd, G_coil = closure(B, geom)
        Kj, Ke, gid, gw = box_ops(geom, m)
        out = law_path(tag)
        tmp = out + ".tmp.npz"
        np.savez(tmp, Kj=Kj, Ke=Ke, gid=gid, gw=gw, stride=STRIDE, R=geom.R, Z=geom.Z, edge_idx=geom.edge_idx,
                 kind="law_pow", G_bnd=G_bnd, G_coil=G_coil)
        h = content_sha256(tmp)
        os.replace(tmp, out)
        print(f"{tag}: wrote {out} ({time.time() - t0:.0f} s), content sha256 {h}"
              f" ({'equal to' if h == COMPILED[tag] else 'differs from'} the reference build's)", flush=True)


if __name__ == "__main__":
    compile_all(tuple(sys.argv[1:]) or ("d3d", "mast"))
