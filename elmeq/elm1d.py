"""Minimal 1D ELM root step with Rayleigh dissipation — a subset of the authors' ELM code (Euler–Lagrange
Minimization); only what the current-diffusion closure uses.

The step (the ELM code's `Integrator(Axis, L, solver="root", t_divs=2, x_divs=2, root_t_nodes="radau",
root_linear="dense", dissipation_flux=Q, coef_fields=nc)` path, restricted to this configuration):

  * Per node the 4 new-slice jet unknowns (q, qt, qx, qxt) live on a Hermite space-time patch: cubic in t on
    [0, dt] (endpoint values + slopes), quintic in x through the node's 3-node window (values + slopes).
  * Each node owns 4 rows: the strong Euler–Lagrange residual
        dL/dq - d/dt dL/dqt - d/dx dL/dqx - d/dx Q(qx, qxt, c)
    collocated at the 2 Radau IIA times (dt/3, dt) x 2 Gauss points of the node's owned half-cell
    [-dx/2, dx/2]. The 4n x 4n system is square and solved by one Newton step (dense LU): the residual is linear in
    the new-slice unknowns for this L and Q.
  * The two faces are Dirichlet ("Pinned"): node 0 / n-1 replace two rows by identity rows q = bc[.,0],
    qt = bc[.,1] and collocate the other two at the midpoint of their one-sided owned half, evaluated in the
    clamped window of node 1 / n-2.
  * coef (n, nc): per-step nodal fields, interpolated at each collocation point by the quadratic Lagrange
    polynomial through the node's window; L and Q receive the (nc,) vector as a trailing argument (the caller
    passes logs of positive, steep coefficients and exponentiates inside L / Q).

Lattice: nodes include both ends, dx = (end - start) / (n - 1).

Checked against the ELM integrator's own step: 0.0 relative difference in float64 and float32,
on random coefficient fields / states (one step and a 50-step jitted march) and on the current-diffusion closure
end to end on 3 public-test shots.
"""
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp

ND = 4


class State1D(NamedTuple):
    q: jnp.ndarray
    qt: jnp.ndarray
    qx: jnp.ndarray
    qxt: jnp.ndarray


class Axis(NamedTuple):
    """[start, end] with n nodes (both ends included); both faces Dirichlet on (q, qt)."""
    start: float
    end: float
    n: int



def _fn_comp(s):
    return jnp.array([s ** k for k in range(6)])


def _dfn_comp(s):
    return jnp.array([0.] + [k * s ** (k - 1) for k in range(1, 6)])


def _basis(dt, dx):
    """(fit_at, fn_tx): per-node cubic-in-t fit from [old, new] values/slopes (6-wide, top 2 zero), and q at
    (t, x) from the window's three t-strips of q and qx (quintic in x)."""
    def fit_at(q_pair, qt_pair):
        A = jnp.stack([_fn_comp(0.)[:4], _fn_comp(dt)[:4], _dfn_comp(0.)[:4], _dfn_comp(dt)[:4]])
        return jnp.concatenate([jnp.linalg.solve(A, jnp.concatenate([q_pair, qt_pair])), jnp.zeros(2)])

    def fn_tx(at, adxt, t, x):
        qv = jax.vmap(jnp.dot, in_axes=(0, None))(at, _fn_comp(t))
        qdx = jax.vmap(jnp.dot, in_axes=(0, None))(adxt, _fn_comp(t))
        A = jnp.stack([_fn_comp(-dx), _fn_comp(0.), _fn_comp(dx), _dfn_comp(-dx), _dfn_comp(0.), _dfn_comp(dx)])
        return jnp.dot(jnp.linalg.solve(A, jnp.concatenate([qv, qdx])), _fn_comp(x))

    return fit_at, fn_tx


def _coef_at(cW, x, dx):
    """(3, nc) window values at (-dx, 0, dx) -> (nc,) at window coord x (quadratic Lagrange)."""
    s = x / dx
    w = jnp.stack([0.5 * s * (s - 1.0), 1.0 - s * s, 0.5 * s * (s + 1.0)])
    return w @ cW


def _el_residual(L, Q, fn_tx, dx):
    """Strong EL residual at one space-time point: dL/dq - d/dt dL/dqt - d/dx dL/dqx - d/dx Q."""
    q = fn_tx
    qdt = jax.grad(fn_tx, argnums=2)
    qdx = jax.grad(fn_tx, argnums=3)
    qdxdt = jax.grad(qdx, argnums=2)

    def residual(at, adxt, t, x, cW):
        c = lambda s: _coef_at(cW, s, dx)
        dLdq = jax.grad(L, argnums=0)(q(at, adxt, t, x), qdt(at, adxt, t, x), qdx(at, adxt, t, x), c(x))
        dLdqdt_dt = jax.grad(lambda s: jax.grad(L, argnums=1)(
            q(at, adxt, s, x), qdt(at, adxt, s, x), qdx(at, adxt, s, x), c(x)))(t)
        dLdqdx_dx = jax.grad(lambda s: jax.grad(L, argnums=2)(
            q(at, adxt, t, s), qdt(at, adxt, t, s), qdx(at, adxt, t, s), c(s)))(x)
        res = dLdq - dLdqdt_dt - dLdqdx_dx
        return res - jax.grad(lambda s: Q(qdx(at, adxt, t, s), qdxdt(at, adxt, t, s), c(s)))(x)

    return residual


def _tables(n, dx):
    """Static per-node tables (numpy): window node indices (n,3), self slot in the window (n,), and per row
    whether it is an identity row (fixed DOF index) or a collocation row (Radau index, window abscissa)."""
    g = dx / (2.0 * np.sqrt(3.0))
    centers = np.clip(np.arange(n), 1, n - 2)
    win = np.stack([centers - 1, centers, centers + 1], axis=1)
    slot = np.arange(n) - centers + 1
    rows_fix = np.zeros((n, ND), bool)
    rows_dof = np.zeros((n, ND), np.int64)
    rows_t = np.zeros((n, ND), np.int64)
    rows_x = np.zeros((n, ND), float)
    for i in range(n):
        if i in (0, n - 1):
            rows_fix[i, :2] = True
            rows_dof[i, :2] = (0, 1)
            rows_t[i, 2:] = (0, 1)
            rows_x[i, 2:] = -0.75 * dx if i == 0 else 0.75 * dx
        else:
            rows_t[i] = (0, 0, 1, 1)
            rows_x[i] = (-g, g, -g, g)
    return win, slot, rows_fix, rows_dof, rows_t, rows_x


class Integrator:
    """One root step of the dissipative 1D ELM collocation on an Axis with Dirichlet (q, qt) faces.

    lagrangian L(q, qt, qx, c) and dissipation_flux Q(qx, qxt, c) are scalar callables, c the (coef_fields,)
    interpolated coefficient vector. step(state, coef=(n, nc), bc_values=(2, 4)) -> State1D; bc_values rows are
    the [left, right] face jets [q, qt, qx, qxt] (only q, qt are read). Pure JAX: jittable, scan/loop-safe."""

    def __init__(self, domain, lagrangian, dt, dissipation_flux):
        n = domain.n
        dt = float(dt)
        dx = (domain.end - domain.start) / (n - 1)
        fit_at, fn_tx = _basis(dt, dx)
        el_res = _el_residual(lagrangian, dissipation_flux, fn_tx, dx)
        t_nodes = jnp.array([1.0 / 3.0, 1.0]) * dt
        win, slot, rows_fix, rows_dof, rows_t, rows_x = _tables(n, dx)
        didx = (win[:, :, None] * ND + np.arange(ND)[None, None, :]).reshape(n, 3 * ND)
        rows = np.arange(n)[:, None] * ND + np.arange(ND)[None, :]

        def cell_r(pW, yW, rfix, rdof, rt, rx, sl, cW, dN):
            p3 = pW.reshape(3, ND)
            y3 = yW.reshape(3, ND)
            pairs = [jnp.stack([y3[:, k], p3[:, k]], axis=1) for k in range(ND)]
            at = jax.vmap(fit_at)(pairs[0], pairs[1])
            adxt = jax.vmap(fit_at)(pairs[2], pairs[3])
            colloc = jax.vmap(lambda a, x: el_res(at, adxt, jnp.take(t_nodes, a), x, cW))(rt, rx)
            fixv = jnp.take(pW, sl * ND + rdof) - jnp.take(dN, rdof)
            return jnp.where(rfix, fixv, colloc)

        def one(p, y, *a):
            return cell_r(p, y, *a), jax.jacfwd(lambda pp: cell_r(pp, y, *a))(p)

        def step(state, coef, bc_values):
            Y_old = jnp.stack([state.q, state.qt, state.qx, state.qxt], axis=1)
            U = jnp.stack([state.q + state.qt * dt, state.qt, state.qx + state.qxt * dt, state.qxt], axis=1)
            yW = Y_old[win].reshape(n, 3 * ND)
            dN = jnp.zeros((n, ND), bc_values.dtype).at[0].set(bc_values[0]).at[n - 1].set(bc_values[1])
            targs = (rows_fix, rows_dof, rows_t, rows_x, slot, coef[win], dN)
            with jax.default_matmul_precision("highest"):
                rr, Jb = jax.vmap(one)(U[win].reshape(n, 3 * ND), yW, *targs)
                rr = jnp.where(jnp.isfinite(rr), rr, 0.0)
                Jb = jnp.where(jnp.isfinite(Jb), Jb, 0.0)
                Jg = jnp.zeros((ND * n, ND * n), U.dtype).at[rows[:, :, None], didx[:, None, :]].add(Jb)
                du = jnp.linalg.solve(Jg, rr.reshape(n * ND))
                du = jnp.where(jnp.isfinite(du), du, 0.0)
                U = U - du.reshape(n, ND)
            return State1D(q=U[:, 0], qt=U[:, 1], qx=U[:, 2], qxt=U[:, 3])

        self._step = jax.jit(step)

    def step(self, state, *, coef, bc_values):
        return self._step(state, coef, bc_values)
