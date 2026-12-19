"""Classical baseline: weighted least-squares fit of the forward model to the measured decay.

For each signal the free parameters are theta = (ln d, ln F). The gas temperature and pressure
are known, as for the network. The unknown absolute signal scale A is profiled out analytically
(variable projection): for given theta, A = sum(w y g) / sum(w g^2), with g the model gates and
w = 1 / variance from the detector noise model. The fit is a Levenberg-Marquardt iteration with
finite-difference Jacobians, started from the best point of a coarse (d, F) grid, and run for
all signals at once so the forward model is evaluated in large vectorised batches.

The uncertainty is the usual linearised one: Cov(theta) = (J^T J)^-1 at the optimum.
"""

import numpy as np

from . import config as C
from .data import noise_variance, simulate_parallel

GRID_D = np.geomspace(4e-9, 100e-9, 12)
GRID_F = np.array([0.10e4, 0.18e4, 0.28e4, 0.40e4])
BOUNDS = np.array([[np.log(2e-9), np.log(200e-9)], [np.log(0.03e4), np.log(1.0e4)]])
N_ITER = 15
FD_STEP = 1e-3


def _profiled(y, w, g):
    """Profiled residuals sqrt(w) (y - A g) and cost, for model gates g of shape (n, 2, G)."""
    a = (w * y * g).sum((1, 2)) / np.maximum((w * g * g).sum((1, 2)), 1e-300)
    r = np.sqrt(w) * (y - a[:, None, None] * g)
    r = r.reshape(len(y), -1)
    return r, (r**2).sum(-1)


def _model(theta, Tg, p, alpha_t=None):
    return simulate_parallel("mono", np.exp(theta[:, 0]), np.exp(theta[:, 1]), Tg, p, alpha_t=alpha_t)


def fit(counts, read_var, Tg, p, n_iter: int = N_ITER, alpha_t=None, init_ln_d=None) -> dict:
    """Fit every signal in counts (n, 2, G). Returns ln d, ln F, their standard errors, the
    final chi^2 and the number of forward-model evaluations per signal.

    init_ln_d: optional starting diameters (ln m), e.g. from the network (the hybrid method); the
    coarse grid then only scans the fluence at that diameter."""
    y = np.asarray(counts, dtype=float)
    n = len(y)
    Tg = np.broadcast_to(np.asarray(Tg, dtype=float), (n,))
    p = np.broadcast_to(np.asarray(p, dtype=float), (n,))
    w = 1.0 / noise_variance(y, read_var)
    n_evals = 0

    # 1. coarse grid
    if init_ln_d is None:
        gd, gf = np.meshgrid(np.log(GRID_D), np.log(GRID_F), indexing="ij")
        grid = np.broadcast_to(np.stack([gd.ravel(), gf.ravel()], -1), (n, gd.size, 2))  # (n, m, 2)
    else:
        lf = np.log(GRID_F)
        grid = np.stack([np.repeat(np.asarray(init_ln_d, dtype=float)[:, None], len(lf), 1),
                         np.broadcast_to(lf, (n, len(lf)))], -1)
    m = grid.shape[1]
    g = _model(grid.reshape(-1, 2), np.repeat(Tg, m), np.repeat(p, m), alpha_t).reshape(n, m, 2, -1)
    n_evals += m
    costs = np.stack([_profiled(y, w, g[:, j])[1] for j in range(m)], 1)
    best = np.argmin(costs, 1)
    theta = grid[np.arange(n), best].copy()
    r, cost = _profiled(y, w, g[np.arange(n), best])

    # 2. Levenberg-Marquardt
    lam = np.full(n, 1e-2)

    def jacobian(theta, r):
        ths = np.concatenate([theta + FD_STEP * np.eye(2)[k] for k in range(2)])
        gg = _model(ths, np.tile(Tg, 2), np.tile(p, 2), alpha_t).reshape(2, n, 2, -1)
        return np.stack([(_profiled(y, w, gg[k])[0] - r) / FD_STEP for k in range(2)], -1)  # (n, K, 2)

    for _ in range(n_iter):
        J = jacobian(theta, r)
        n_evals += 2
        JtJ = np.einsum("nki,nkj->nij", J, J)
        Jtr = np.einsum("nki,nk->ni", J, r)
        A = JtJ + lam[:, None, None] * np.einsum("nii->ni", JtJ)[:, :, None] * np.eye(2)
        delta = -np.linalg.solve(A + 1e-12 * np.eye(2), Jtr[..., None])[..., 0]
        trial = np.clip(theta + delta, BOUNDS[:, 0], BOUNDS[:, 1])
        r_t, cost_t = _profiled(y, w, _model(trial, Tg, p, alpha_t))
        n_evals += 1
        ok = cost_t < cost
        theta[ok], r[ok], cost[ok] = trial[ok], r_t[ok], cost_t[ok]
        lam = np.where(ok, lam / 3.0, lam * 4.0)

    J = jacobian(theta, r)
    n_evals += 2
    JtJ = np.einsum("nki,nkj->nij", J, J)
    cov = np.linalg.pinv(JtJ)
    sig = np.sqrt(np.maximum(np.einsum("nii->ni", cov), 0.0))
    dof = y.shape[1] * y.shape[2] - 3
    return {
        "ln_d": theta[:, 0],
        "ln_F": theta[:, 1],
        "sigma_ln_d": sig[:, 0],
        "sigma_ln_F": sig[:, 1],
        "chi2_red": cost / dof,
        "n_evals": n_evals,
    }
