"""Nanosecond laser-induced incandescence (LII) of an isolated spherical soot primary particle.

Energy and mass balance (Michelsen et al. 2007, eqs. 2-5, 14, 33; Michelsen et al. 2015, sect. 3):

    rho c_s(T) (pi d^3 / 6) dT/dt = Q_abs - Q_cond - Q_sub - Q_rad
    dM/dt = - pi d^2 alpha_M p_v(T) sqrt(W_v / (2 pi R T))        (Hertz-Knudsen, C3 clusters)

    Q_abs  = pi^2 d^3 E(m) F q(t) / lambda_laser                   (Rayleigh absorption, int q = 1)
    Q_cond = Q_fm Q_c / (Q_fm + Q_c)                                (McCoy & Cha transition form)
        Q_fm = pi d^2 alpha_T p / (2 T_g) sqrt(R T_g / (2 pi W_a)) (gamma+1)/(gamma-1) (T - T_g)
        Q_c  = 2 pi d kappa(T_g) (T - T_g)
    Q_sub  = -(DH_v / W_v) dM/dt
    Q_rad  = 199 pi^3 d^3 E(m) k_B^5 (T^5 - T_g^5) / (h (h c)^3)

and the incandescence signal of the particle at detection wavelength lambda (eq. 13)

    S_lambda = 8 pi^3 h c^2 d^3 E(m) / (lambda^6 (exp(h c / (lambda k_B T)) - 1))   [W/m]

which the detector counts as photons: S_lambda * lambda / (h c). The emission of the particle at the
gas temperature before the pulse (flame luminosity) is subtracted as a baseline.

Oxidation, thermionic emission, annealing and non-linear absorption are neglected: at the fluences
used here they are an order of magnitude smaller than conduction (Michelsen 2007, sect. 3.2).

Everything is vectorised over a batch of particles and integrated with fixed-step RK4 on the
schedule in config.SCHEDULE, so the plain-TypeScript port in export/ can follow it step by step.
"""

import numpy as np

from . import config as C

SIGMA_T = C.PULSE_FWHM / (2.0 * np.sqrt(2.0 * np.log(2.0)))
RAD_COEF = 199.0 * np.pi**3 * C.KB**5 / (C.HP * (C.HP * C.CL) ** 3)


def laser_profile(t):
    """Temporal pulse shape q(t), Gaussian with peak at t = 0, normalised to unit integral (1/s)."""
    return np.exp(-0.5 * (t / SIGMA_T) ** 2) / (SIGMA_T * np.sqrt(2.0 * np.pi))


def c_s(T):
    a, b, c = C.CS_COEF
    return a + b * T + c / T**2


def gamma_gas(Tg):
    g = C.GAMMA_COEF
    return g[0] + Tg * (g[1] + Tg * (g[2] + Tg * (g[3] + Tg * g[4])))


def kappa_gas(Tg):
    return C.KAPPA_300 * (Tg / 300.0) ** C.KAPPA_EXP


def vapour_pressure(T):
    """Clausius-Clapeyron vapour pressure of C3 over soot (Pa)."""
    return C.P_REF * np.exp(-(C.DH_V / C.RG) * (1.0 / T - 1.0 / C.T_REF))


def cond_coefficients(Tg, p, regime: str = "transition", alpha_t=None):
    """(h_fm, h_c) with Q_fm = h_fm d^2 (T - Tg) and Q_c = h_c d (T - Tg)."""
    gam = gamma_gas(Tg)
    alpha_t = C.ALPHA_T if alpha_t is None else alpha_t
    h_fm = np.pi * alpha_t * p / (2.0 * Tg) * np.sqrt(C.RG * Tg / (2.0 * np.pi * C.W_AIR)) * (gam + 1) / (gam - 1)
    h_c = 2.0 * np.pi * kappa_gas(Tg)
    if regime == "free_molecular":
        h_c = np.full_like(np.asarray(h_fm, dtype=float), np.inf)
    return h_fm, h_c


def mass_flux(T):
    """Sublimation mass flux per unit area, kg/(m^2 s)."""
    return C.ALPHA_M * vapour_pressure(T) * np.sqrt(C.W_V / (2.0 * np.pi * C.RG * T))


def rates(t, T, d, F, Tg, h_fm, h_c):
    """The four energy terms (W) and dd/dt (m/s) for each particle."""
    q_abs = np.pi**2 * d**3 * C.E_M * F * laser_profile(t) / C.LAMBDA_LASER
    # Q_fm Q_c / (Q_fm + Q_c), written so that it stays finite at T = Tg and for h_c = inf.
    q_cond = h_fm * d**2 * (T - Tg) / (1.0 + h_fm * d / h_c)
    # The particle is gone below D_MIN: switch sublimation off smoothly between D_MIN and 2 D_MIN.
    on = np.clip(d / C.D_MIN - 1.0, 0.0, 1.0)
    j = mass_flux(T) * on
    q_sub = (C.DH_V / C.W_V) * np.pi * d**2 * j
    q_rad = RAD_COEF * C.E_M * d**3 * (T**5 - Tg**5)
    dd = -2.0 * j / C.RHO_S
    return q_abs, q_cond, q_sub, q_rad, dd


def derivative(t, T, d, F, Tg, h_fm, h_c):
    q_abs, q_cond, q_sub, q_rad, dd = rates(t, T, d, F, Tg, h_fm, h_c)
    heat_cap = C.RHO_S * c_s(T) * np.pi * d**3 / 6.0
    return (q_abs - q_cond - q_sub - q_rad) / heat_cap, dd


def time_grid(schedule=C.SCHEDULE):
    """The integration times, shared by every particle: segments of fixed step."""
    ts = [np.array([schedule[0][0]])]
    for a, b, h in schedule:
        n = int(round((b - a) / h))
        ts.append(a + h * np.arange(1, n + 1))
    return np.concatenate(ts)


def integrate(d0, F, Tg, p, schedule=C.SCHEDULE, regime: str = "transition", alpha_t=None):
    """Integrate T(t) and d(t) for a batch. Returns (t, T, d) with T, d of shape (n_particles, n_times)."""
    d0, F, Tg, p = np.broadcast_arrays(*(np.atleast_1d(np.asarray(x, dtype=float)) for x in (d0, F, Tg, p)))
    h_fm, h_c = cond_coefficients(Tg, p, regime, alpha_t)
    t_all = time_grid(schedule)
    T = Tg.copy()
    d = d0.copy()
    Ts = np.empty((len(T), len(t_all)))
    ds = np.empty_like(Ts)
    Ts[:, 0], ds[:, 0] = T, d
    k = 1
    for a, b, h in schedule:
        n = int(round((b - a) / h))
        for i in range(n):
            t = a + i * h
            f = lambda tt, TT, dd_: derivative(tt, TT, dd_, F, Tg, h_fm, h_c)  # noqa: E731
            k1T, k1d = f(t, T, d)
            k2T, k2d = f(t + 0.5 * h, T + 0.5 * h * k1T, d + 0.5 * h * k1d)
            k3T, k3d = f(t + 0.5 * h, T + 0.5 * h * k2T, d + 0.5 * h * k2d)
            k4T, k4d = f(t + h, T + h * k3T, d + h * k3d)
            T = T + (h / 6.0) * (k1T + 2 * k2T + 2 * k3T + k4T)
            d = d + (h / 6.0) * (k1d + 2 * k2d + 2 * k3d + k4d)
            d = np.maximum(d, 0.0)
            Ts[:, k], ds[:, k] = T, d
            k += 1
    return t_all, Ts, ds


def planck_photons(lam, T):
    """Photon emission rate of a sphere per unit d^3 and per unit wavelength, up to a constant:
    S_lambda * lambda / (h c) = 8 pi^3 c E(m) d^3 / (lambda^5 (exp(hc/(lambda k T)) - 1))."""
    x = C.HP * C.CL / (lam * C.KB * T)
    return 8.0 * np.pi**3 * C.CL * C.E_M / (lam**5 * np.expm1(x))


def photon_signal(T, d, lam):
    """Detected photon rate per unit bandwidth (photons / s / m) of each particle at time samples."""
    return d**3 * planck_photons(lam, T)


def lii_signal(T, d, lam):
    """The LII signal: incandescence above the flame-temperature emission of the particle before the
    pulse, which a measurement records as a baseline and subtracts. T, d: (n, n_times), with the
    first column at the gas temperature and initial diameter."""
    return photon_signal(T, d, lam) - photon_signal(T[:, :1], d[:, :1], lam)


def gate_matrix(t, edges=C.GATE_EDGES):
    """Interpolation indices and weights so that cumulative(t) can be read at the gate edges."""
    idx = np.clip(np.searchsorted(t, edges, side="right") - 1, 0, len(t) - 2)
    w = (edges - t[idx]) / (t[idx + 1] - t[idx])
    return idx, w


def gate_integrals(t, s, edges=C.GATE_EDGES):
    """Integrate a sampled signal s (..., n_times) over the detector gates (trapezoidal cumulative,
    linearly interpolated at the gate edges). Returns (..., n_gates)."""
    dt = np.diff(t)
    cum = np.concatenate([np.zeros(s.shape[:-1] + (1,)), np.cumsum(0.5 * (s[..., 1:] + s[..., :-1]) * dt, axis=-1)], -1)
    idx, w = gate_matrix(t, edges)
    ce = cum[..., idx] * (1.0 - w) + cum[..., idx + 1] * w
    return np.diff(ce, axis=-1)


def simulate(d0, F, Tg, p, regime: str = "transition", schedule=C.SCHEDULE, traces: bool = False, alpha_t=None):
    """Gate-integrated photon counts of both channels for monodisperse particles, baseline
    subtracted (lii_signal).

    Returns gates of shape (n, 2, n_gates) (photons per unit bandwidth per particle) and, if
    traces, also (t, T, d)."""
    t, T, d = integrate(d0, F, Tg, p, schedule, regime, alpha_t)
    g = np.stack([gate_integrals(t, lii_signal(T, d, lam)) for lam in C.LAMBDA_DET], axis=1)
    return (g, (t, T, d)) if traces else g


def lognormal_nodes(cmd, sigma_g, n=C.N_NODES):
    """Gauss-Hermite nodes and weights of a number-weighted lognormal size distribution.
    Returns diameters (n_particles, n) and weights (n,) summing to 1."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    d = np.asarray(cmd)[:, None] * np.exp(np.log(np.asarray(sigma_g))[:, None] * x[None, :])
    return d, w


def simulate_lognormal(cmd, sigma_g, F, Tg, p, n=C.N_NODES, **kw):
    """Gates (n, 2, n_gates) of a lognormal ensemble: the number-weighted sum of n_nodes monodisperse runs."""
    cmd, sigma_g, F, Tg, p = (np.atleast_1d(np.asarray(x, dtype=float)) for x in (cmd, sigma_g, F, Tg, p))
    dn, w = lognormal_nodes(cmd, sigma_g, n)
    rep = lambda x: np.repeat(x, n)  # noqa: E731
    g = simulate(dn.ravel(), rep(F), rep(Tg), rep(p), **kw)
    return np.einsum("bnck,n->bck", g.reshape(len(cmd), n, 2, -1), w)


def ratio_temperature(ratio, lam=C.LAMBDA_DET, lo=500.0, hi=8000.0, iters=60):
    """Two-colour pyrometry: the temperature whose blue/red photon ratio equals `ratio` (E(m) grey).
    Bisection on the exact Planck ratio, which increases monotonically with T. NaN where the ratio
    is outside the range [ratio(lo), ratio(hi)] or not finite."""
    ratio = np.asarray(ratio, dtype=float)
    f = lambda T: planck_photons(lam[0], T) / planck_photons(lam[1], T)  # noqa: E731
    a = np.full(ratio.shape, lo)
    b = np.full(ratio.shape, hi)
    for _ in range(iters):
        m = 0.5 * (a + b)
        up = f(m) < ratio
        a = np.where(up, m, a)
        b = np.where(up, b, m)
    T = 0.5 * (a + b)
    bad = ~np.isfinite(ratio) | (ratio <= f(lo)) | (ratio >= f(hi))
    return np.where(bad, np.nan, T)
