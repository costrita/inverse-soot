"""Forward model: energy balance, limiting cases, sublimation, signal and integrator convergence."""

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from soot import config as C
from soot import physics as P


def internal_energy(T, d):
    """U(T) = rho V int c_s dT, analytic for c_s = a + b T + c / T^2."""
    a, b, c = C.CS_COEF
    return C.RHO_S * np.pi * d**3 / 6 * (a * T + b * T**2 / 2 - c / T)


def test_energy_balance_without_losses():
    """No gas (p -> 0) and a low fluence (no sublimation): the energy stored equals the energy
    absorbed minus the energy radiated."""
    d, F, Tg = 30e-9, 0.05e4, 1000.0
    t, T, dd = P.integrate(d, F, Tg, 1e-6)
    q_abs, _, q_sub, q_rad, _ = P.rates(t, T[0], dd[0], F, Tg, *P.cond_coefficients(np.array([Tg]), np.array([1e-6])))
    e_abs = np.pi**2 * d**3 * C.E_M * F / C.LAMBDA_LASER  # the whole pulse lies inside the window
    e_rad = np.trapezoid(q_rad, t)
    assert np.trapezoid(q_sub, t) < 1e-6 * e_abs
    dU = internal_energy(T[0, -1], d) - internal_energy(Tg, d)
    assert dU == pytest.approx(e_abs - e_rad, rel=2e-4)
    assert 0 < e_rad < 0.05 * e_abs  # radiation is a small loss


def test_laser_profile_normalised_and_fwhm():
    t = np.linspace(-60e-9, 60e-9, 200001)
    q = P.laser_profile(t)
    assert np.trapezoid(q, t) == pytest.approx(1.0, rel=1e-9)
    above = t[q >= q.max() / 2]
    assert above[-1] - above[0] == pytest.approx(C.PULSE_FWHM, rel=1e-3)


def test_radiation_coefficient_matches_planck_integral():
    """Q_rad = 199 pi^3 d^3 E k^5 T^5 / (h (hc)^3) is 4 pi int C_abs(lambda) B_lambda(T) d lambda."""
    d, T = 30e-9, 3000.0

    def integrand(u):  # u = ln(lambda), d lambda = lambda du
        lam = np.exp(u)
        c_abs = np.pi**2 * d**3 * C.E_M / lam
        B = 2 * C.HP * C.CL**2 / lam**5 / np.expm1(C.HP * C.CL / (lam * C.KB * T))
        return 4 * np.pi * c_abs * B * lam

    num = quad(integrand, np.log(50e-9), np.log(1e-2), limit=500, epsabs=0)[0]
    # 199 is 8 Gamma(5) zeta(5) = 199.09 rounded, as in the literature
    assert P.RAD_COEF * C.E_M * d**3 * T**5 == pytest.approx(num, rel=1e-3)


def test_conduction_limits():
    """McCoy-Cha form: free molecular at low pressure, continuum 2 pi d kappa (T - Tg) at high pressure."""
    d, T, Tg = 30e-9, 3000.0, 1800.0
    args = (0.0, np.array([T]), np.array([d]), 0.0, np.array([Tg]))
    for p, limit in ((1e2, "fm"), (1e13, "c")):
        h_fm, h_c = P.cond_coefficients(np.array([Tg]), np.array([p]))
        q = P.rates(*args, h_fm, h_c)[1][0]
        if limit == "fm":
            h_fm0, _ = P.cond_coefficients(np.array([Tg]), np.array([p]), "free_molecular")
            assert q == pytest.approx(h_fm0[0] * d**2 * (T - Tg), rel=1e-4)
        else:
            assert q == pytest.approx(2 * np.pi * d * P.kappa_gas(Tg) * (T - Tg), rel=1e-3)
    # At 1 bar and 1800 K a 30 nm particle is close to free molecular (Michelsen 2007, sect. 2.2.5).
    h_fm, h_c = P.cond_coefficients(np.array([Tg]), np.array([1e5]))
    assert 1.0 / (1.0 + h_fm[0] * d / h_c[0]) > 0.9


def test_gamma_matches_table_value():
    assert P.gamma_gas(1800.0) == pytest.approx(1.2660, abs=2e-4)


def test_vapour_pressure_sublimation_point():
    """p_v = 1 atm near 3915 K, the classical sublimation temperature of carbon."""
    assert P.vapour_pressure(3915.0) == pytest.approx(101325.0, rel=0.03)


def test_low_fluence_cooling_time_scales_with_size_over_pressure():
    """In the free-molecular regime without sublimation, tau = rho c_s d / (6 h), so tau ~ d / p."""

    def tau(d, p):
        t, T, _ = P.integrate(d, 0.05e4, 1800.0, p, regime="free_molecular")
        dT = T[0] - 1800.0
        i0 = np.argmax(dT)
        late = (t > t[i0] + 30e-9) & (dT > 0.05 * dT[i0])
        slope = np.polyfit(t[late], np.log(dT[late]), 1)[0]
        return -1.0 / slope

    t1 = tau(20e-9, 1e5)
    assert tau(40e-9, 1e5) / t1 == pytest.approx(2.0, rel=0.05)
    assert tau(20e-9, 2e5) / t1 == pytest.approx(0.5, rel=0.05)


def test_sublimation_only_at_high_fluence():
    d0 = np.array([30e-9, 30e-9])
    _, T, d = P.integrate(d0, np.array([0.08e4, 0.40e4]), 1800.0, 1e5)
    assert d[0, -1] / d0[0] > 0.999  # low fluence: no mass loss
    assert d[1, -1] / d0[1] < 0.9  # high fluence: >10 % of the diameter sublimes
    assert np.all(np.diff(d, axis=1) <= 0)  # particles only shrink
    assert 4200 < T[1].max() < 5000  # sublimation caps the peak temperature
    assert 3000 < T[0].max() < 3300


def test_tiny_particle_vanishes_gracefully():
    _, T, d = P.integrate(2e-9, 0.6e4, 1800.0, 1e5)
    assert np.all(np.isfinite(T)) and np.all(d >= 0)


@pytest.mark.parametrize("F", [0.08e4, 0.40e4])
def test_integrator_converges(F):
    """Fixed-step RK4 on the schedule agrees with half the step and with an implicit Radau solve."""
    d = np.array([5e-9, 80e-9])
    _, T1, d1 = P.integrate(d, F, 1800.0, 1e5)
    half = tuple((a, b, h / 2) for a, b, h in C.SCHEDULE)
    _, T2, d2 = P.integrate(d, F, 1800.0, 1e5, schedule=half)
    assert np.abs(T1 - T2[:, ::2]).max() < 1e-3  # K
    assert np.abs(d1 - d2[:, ::2]).max() < 1e-6 * 80e-9

    h_fm, h_c = P.cond_coefficients(np.array([1800.0]), np.array([1e5]))

    def f(t, y):
        dT, dd = P.derivative(t, np.array([y[0]]), np.array([y[1]]), F, np.array([1800.0]), h_fm, h_c)
        return [dT[0], dd[0]]

    t = P.time_grid()
    sol = solve_ivp(f, (t[0], t[-1]), [1800.0, 5e-9], method="Radau", t_eval=t, rtol=1e-10, atol=[1e-6, 1e-18], max_step=1e-9)
    assert np.abs(T1[0] - sol.y[0]).max() < 1e-3


def test_gates_sum_to_full_integral():
    t = P.time_grid()
    s = np.exp(-np.maximum(t, 0) / 300e-9) * (t > -5e-9)
    g = P.gate_integrals(t, s[None])[0]
    sel = (t >= C.GATE_T0) & (t <= C.GATE_T2)
    assert g.sum() == pytest.approx(np.trapezoid(s[sel], t[sel]), rel=1e-6)
    assert g.shape == (C.N_GATES,)


def test_signal_scales_with_d_cubed_at_equal_temperature():
    T = np.array([3500.0, 3500.0])
    d = np.array([10e-9, 20e-9])
    s = P.photon_signal(T, d, 650e-9)
    assert s[1] / s[0] == pytest.approx(8.0)


def test_ratio_pyrometry_round_trip():
    T = np.array([1500.0, 2500.0, 3500.0, 4500.0])
    r = P.planck_photons(C.LAMBDA_DET[0], T) / P.planck_photons(C.LAMBDA_DET[1], T)
    assert np.allclose(P.ratio_temperature(r), T, atol=1e-6)
    assert np.isnan(P.ratio_temperature(np.array([-1.0, np.nan]))).all()


def test_lognormal_reduces_to_monodisperse():
    args = (np.array([0.2e4]), np.array([1800.0]), np.array([1e5]))
    g1 = P.simulate_lognormal(np.array([25e-9]), np.array([1.0]), *args, n=4)
    g0 = P.simulate(np.array([25e-9]), *args)
    assert np.allclose(g1, g0, rtol=1e-10)
    d, w = P.lognormal_nodes(np.array([25e-9]), np.array([1.4]))
    assert w.sum() == pytest.approx(1.0)
    assert (w * np.log(d[0])).sum() == pytest.approx(np.log(25e-9))
    assert np.sqrt((w * (np.log(d[0]) - np.log(25e-9)) ** 2).sum()) == pytest.approx(np.log(1.4))
