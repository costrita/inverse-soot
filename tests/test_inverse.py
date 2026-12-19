"""Noise model, network features and ensemble, least-squares baseline."""

import numpy as np
import pytest
import torch

from soot import baseline as B
from soot import config as C
from soot import data as D
from soot import physics as P
from soot.models import N_FEATURES, Ensemble, GaussianMLP, features


@pytest.fixture(scope="module")
def clean():
    d = np.array([8e-9, 25e-9, 60e-9])
    F = np.array([0.12e4, 0.25e4, 0.35e4])
    Tg = np.array([1500.0, 1800.0, 2100.0])
    p = np.array([0.7e5, 1e5, 1.6e5])
    return d, F, Tg, p, P.simulate(d, F, Tg, p)


def test_noise_has_requested_peak_snr(clean):
    g = np.repeat(clean[4][1:2], 4000, axis=0)
    snr = 20.0
    rng = np.random.default_rng(0)
    noisy, read_var = D.add_noise(g, np.full(len(g), snr), rng)
    counts, _ = D.scale_to_counts(g, np.full(len(g), snr))
    k = np.argmax(counts[0, 1] / D.GATE_SAMPLES)
    # per-sample SNR at the peak gate, rescaled from the gate (n samples) to one sample
    n = D.GATE_SAMPLES[k]
    gate_snr = counts[0, 1, k] / noisy[:, 1, k].std()
    assert gate_snr / np.sqrt(n) == pytest.approx(snr, rel=0.05)
    assert np.mean(noisy[:, 1, k]) == pytest.approx(counts[0, 1, k], rel=0.01)


def test_features_ignore_absolute_scale(clean):
    d, F, Tg, p, g = clean
    x1 = features(g, Tg, p)
    x2 = features(7.3 * g, Tg, p)
    assert x1.shape == (3, N_FEATURES)
    assert np.allclose(x1, x2)


def test_ensemble_mixture_moments():
    torch.manual_seed(0)
    ens = Ensemble([GaussianMLP(n_out=2) for _ in range(3)]).eval()
    x = torch.randn(5, N_FEATURES)
    with torch.no_grad():
        m, v, mus, vars_ = ens(x)
    assert m.shape == (5, 2) and v.shape == (5, 2)
    assert torch.allclose(m, mus.mean(0))
    assert torch.allclose(v, vars_.mean(0) + mus.var(0, unbiased=False), atol=1e-6)
    assert (v > 0).all()


def test_least_squares_recovers_noiseless_parameters(clean):
    d, F, Tg, p, g = clean
    counts, read_var = D.scale_to_counts(g, np.full(3, 100.0))
    r = B.fit(counts, read_var, Tg, p, n_iter=10)
    assert np.allclose(np.exp(r["ln_d"]), d, rtol=2e-3)
    assert np.allclose(np.exp(r["ln_F"]), F, rtol=1e-2)
    assert np.all(r["chi2_red"] < 1e-3)


def test_least_squares_error_bars_shrink_with_snr(clean):
    d, F, Tg, p, g = clean
    sig = []
    for snr in (10.0, 100.0):
        counts, read_var = D.scale_to_counts(g, np.full(3, snr))
        sig.append(B.fit(counts, read_var, Tg, p, n_iter=6)["sigma_ln_d"])
    assert np.allclose(sig[0] / sig[1], 10.0, rtol=0.2)
