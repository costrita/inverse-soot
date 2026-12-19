"""Synthetic LII datasets (python -m soot.data).

Each sample is a primary-particle size (or a lognormal size distribution) plus nuisance
parameters (laser fluence, gas temperature, gas pressure), and the noise-free gate-integrated
photon counts of both detection channels. Detector noise is added later, on the fly (training)
or with fixed seeds (evaluation), by `add_noise`, so the same clean signals serve every noise level.
"""

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as C
from . import physics as P

WORKERS = max(1, min(30, (os.cpu_count() or 2) - 2))
_POOL = None


def _pool():
    """One persistent pool. Workers come from a fork server, so they are clean even when the
    parent has started threads (PyTorch)."""
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(WORKERS, mp_context=mp.get_context("forkserver"))
    return _POOL


def _sim_chunk(args):
    kind, cols, alpha_t = args
    if kind == "mono":
        return P.simulate(*cols, alpha_t=alpha_t).astype(np.float64)
    return P.simulate_lognormal(*cols, alpha_t=alpha_t).astype(np.float64)


def simulate_parallel(kind: str, *cols, chunk: int = 500, alpha_t=None) -> np.ndarray:
    """P.simulate (kind='mono': d, F, Tg, p) or P.simulate_lognormal (kind='poly': cmd, sigma_g, F,
    Tg, p) over a process pool. Particles are independent, so the result does not depend on the
    number of workers (up to last-bit differences between SIMD and scalar code paths)."""
    cols = [np.atleast_1d(np.asarray(c, dtype=float)) for c in cols]
    n = len(cols[0])
    chunk = int(min(chunk, max(16, np.ceil(n / WORKERS))))
    if kind == "poly":
        chunk = max(1, chunk // C.N_NODES)
    jobs = [(kind, [c[i : i + chunk] for c in cols], alpha_t) for i in range(0, n, chunk)]
    if len(jobs) == 1 or WORKERS == 1:
        return np.concatenate([_sim_chunk(j) for j in jobs])
    return np.concatenate(list(_pool().map(_sim_chunk, jobs)))


def log_uniform(rng, lo, hi, n):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), n))


def sample_params(n: int, seed: int, poly: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    p = {
        "d": log_uniform(rng, *C.D_RANGE, n),  # diameter, or count median diameter if poly
        "F": rng.uniform(*C.F_RANGE, n),
        "Tg": rng.uniform(*C.TG_RANGE, n),
        "p": log_uniform(rng, *C.P_RANGE, n),
    }
    if poly:
        p["sigma_g"] = rng.uniform(*C.SIGMA_G_RANGE, n)
    return p


def make_split(n: int, seed: int, poly: bool = False) -> dict:
    p = sample_params(n, seed, poly)
    if poly:
        g = simulate_parallel("poly", p["d"], p["sigma_g"], p["F"], p["Tg"], p["p"])
    else:
        g = simulate_parallel("mono", p["d"], p["F"], p["Tg"], p["p"])
    p["gates"] = g.astype(np.float32)
    return p


# --- Detector noise --------------------------------------------------------------------------------

GATE_WIDTH = np.diff(C.GATE_EDGES)  # s
GATE_SAMPLES = GATE_WIDTH / C.SAMPLE_DT  # digitiser samples per gate


def peak_counts(snr):
    """Photo-electrons per 1 ns sample at the red-channel peak that give this peak SNR."""
    return C.ENF * (1.0 + C.READ_FRAC) * np.asarray(snr, dtype=float) ** 2


def scale_to_counts(gates, snr):
    """Scale clean gates (n, 2, G) to photo-electron counts at the requested peak SNR.
    Returns (counts, read-noise variance per sample (n,))."""
    rate = gates[:, 1, :] / GATE_SAMPLES  # red-channel counts per sample, per gate
    n_pk = peak_counts(snr)
    counts = gates * (n_pk / rate.max(-1))[:, None, None]
    return counts, C.READ_FRAC * C.ENF * n_pk


def noise_variance(counts, read_var):
    return C.ENF * np.maximum(counts, 0.0) + GATE_SAMPLES * np.asarray(read_var)[..., None, None]


def add_noise(gates, snr, rng):
    """Noisy photo-electron counts (n, 2, G): shot noise (with excess noise factor) and read noise,
    Gaussian approximation. Also returns the read-noise variance per sample, which a detector
    characterisation would provide, for the least-squares weights."""
    counts, read_var = scale_to_counts(np.asarray(gates, dtype=float), snr)
    noisy = counts + np.sqrt(noise_variance(counts, read_var)) * rng.standard_normal(counts.shape)
    return noisy, read_var


def main():
    C.DATA_DIR.mkdir(exist_ok=True)
    splits = [
        ("train", C.N_TRAIN, C.SEED_TRAIN, False),
        ("val", C.N_VAL, C.SEED_VAL, False),
        ("test", C.N_TEST, C.SEED_TEST, False),
        ("train_poly", C.N_TRAIN_POLY, C.SEED_TRAIN_POLY, True),
        ("val_poly", C.N_VAL_POLY, C.SEED_VAL_POLY, True),
        ("test_poly", C.N_TEST_POLY, C.SEED_TEST_POLY, True),
    ]
    import time

    for name, n, seed, poly in splits:
        t0 = time.time()
        s = make_split(n, seed, poly)
        np.savez_compressed(C.DATA_DIR / f"{name}.npz", **s)
        print(f"{name}: {n} samples in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
