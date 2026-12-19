"""Network against least squares on the test signals (python -m soot.evaluate).

Writes results/metrics.json (headline numbers) and results/predictions.npz (per-signal estimates,
the data behind the figures). The same noisy signals, drawn with fixed seeds, go to both methods.
"""

import json
import time

import numpy as np
import torch
from scipy.stats import norm

from . import baseline as B
from . import config as C
from . import data as D
from . import physics as P
from .models import features, load_ensemble
from .train import load_split

LEVELS = np.round(np.linspace(0.05, 0.95, 19), 2)  # nominal central-interval probabilities
D_BINS = np.geomspace(*C.D_RANGE, 9)
F_BINS = np.linspace(*C.F_RANGE, 5)
N_ROBUST = 500
N_ITER_HYBRID = 4


def nn_predict(ens, counts, Tg, p):
    x = torch.tensor(features(counts, Tg, p), dtype=torch.float32)
    with torch.no_grad():
        m, v, _, _ = ens(x)
    return m.numpy().astype(float), v.numpy().astype(float)


def coverage(err, sigma):
    z = np.abs(err) / sigma
    return np.array([np.mean(z < norm.ppf(0.5 + lv / 2)) for lv in LEVELS])


def metrics(err, sigma):
    rel = np.abs(np.expm1(err))
    cov = coverage(err, sigma)
    return {
        "median_abs_rel_err": float(np.median(rel)),
        "p90_abs_rel_err": float(np.quantile(rel, 0.9)),
        "rmse_ln": float(np.sqrt(np.mean(err**2))),
        "bias_ln": float(np.mean(err)),
        "median_sigma_ln": float(np.median(sigma)),
        "coverage_68": float(np.mean(np.abs(err) / sigma < 1.0)),
        "coverage_95": float(np.mean(np.abs(err) / sigma < 1.959964)),
        "coverage_curve": cov.tolist(),
    }


def binned(err, x, bins):
    rel = np.abs(np.expm1(err))
    idx = np.clip(np.digitize(x, bins) - 1, 0, len(bins) - 2)
    return [float(np.median(rel[idx == i])) if np.any(idx == i) else float("nan") for i in range(len(bins) - 1)]


def timeit(f, n=1):
    t0 = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - t0) / n


def main():
    torch.set_num_threads(min(16, torch.get_num_threads()))
    C.RESULTS_DIR.mkdir(exist_ok=True)
    te = load_split("test")
    n = len(te["d"])
    ln_d = np.log(te["d"] / 1e-9)
    ens = load_ensemble("mono")
    s = ens.var_scale
    out, pred = {"n_test": n, "snr_levels": list(C.SNR_LEVELS), "coverage_levels": LEVELS.tolist()}, {}
    out["by_snr"] = {}
    lsq_times, hyb_times = [], []
    n_evals_hybrid = None
    for i, snr in enumerate(C.SNR_LEVELS):
        rng = np.random.default_rng(C.SEED_NOISE_TEST + i)
        counts, read_var = D.add_noise(te["gates"], np.full(n, snr), rng)
        mu, var = nn_predict(ens, counts, te["Tg"], te["p"])
        mu, var = mu[:, 0], var[:, 0]
        t0 = time.perf_counter()
        r = B.fit(counts, read_var, te["Tg"], te["p"])
        lsq_times.append((time.perf_counter() - t0) / n)
        t0 = time.perf_counter()
        rh = B.fit(counts, read_var, te["Tg"], te["p"], n_iter=N_ITER_HYBRID, init_ln_d=mu + np.log(1e-9))
        hyb_times.append((time.perf_counter() - t0) / n)
        e_nn = mu - ln_d
        e_ls = r["ln_d"] - np.log(1e-9) - ln_d
        e_hy = rh["ln_d"] - np.log(1e-9) - ln_d
        key = f"{snr:g}"
        out["by_snr"][key] = {
            "nn": metrics(e_nn, np.sqrt(var * s)),
            "nn_uncalibrated": metrics(e_nn, np.sqrt(var)),
            "lsq": metrics(e_ls, r["sigma_ln_d"]),
            "hybrid": metrics(e_hy, rh["sigma_ln_d"]),
            "lsq_median_chi2_red": float(np.median(r["chi2_red"])),
            "nn_rel_err_by_d": binned(e_nn, te["d"], D_BINS),
            "lsq_rel_err_by_d": binned(e_ls, te["d"], D_BINS),
            "nn_rel_err_by_F": binned(e_nn, te["F"], F_BINS),
            "lsq_rel_err_by_F": binned(e_ls, te["F"], F_BINS),
        }
        pred[f"nn_mu_{key}"], pred[f"nn_var_{key}"] = mu, var * s
        pred[f"lsq_ln_d_{key}"], pred[f"lsq_sigma_{key}"] = r["ln_d"] - np.log(1e-9), r["sigma_ln_d"]
        pred[f"lsq_ln_F_{key}"] = r["ln_F"]
        pred[f"hyb_ln_d_{key}"] = rh["ln_d"] - np.log(1e-9)
        n_evals_lsq, n_evals_hybrid = r["n_evals"], rh["n_evals"]
        m = out["by_snr"][key]
        print(
            f"SNR {snr:>5g}: median |rel err| NN {m['nn']['median_abs_rel_err']:.4f} LSQ {m['lsq']['median_abs_rel_err']:.4f}; "
            f"hybrid {m['hybrid']['median_abs_rel_err']:.4f}; "
            f"68% coverage NN {m['nn']['coverage_68']:.3f} LSQ {m['lsq']['coverage_68']:.3f}; LSQ {lsq_times[-1] * 1e3:.1f} ms/fit"
        )
    for k in ("d", "F", "Tg", "p"):
        pred[f"true_{k}"] = te[k]

    # --- Robustness: wrong gas temperature, wrong accommodation coefficient (SNR 100) -------------
    snr = 100.0
    sl = slice(0, N_ROBUST)
    rng = np.random.default_rng(C.SEED_NOISE_TEST + 50)
    counts, read_var = D.add_noise(te["gates"][sl], np.full(N_ROBUST, snr), rng)
    rob = {}
    for name, dTg in (("baseline", 0.0), ("Tg_plus_100K", 100.0)):
        Tg_in = te["Tg"][sl] + dTg
        mu, var = nn_predict(ens, counts, Tg_in, te["p"][sl])
        r = B.fit(counts, read_var, Tg_in, te["p"][sl])
        rob[name] = {
            "nn": metrics(mu[:, 0] - ln_d[sl], np.sqrt(var[:, 0] * s)),
            "lsq": metrics(r["ln_d"] - np.log(1e-9) - ln_d[sl], r["sigma_ln_d"]),
        }
    g_alpha = D.simulate_parallel("mono", te["d"][sl], te["F"][sl], te["Tg"][sl], te["p"][sl], alpha_t=0.30)
    counts_a, read_var_a = D.add_noise(g_alpha, np.full(N_ROBUST, snr), rng)
    mu, var = nn_predict(ens, counts_a, te["Tg"][sl], te["p"][sl])
    r = B.fit(counts_a, read_var_a, te["Tg"][sl], te["p"][sl])
    rob["alpha_T_true_0.30"] = {
        "nn": metrics(mu[:, 0] - ln_d[sl], np.sqrt(var[:, 0] * s)),
        "lsq": metrics(r["ln_d"] - np.log(1e-9) - ln_d[sl], r["sigma_ln_d"]),
        "lsq_median_chi2_red": float(np.median(r["chi2_red"])),
    }
    for k, v in rob.items():
        print(f"robustness {k}: NN bias {v['nn']['bias_ln']:+.3f}, LSQ bias {v['lsq']['bias_ln']:+.3f} (ln d)")
    out["robustness_snr100"] = rob

    # --- Polydisperse: the network trained on lognormal ensembles, and the monodisperse fit ---------
    tp = load_split("test_poly")
    npy = len(tp["d"])
    ensp = load_ensemble("poly")
    poly = {"by_snr": {}}
    for i, snr in enumerate(C.SNR_LEVELS):
        rng = np.random.default_rng(C.SEED_NOISE_TEST + 20 + i)
        counts, read_var = D.add_noise(tp["gates"], np.full(npy, snr), rng)
        mu, var = nn_predict(ensp, counts, tp["Tg"], tp["p"])
        var = var * ensp.var_scale
        e_cmd = mu[:, 0] - np.log(tp["d"] / 1e-9)
        e_sg = mu[:, 1] - np.log(tp["sigma_g"])
        key = f"{snr:g}"
        poly["by_snr"][key] = {
            "cmd": metrics(e_cmd, np.sqrt(var[:, 0])),
            "sigma_g_rmse": float(np.sqrt(np.mean((np.exp(mu[:, 1]) - tp["sigma_g"]) ** 2))),
            "sigma_g_coverage_68": float(np.mean(np.abs(e_sg) / np.sqrt(var[:, 1]) < 1)),
            "sigma_g_prior_rmse": float(np.std(tp["sigma_g"])),
        }
        pred[f"poly_mu_{key}"], pred[f"poly_var_{key}"] = mu, var
        if snr == 100.0:
            r = B.fit(counts[:N_ROBUST], read_var[:N_ROBUST], tp["Tg"][:N_ROBUST], tp["p"][:N_ROBUST])
            pred["poly_lsq_ln_d_100"] = r["ln_d"] - np.log(1e-9)
            cmd, sg = tp["d"][:N_ROBUST], tp["sigma_g"][:N_ROBUST]
            ls = np.log(sg)
            moments = {  # d_pq = cmd exp((p + q) ln^2 sigma_g / 2) for a lognormal
                "cmd": cmd,
                "d_32 (Sauter)": cmd * np.exp(2.5 * ls**2),
                "d_43": cmd * np.exp(3.5 * ls**2),
            }
            poly["mono_lsq_on_poly_snr100"] = {
                k: float(np.median(np.exp(r["ln_d"]) / v - 1.0)) for k, v in moments.items()
            }
            poly["mono_lsq_on_poly_snr100_chi2_red_median"] = float(np.median(r["chi2_red"]))
        print(
            f"poly SNR {snr:>5g}: CMD median |rel err| {poly['by_snr'][key]['cmd']['median_abs_rel_err']:.3f}, "
            f"sigma_g RMSE {poly['by_snr'][key]['sigma_g_rmse']:.3f} (prior {poly['by_snr'][key]['sigma_g_prior_rmse']:.3f})"
        )
    for k in ("d", "sigma_g", "F", "Tg", "p"):
        pred[f"poly_true_{k}"] = tp[k]
    out["poly"] = poly

    # --- Speed ---------------------------------------------------------------------------------------
    x1 = torch.tensor(features(counts[:1], tp["Tg"][:1], tp["p"][:1]), dtype=torch.float32)
    xb = torch.tensor(features(counts, tp["Tg"], tp["p"]), dtype=torch.float32)
    with torch.no_grad():
        ens(x1)
        t_single = timeit(lambda: ens(x1), 300)
        t_batch = timeit(lambda: ens(xb), 20) / len(xb)
    one = lambda: P.simulate(te["d"][:1], te["F"][:1], te["Tg"][:1], te["p"][:1])  # noqa: E731
    t_fwd = timeit(one, 3)
    t_fwd_batch = timeit(lambda: P.simulate(te["d"][:1000], te["F"][:1000], te["Tg"][:1000], te["p"][:1000]), 1) / 1000
    workers = D.WORKERS
    D.WORKERS = 1
    rng = np.random.default_rng(7)
    c1, rv1 = D.add_noise(te["gates"][:1], np.array([30.0]), rng)
    t_lsq_single = timeit(lambda: B.fit(c1, rv1, te["Tg"][:1], te["p"][:1]), 1)
    D.WORKERS = workers
    out["speed"] = {
        "nn_single_ms": t_single * 1e3,
        "nn_batched_us_per_signal": t_batch * 1e6,
        "lsq_batched_ms_per_fit": float(np.mean(lsq_times) * 1e3),
        "lsq_batched_workers": workers,
        "lsq_single_s": t_lsq_single,
        "lsq_forward_evals_per_fit": int(n_evals_lsq),
        "hybrid_batched_ms_per_fit": float(np.mean(hyb_times) * 1e3),
        "hybrid_forward_evals_per_fit": int(n_evals_hybrid),
        "forward_single_ms": t_fwd * 1e3,
        "forward_batched_us_per_particle": t_fwd_batch * 1e6,
        "rk4_steps": int(len(P.time_grid()) - 1),
    }
    print(json.dumps(out["speed"], indent=1))
    (C.RESULTS_DIR / "metrics.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(C.RESULTS_DIR / "predictions.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in pred.items()})


if __name__ == "__main__":
    main()
