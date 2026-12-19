"""Export for the browser (python -m soot.export).

Writes
* export/models/mono.json + mono.bin: the size network (ensemble of 5). The JSON manifest holds the
  architecture, normalisation, variance scale and feature recipe; the .bin holds the weights as
  little-endian float16 if that leaves every reported metric unchanged, else float32;
* export/models/precision.json: that check, metric by metric;
* export/soot-params.json: every constant of the forward model (physics, laser, detection gates,
  integration schedule, noise model), read by the plain-TypeScript port;
* export/test_vectors.json: Python reference outputs that both TypeScript ports must reproduce.
"""

import hashlib
import json

import numpy as np
import torch

from . import config as C
from . import data as D
from . import physics as P
from .models import features, load_ensemble, n_params
from .train import load_split


def forward_params() -> dict:
    return {
        "format": "inverse-soot-forward/v1",
        "units": "SI (m, s, K, Pa, J); fluence in J/m^2 (1 J/cm^2 = 1e4 J/m^2)",
        "constants": {"kB": C.KB, "h": C.HP, "c": C.CL, "R": C.RG},
        "soot": {"rho": C.RHO_S, "cs_coef": list(C.CS_COEF), "E_m": C.E_M},
        "laser": {"lambda": C.LAMBDA_LASER, "fwhm": C.PULSE_FWHM},
        "conduction": {"alpha_T": C.ALPHA_T, "W_air": C.W_AIR, "gamma_coef": list(C.GAMMA_COEF),
                       "kappa_300": C.KAPPA_300, "kappa_exp": C.KAPPA_EXP},
        "sublimation": {"p_ref": C.P_REF, "T_ref": C.T_REF, "dH_v": C.DH_V, "W_v": C.W_V,
                        "alpha_M": C.ALPHA_M, "d_min": C.D_MIN},
        "derived": {"sigma_t": float(P.SIGMA_T), "rad_coef": float(P.RAD_COEF)},
        "detection": {"lambdas": list(C.LAMBDA_DET), "gate_edges": C.GATE_EDGES.tolist(), "sample_dt": C.SAMPLE_DT},
        "schedule": [list(s) for s in C.SCHEDULE],
        "noise": {"ENF": C.ENF, "read_frac": C.READ_FRAC},
        "ranges": {"d": list(C.D_RANGE), "F": list(C.F_RANGE), "Tg": list(C.TG_RANGE), "p": list(C.P_RANGE),
                   "snr": list(C.SNR_RANGE)},
    }


def weight_arrays(ens) -> list[np.ndarray]:
    """All weights in file order: for each member, for each layer, weight (out x in) then bias."""
    out = []
    for m in ens.members:
        for lin in (mod for mod in m.net if isinstance(mod, torch.nn.Linear)):
            out += [lin.weight.detach().numpy().ravel(), lin.bias.detach().numpy().ravel()]
    return out


def ensemble_with_dtype(name: str, dtype):
    """The ensemble in float64 arithmetic with its weights rounded to `dtype`, as the TypeScript
    inference runs it (normalisation constants stay float32)."""
    ens = load_ensemble(name).double()
    with torch.no_grad():
        for m in ens.members:
            for lin in (mod for mod in m.net if isinstance(mod, torch.nn.Linear)):
                for prm in (lin.weight, lin.bias):
                    prm.copy_(prm.to(dtype).to(torch.float64))
            for buf in m.norm.buffers():
                buf.copy_(buf.to(torch.float32).to(torch.float64))
    return ens


# Precision at which docs/report.typ and README.md report each metric (fraction units).
REPORTED_DIGITS = {"median_abs_rel_err": 4, "p90_abs_rel_err": 4, "bias_ln": 4, "median_sigma_ln": 4,
                   "coverage_68": 3, "coverage_95": 3}


def precision_check(name: str = "mono") -> dict:
    """Re-run the network part of the evaluation (same seeded noisy test signals) with float16 and
    float32 weights in float64 arithmetic, and compare every reported metric to results/metrics.json."""
    from .evaluate import metrics as eval_metrics

    reported = json.loads((C.RESULTS_DIR / "metrics.json").read_text())["by_snr"]
    te = load_split("test")
    n = len(te["d"])
    ln_d = np.log(te["d"] / 1e-9)
    ref = load_ensemble(name)
    s = ref.var_scale
    variants = {"float16": ensemble_with_dtype(name, torch.float16), "float32": ensemble_with_dtype(name, torch.float32)}
    out = {"reported_digits": REPORTED_DIGITS, "by_snr": {}, "max_abs_diff_mean_ln_d": {}, "max_rel_diff_var": {}}
    worst = {k: (0.0, 0.0) for k in variants}
    unchanged = {k: True for k in variants}
    for i, snr in enumerate(C.SNR_LEVELS):
        rng = np.random.default_rng(C.SEED_NOISE_TEST + i)  # identical to soot.evaluate
        counts, _ = D.add_noise(te["gates"], np.full(n, snr), rng)
        x = features(counts, te["Tg"], te["p"])
        with torch.no_grad():
            m32, v32, _, _ = ref(torch.tensor(x, dtype=torch.float32))
        key = f"{snr:g}"
        row = {}
        for k, ens in variants.items():
            with torch.no_grad():
                m, v, _, _ = ens(torch.tensor(x, dtype=torch.float64))
            m, v = m[:, 0].numpy(), v[:, 0].numpy()
            dm = float(np.max(np.abs(m - m32[:, 0].double().numpy())))
            dv = float(np.max(np.abs(v / v32[:, 0].double().numpy() - 1)))
            worst[k] = (max(worst[k][0], dm), max(worst[k][1], dv))
            got = eval_metrics(m - ln_d, np.sqrt(v * s))
            cmp = {}
            for mk, dg in REPORTED_DIGITS.items():
                a, b = round(got[mk], dg), round(reported[key]["nn"][mk], dg)
                cmp[mk] = {"reported": b, "recomputed": a, "same": a == b}
                unchanged[k] &= a == b
            row[k] = cmp
        out["by_snr"][key] = row
    for k in variants:
        out["max_abs_diff_mean_ln_d"][k], out["max_rel_diff_var"][k] = worst[k]
    out["metrics_unchanged"] = unchanged
    out["chosen_dtype"] = "float16" if unchanged["float16"] else "float32"
    return out


def model_spec(name: str, dtype: str) -> tuple[dict, bytes]:
    ens = load_ensemble(name)
    np_dtype = "<f2" if dtype == "float16" else "<f4"
    w = np.concatenate(weight_arrays(ens))
    blob = w.astype(np_dtype).tobytes()
    lin = [mod for mod in ens.members[0].net if isinstance(mod, torch.nn.Linear)]
    layers = [{"in": l.weight.shape[1], "out": l.weight.shape[0], "activation": "silu" if i < len(lin) - 1 else "linear"}
              for i, l in enumerate(lin)]
    # shortest decimal that rounds back to the same float32 (the loader applies Math.fround)
    members = [{k: [float(str(x)) for x in v.numpy().astype(np.float32)] for k, v in m.norm.state_dict().items()}
               for m in ens.members]
    spec = {
        "format": "inverse-soot-model/v2",
        "model": name,
        "targets": ["ln(d / 1 nm)"] if ens.members[0].n_out == 1 else ["ln(CMD / 1 nm)", "ln(sigma_g)"],
        "n_members": len(ens.members),
        "n_params": n_params(ens),
        "layers": layers,
        "silu": "silu(x) = x / (1 + exp(-x))",
        "output": "last layer gives [mu_s, raw]; var_s = softplus(raw) + 1e-6 (softplus(x) = x for x > 20); "
                  "mu = mu_s * y_std + y_mean; var = var_s * y_std^2",
        "ensemble": "mean = average of mu; var = average of (var + (mu - mean)^2); then var *= var_scale",
        "var_scale": ens.var_scale,
        "features": "counts (2 x 64 gates, blue then red); rate = counts / gate_samples; total = sum of red counts; "
                    "x = 1000 * rate / total (blue gates, then red gates), then Tg / 1000 K, ln(p / 1e5 Pa); "
                    "standardised per member: (x - x_mean) / x_std",
        "gate_samples": D.GATE_SAMPLES.tolist(),
        "normalisation": members,
        "normalisation_dtype": "float32 (shortest round-trip decimals; apply Math.fround)",
        "weights": {
            "file": f"{name}.bin",
            "dtype": dtype,
            "byte_order": "little-endian",
            "order": "for each member, for each layer: weight (out x in, row-major) then bias",
            "count": int(w.size),
            "bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
        },
    }
    return spec, blob


def main():
    out = C.EXPORT_DIR
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "soot-params.json").write_text(json.dumps(forward_params(), indent=1))
    prec = precision_check("mono")
    dtype = prec["chosen_dtype"]
    (out / "models" / "precision.json").write_text(json.dumps(prec, indent=1))
    for stale in (out / "models").glob("mono.*"):
        stale.unlink()
    spec, blob = model_spec("mono", dtype)
    (out / "models" / "mono.json").write_text(json.dumps(spec, separators=(",", ":")))
    (out / "models" / "mono.bin").write_bytes(blob)
    print(f"mono: {spec['n_params']} parameters, weights {dtype}: {len(blob) / 1024:.0f} KB + manifest "
          f"{(out / 'models' / 'mono.json').stat().st_size / 1024:.0f} KB; float16 leaves metrics unchanged: "
          f"{prec['metrics_unchanged']['float16']}, max |d mean ln d| {prec['max_abs_diff_mean_ln_d']['float16']:.2e}")

    # Forward-model vectors: a spread of sizes, fluences and gas states, incl. strong sublimation.
    rng = np.random.default_rng(0)
    cases = [(5e-9, 0.40e4, 1800.0, 1e5), (80e-9, 0.08e4, 1400.0, 0.5e5), (30e-9, 0.15e4, 1800.0, 1e5)]
    for _ in range(5):
        cases.append((float(np.exp(rng.uniform(np.log(5e-9), np.log(80e-9)))), float(rng.uniform(*C.F_RANGE)),
                      float(rng.uniform(*C.TG_RANGE)), float(np.exp(rng.uniform(np.log(0.5e5), np.log(2e5))))))
    cases_a = np.array(cases)
    g, (t, T, d) = P.simulate(*cases_a.T, traces=True)
    probe = [0, 500, 1000, 2000, 2400, 3000, len(t) - 1]
    fwd = {
        "cases": [dict(zip(("d", "F", "Tg", "p"), c)) for c in cases],
        "n_times": int(len(t)),
        "probe_index": probe,
        "T": T[:, probe].tolist(),
        "d": d[:, probe].tolist(),
        "gates": g.tolist(),
        "counts_snr30": D.scale_to_counts(g, np.full(len(g), 30.0))[0].tolist(),
    }

    # Network vectors: 32 noisy test signals at mixed SNR.
    te = load_split("test")
    idx = rng.integers(0, len(te["d"]), 32)
    snr = np.exp(rng.uniform(np.log(3), np.log(300), 32))
    counts, _ = D.add_noise(te["gates"][idx], snr, rng)
    x = features(counts, te["Tg"][idx], te["p"][idx])
    ens = load_ensemble("mono")
    ensx = ensemble_with_dtype("mono", torch.float16 if dtype == "float16" else torch.float32)
    with torch.no_grad():
        m32, v32, _, _ = ens(torch.tensor(x, dtype=torch.float32))
        mx, vx, _, _ = ensx(torch.tensor(x, dtype=torch.float64))
    s = ens.var_scale
    nn = {
        "weights_dtype": dtype,
        "counts": counts.tolist(),
        "Tg": te["Tg"][idx].tolist(),
        "p": te["p"][idx].tolist(),
        "features": x.tolist(),
        # the exported (rounded) weights in float64 arithmetic: what the TypeScript code must reproduce
        "mean_exported": mx[:, 0].numpy().tolist(),
        "var_exported": (vx[:, 0].numpy() * s).tolist(),
        # the trained float32 model, as evaluated in results/metrics.json
        "mean_trained": m32[:, 0].double().numpy().tolist(),
        "var_trained": (v32[:, 0].double().numpy() * s).tolist(),
    }
    (out / "test_vectors.json").write_text(json.dumps({"forward": fwd, "model": nn}))


if __name__ == "__main__":
    main()
