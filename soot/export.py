"""Export for the browser (python -m soot.export).

Writes
* export/models/mono.json: the size network (ensemble of 5), self-contained: architecture,
  normalisation, variance scale, feature recipe and weights as base64 little-endian float32;
* export/soot-params.json: every constant of the forward model (physics, laser, detection gates,
  integration schedule, noise model), read by the plain-TypeScript port;
* export/test_vectors.json: Python reference outputs that both TypeScript ports must reproduce.
"""

import base64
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


def model_spec(name: str) -> dict:
    ens = load_ensemble(name)
    chunks, members, layers = [], [], None
    for m in ens.members:
        lin = [mod for mod in m.net if isinstance(mod, torch.nn.Linear)]
        layers = [{"in": l.weight.shape[1], "out": l.weight.shape[0], "activation": "silu" if i < len(lin) - 1 else "linear"}
                  for i, l in enumerate(lin)]
        for l in lin:
            chunks += [l.weight.detach().numpy().astype("<f4").ravel(), l.bias.detach().numpy().astype("<f4").ravel()]
        members.append({k: [float(x) for x in v.numpy().astype(np.float32)] for k, v in m.norm.state_dict().items()})
    blob = np.concatenate(chunks).astype("<f4").tobytes()
    return {
        "format": "inverse-soot-model/v1",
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
        "weights": {
            "dtype": "float32",
            "encoding": "base64, little-endian",
            "order": "for each member, for each layer: weight (out x in, row-major) then bias",
            "count": len(blob) // 4,
            "data": base64.b64encode(blob).decode("ascii"),
        },
    }


def main():
    out = C.EXPORT_DIR
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "soot-params.json").write_text(json.dumps(forward_params(), indent=1))
    spec = model_spec("mono")
    (out / "models" / "mono.json").write_text(json.dumps(spec, separators=(",", ":")))
    print(f"mono: {spec['n_params']} parameters, {(out / 'models' / 'mono.json').stat().st_size / 1024:.0f} KB")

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
    ens64 = load_ensemble("mono").double()
    with torch.no_grad():
        m32, v32, _, _ = ens(torch.tensor(x, dtype=torch.float32))
        m64, v64, _, _ = ens64(torch.tensor(x, dtype=torch.float64))
    s = ens.var_scale
    nn = {
        "counts": counts.tolist(),
        "Tg": te["Tg"][idx].tolist(),
        "p": te["p"][idx].tolist(),
        "features": x.tolist(),
        "mean_float64": m64[:, 0].numpy().tolist(),
        "var_float64": (v64[:, 0].numpy() * s).tolist(),
        "mean_float32": m32[:, 0].double().numpy().tolist(),
        "var_float32": (v32[:, 0].double().numpy() * s).tolist(),
    }
    (out / "test_vectors.json").write_text(json.dumps({"forward": fwd, "model": nn}))


if __name__ == "__main__":
    main()
