"""Neural network: a deep ensemble of heteroscedastic MLPs (Lakshminarayanan et al. 2017).

Each member maps the normalised two-colour LII decay plus the known gas temperature and pressure
to a Gaussian over ln(d / 1 nm) (and ln sigma_g for the polydisperse model): a mean and a variance.
The ensemble prediction is the mixture of the members, summarised by its mean and variance.
"""

import numpy as np
import torch
from torch import nn

from . import config as C
from .data import GATE_SAMPLES

N_FEATURES = 2 * C.N_GATES + 2


def features(counts, Tg, p) -> np.ndarray:
    """Network inputs from noisy counts (n, 2, G) and the known gas state.

    The absolute signal level is unknown in practice (particle number density, collection
    efficiency), so the decay of both channels is divided by the total red-channel counts; the
    ratio between the channels, which carries the temperature, is kept. Units: per mille of the
    red total, per digitiser sample. Before standardisation."""
    counts = np.asarray(counts, dtype=float)
    rate = counts / GATE_SAMPLES
    total = counts[:, 1, :].sum(-1, keepdims=True)
    x = 1000.0 * rate / total[:, :, None]
    gas = np.stack([np.asarray(Tg, dtype=float) / 1000.0, np.log(np.asarray(p, dtype=float) / 1e5)], -1)
    return np.concatenate([x.reshape(len(counts), -1), gas], -1)


def targets(d, sigma_g=None) -> np.ndarray:
    y = [np.log(np.asarray(d) / 1e-9)]
    if sigma_g is not None:
        y.append(np.log(np.asarray(sigma_g)))
    return np.stack(y, -1)


class Normaliser(nn.Module):
    """Standardisation constants for inputs and targets, stored with the weights."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        for k, n in (("x_mean", n_in), ("x_std", n_in), ("y_mean", n_out), ("y_std", n_out)):
            self.register_buffer(k, torch.zeros(n) if "mean" in k else torch.ones(n))


class GaussianMLP(nn.Module):
    def __init__(self, n_in: int = N_FEATURES, n_out: int = 1, hidden=C.HIDDEN):
        super().__init__()
        layers, w = [], n_in
        for h in hidden:
            layers += [nn.Linear(w, h), nn.SiLU()]
            w = h
        layers.append(nn.Linear(w, 2 * n_out))
        self.net = nn.Sequential(*layers)
        self.n_out = n_out
        self.norm = Normaliser(n_in, n_out)

    def forward_std(self, xs):
        """Standardised inputs -> (mean, variance) in standardised target units."""
        out = self.net(xs)
        mu, raw = out[..., : self.n_out], out[..., self.n_out :]
        var = nn.functional.softplus(raw) + 1e-6
        return mu, var

    def forward(self, x):
        """Raw features -> (mean, variance) of the targets in physical units (ln nm, ln sigma_g)."""
        n = self.norm
        mu, var = self.forward_std((x - n.x_mean) / n.x_std)
        return mu * n.y_std + n.y_mean, var * n.y_std**2


class Ensemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        mus, vars_ = zip(*(m(x) for m in self.members))
        mu = torch.stack(mus)
        var = torch.stack(vars_)
        m = mu.mean(0)
        v = var.mean(0) + ((mu - m) ** 2).mean(0)  # mixture variance, without float32 cancellation
        return m, v, mu, var


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_ensemble(name: str, device="cpu") -> Ensemble:
    state = torch.load(C.CKPT_DIR / f"{name}.pt", map_location=device, weights_only=True)
    n_out = state["n_out"]
    members = []
    for sd in state["members"]:
        m = GaussianMLP(n_out=n_out)
        m.load_state_dict(sd)
        members.append(m.to(device).eval())
    ens = Ensemble(members).eval()
    ens.var_scale = float(state.get("var_scale", 1.0))
    return ens
