"""Train the two ensembles (python -m soot.train).

* mono: primary-particle diameter d from monodisperse signals (the main experiment)
* poly: count median diameter and geometric standard deviation from lognormal ensembles

Fresh detector noise is drawn every epoch, at a peak SNR log-uniform in SNR_RANGE, so the network
never sees the same noisy signal twice. The validation set has fixed noise. Each member is trained
with the Gaussian negative log-likelihood; the best epoch on validation is kept. Afterwards one
variance scale factor for the ensemble is fitted on validation (recalibration) and stored.
"""

import json
import time

import numpy as np
import torch

from . import config as C
from .data import add_noise, log_uniform
from .models import Ensemble, GaussianMLP, features, n_params, targets

EPOCHS = 100
BATCH = 256
LR = 2e-3
WD = 1e-4


def load_split(name):
    z = np.load(C.DATA_DIR / f"{name}.npz")
    return {k: z[k] for k in z.files}


def noisy_features(split, rng, snr=None):
    n = len(split["d"])
    if snr is None:
        snr = log_uniform(rng, *C.SNR_RANGE, n)
    counts, _ = add_noise(split["gates"], snr, rng)
    return features(counts, split["Tg"], split["p"])


def gaussian_nll(mu, var, y):
    return 0.5 * (torch.log(var) + (y - mu) ** 2 / var).sum(-1).mean()


def train_member(k, name, train, val_x, val_y, y_tr, device, log):
    torch.manual_seed(C.SEED_TORCH + 100 * k)
    rng = np.random.default_rng(1000 + 100 * k + (7 if name == "poly" else 0))
    n_out = y_tr.shape[1]
    model = GaussianMLP(n_out=n_out).to(device)
    # Standardisation from one noisy draw of the training set.
    x0 = noisy_features(train, np.random.default_rng(999))
    nm = model.norm
    nm.x_mean.copy_(torch.tensor(x0.mean(0)))
    nm.x_std.copy_(torch.tensor(x0.std(0) + 1e-6))
    nm.y_mean.copy_(torch.tensor(y_tr.mean(0)))
    nm.y_std.copy_(torch.tensor(y_tr.std(0)))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps = EPOCHS * int(np.ceil(len(y_tr) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    ys = (torch.tensor(y_tr, dtype=torch.float32, device=device) - nm.y_mean) / nm.y_std
    vx = torch.tensor(val_x, dtype=torch.float32, device=device)
    vy = torch.tensor(val_y, dtype=torch.float32, device=device)
    best, best_state, hist = np.inf, None, []
    for ep in range(EPOCHS):
        model.train()
        x = torch.tensor(noisy_features(train, rng), dtype=torch.float32, device=device)
        xs = (x - nm.x_mean) / nm.x_std
        perm = torch.randperm(len(ys), device=device)
        tot = 0.0
        for i in range(0, len(ys), BATCH):
            b = perm[i : i + BATCH]
            mu, var = model.forward_std(xs[b])
            loss = gaussian_nll(mu, var, ys[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            mu, var = model(vx)
            vnll = gaussian_nll(mu, var, vy).item()
            vrmse = torch.sqrt(((mu - vy) ** 2).mean(0)).cpu().numpy()
        hist.append({"epoch": ep, "train_nll": tot / len(ys), "val_nll": vnll, "val_rmse": vrmse.tolist()})
        if vnll < best:
            best = vnll
            best_state = {kk: v.detach().clone().cpu() for kk, v in model.state_dict().items()}
        if ep % 20 == 0 or ep == EPOCHS - 1:
            log(f"  [{name} {k}] epoch {ep:3d} train NLL {tot / len(ys):+.4f} val NLL {vnll:+.4f} val RMSE {np.round(vrmse, 4)}")
    model.load_state_dict(best_state)
    return model.cpu().eval(), hist


def fit_var_scale(ens, val_x, val_y):
    """The variance factor s that minimises the validation NLL of the ensemble Gaussian:
    s = mean(z^2) over all outputs, with z the standardised residual."""
    with torch.no_grad():
        m, v, _, _ = ens(torch.tensor(val_x, dtype=torch.float32))
    z2 = ((torch.tensor(val_y, dtype=torch.float32) - m) ** 2 / v).numpy()
    return float(z2.mean())


def train_ensemble(name, log):
    poly = name == "poly"
    train = load_split("train_poly" if poly else "train")
    val = load_split("val_poly" if poly else "val")
    y_tr = targets(train["d"], train.get("sigma_g"))
    val_y = targets(val["d"], val.get("sigma_g"))
    val_x = noisy_features(val, np.random.default_rng(C.SEED_VAL * 7))
    device = C.pick_device()
    log(f"{name}: {len(y_tr)} training signals, device {device}")
    members, hists = [], []
    t0 = time.time()
    for k in range(C.N_ENSEMBLE):
        m, h = train_member(k, name, train, val_x, val_y, y_tr, device, log)
        members.append(m)
        hists.append(h)
    ens = Ensemble(members).eval()
    s = fit_var_scale(ens, val_x, val_y)
    log(f"{name}: trained in {time.time() - t0:.0f} s, {n_params(ens)} parameters, validation variance scale {s:.3f}")
    C.CKPT_DIR.mkdir(exist_ok=True)
    torch.save(
        {"n_out": y_tr.shape[1], "var_scale": s, "members": [m.state_dict() for m in members]},
        C.CKPT_DIR / f"{name}.pt",
    )
    (C.CKPT_DIR / f"{name}.json").write_text(
        json.dumps({"n_params": n_params(ens), "var_scale": s, "seconds": time.time() - t0, "history": hists})
    )


def recalibrate(name, log):
    """Refit only the variance scale of a trained ensemble (python -m soot.train --recalibrate)."""
    from .models import load_ensemble

    poly = name == "poly"
    val = load_split("val_poly" if poly else "val")
    val_y = targets(val["d"], val.get("sigma_g"))
    val_x = noisy_features(val, np.random.default_rng(C.SEED_VAL * 7))
    ens = load_ensemble(name)
    s = fit_var_scale(ens, val_x, val_y)
    state = torch.load(C.CKPT_DIR / f"{name}.pt", weights_only=True)
    state["var_scale"] = s
    torch.save(state, C.CKPT_DIR / f"{name}.pt")
    info = json.loads((C.CKPT_DIR / f"{name}.json").read_text())
    info["var_scale"] = s
    (C.CKPT_DIR / f"{name}.json").write_text(json.dumps(info))
    log(f"{name}: validation variance scale {s:.3f}")


def main():
    import sys

    torch.set_num_threads(min(16, torch.get_num_threads()))
    for name in ("mono", "poly"):
        (recalibrate if "--recalibrate" in sys.argv else train_ensemble)(name, print)


if __name__ == "__main__":
    main()
