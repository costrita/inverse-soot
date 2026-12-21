"""Draw every figure into graphs/ as PNG and PDF (python -m soot.plots).

Monochrome-friendly: methods are told apart by line style, marker and grey level, not by colour.

python -m soot.plots --svg-neutral writes language-neutral SVGs to graphs/svg/ instead, with every
text keyed for translation (see soot/svg_neutral.py); the PNG and PDF are left alone.
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from . import config as C
from . import data as D
from . import physics as P

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "0.9",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "figure.dpi": 110,
    }
)

NN = dict(color="0.0", ls="-", marker="o", lw=1.6, ms=4)
LSQ = dict(color="0.5", ls="--", marker="s", lw=1.6, ms=4)
HYB = dict(color="0.3", ls="-.", marker="^", lw=1.3, ms=4)
SIZES = (5e-9, 10e-9, 20e-9, 40e-9, 80e-9)
SHADES = ("0.0", "0.2", "0.4", "0.55", "0.7")
STYLES = ("-", "--", "-.", ":", (0, (5, 1, 1, 1)))
BASE = dict(F=0.15e4, Tg=1800.0, p=1e5)


SVG = None  # an svg_neutral.Exporter in --svg-neutral mode

# --svg-neutral: the site image each figure replaces, and its size in bytes (the SVG's gzip budget)
SITE = {g: (f"src/assets/docs/soot/{g.replace('_', '-')}.webp", b) for g, b in (
    ("calibration", 60998), ("error_vs_noise", 64570), ("failure_map", 49830), ("polydisperse", 63754),
    ("pred_vs_true", 124920), ("signals_vs_d", 72304), ("speed_accuracy", 56022), ("temperature_decays", 67724))}


def save(fig, name):
    if SVG is not None:
        SVG.save(fig, name)
        return
    C.GRAPHS_DIR.mkdir(exist_ok=True)
    fig.savefig(C.GRAPHS_DIR / f"{name}.png", dpi=200)
    fig.savefig(C.GRAPHS_DIR / f"{name}.pdf", metadata={"CreationDate": None})  # reproducible bytes
    plt.close(fig)


def gate_centres():
    e = C.GATE_EDGES
    return 0.5 * (e[1:] + e[:-1])


def fig_signals():
    d = np.array(SIZES)
    n = len(d)
    g, (t, T, dd) = P.simulate(d, np.full(n, BASE["F"]), np.full(n, BASE["Tg"]), np.full(n, BASE["p"]), traces=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    tn = t * 1e9
    for i in range(n):
        s = P.lii_signal(T[i : i + 1], dd[i : i + 1], C.LAMBDA_DET[1])[0]
        ax[0].plot(tn, s / s.max(), color=SHADES[i], ls=STYLES[i], lw=1.5, label=f"d = {d[i] * 1e9:.0f} nm")
    ax[0].set(xscale="log", yscale="log", ylim=(1e-4, 1.5), xlim=(1, 2000), xlabel="time after the laser peak (ns)",
              ylabel="red-channel signal / peak", title="(a) LII decay at 650 nm, F = 0.15 J/cm²")
    ax[0].legend(fontsize=8)
    # (b) one noisy measurement per size at SNR 30, as the detector gates see it
    rng = np.random.default_rng(3)
    tc = gate_centres() * 1e9
    for i in (0, 2, 4):
        noisy, _ = D.add_noise(g[i : i + 1], np.array([30.0]), rng)
        clean, _ = D.scale_to_counts(g[i : i + 1], np.array([30.0]))
        r = noisy[0, 1] / D.GATE_SAMPLES
        rc = clean[0, 1] / D.GATE_SAMPLES
        ax[1].plot(tc, r / rc.max(), ls="none", marker=".", color=SHADES[i], ms=5)
        ax[1].plot(tc, rc / rc.max(), color=SHADES[i], ls=STYLES[i], lw=1.2, label=f"d = {d[i] * 1e9:.0f} nm")
    ax[1].set(xscale="log", xlim=(1, 2000), xlabel="gate centre (ns)", ylabel="counts per sample / peak",
              title="(b) Gated and noisy, peak SNR 30")
    ax[1].legend(fontsize=8)
    save(fig, "signals_vs_d")


def fig_temperatures():
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.7))
    fig.subplots_adjust(wspace=0.32)
    d = np.array(SIZES)
    n = len(d)
    g, (t, T, dd) = P.simulate(d, np.full(n, BASE["F"]), np.full(n, BASE["Tg"]), np.full(n, BASE["p"]), traces=True)
    tn = t * 1e9
    tc = gate_centres() * 1e9
    for i in range(n):
        ax[0].plot(tn, T[i], color=SHADES[i], ls=STYLES[i], lw=1.5, label=f"{d[i] * 1e9:.0f} nm")
        Tp = P.ratio_temperature(g[i, 0] / g[i, 1])
        ok = (g[i, 0] > 0.02 * g[i, 0].max()) & (g[i, 1] > 0.02 * g[i, 1].max()) & (tc > 1)
        ax[0].plot(tc[ok][::2], Tp[ok][::2], ls="none", marker="o", mfc="white", color=SHADES[i], ms=3)
    ax[0].set(xscale="log", xlim=(1, 2000), xlabel="time after the laser peak (ns)", ylabel="particle temperature (K)",
              title="(a) Cooling by size (F = 0.15 J/cm²)")
    ax[0].legend(fontsize=8, title="lines: model, circles:\ntwo-colour pyrometry", title_fontsize=7)
    Fs = np.array([0.08, 0.15, 0.25, 0.40]) * 1e4
    _, (t, T, dd) = P.simulate(np.full(4, 30e-9), Fs, np.full(4, 1800.0), np.full(4, 1e5), traces=True)
    for i in range(4):
        ax[1].plot(t * 1e9, T[i], color=SHADES[i], ls=STYLES[i], lw=1.5, label=f"{Fs[i] / 1e4:.2f} J/cm²")
        ax[2].plot(t * 1e9, dd[i] * 1e9, color=SHADES[i], ls=STYLES[i], lw=1.5, label=f"{Fs[i] / 1e4:.2f} J/cm²")
    ax[1].set(xlim=(-20, 300), xlabel="time (ns)", ylabel="particle temperature (K)", title="(b) Fluence, d = 30 nm")
    ax[1].legend(fontsize=8)
    ax[2].set(xlim=(-20, 60), xlabel="time (ns)", ylabel="diameter (nm)", title="(c) Sublimation shrinks the particle")
    save(fig, "temperature_decays")


def load():
    m = json.loads((C.RESULTS_DIR / "metrics.json").read_text())
    p = np.load(C.RESULTS_DIR / "predictions.npz")
    return m, p


def fig_pred_vs_true(m, p):
    d = p["true_d"] * 1e9
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    fig.subplots_adjust(wspace=0.28)
    a = ax[0]
    a.scatter(d, np.exp(p["lsq_ln_d_3"]), s=4, color="0.6", lw=0, label="least squares")
    a.scatter(d, np.exp(p["nn_mu_3"]), s=4, color="0.0", lw=0, label="neural network")
    a.plot([4, 100], [4, 100], color="0.75", lw=1)
    a.set(xscale="log", yscale="log", xlim=(4, 100), ylim=(3, 130), xlabel="true diameter (nm)",
          ylabel="estimated diameter (nm)", title="(a) Estimated against true\npeak SNR 3")
    a.title.set_fontsize(9.5)
    a.legend(fontsize=8, markerscale=3)
    for a, (name, est, sig, tag) in zip(
        ax[1:],
        (("Neural network", p["nn_mu_30"], np.sqrt(p["nn_var_30"]), "nn"),
         ("Least squares", p["lsq_ln_d_30"], p["lsq_sigma_30"], "lsq")),
    ):
        rel = np.expm1(est - np.log(d)) * 100
        a.scatter(d, rel, s=3, color="0.3", lw=0, alpha=0.6)
        order = np.argsort(d)
        k = 101
        sig_s = np.convolve(sig[order], np.ones(k) / k, mode="valid") * 100
        d_s = d[order][k // 2 : -(k // 2)]
        a.plot(d_s, 2 * sig_s, color="0.0", lw=1.2, ls="--", label="±2σ stated (running mean)")
        a.plot(d_s, -2 * sig_s, color="0.0", lw=1.2, ls="--")
        a.axhline(0, color="0.75", lw=1)
        mm = m["by_snr"]["30"][tag]
        a.set(xscale="log", xlim=(4.5, 90), ylim=(-6, 6), xlabel="true diameter (nm)", ylabel="relative error (%)",
              title=f"({'b' if tag == 'nn' else 'c'}) {name}, peak SNR 30\nmedian {100 * mm['median_abs_rel_err']:.2f} %, "
                    f"68 % coverage {100 * mm['coverage_68']:.0f} %")
        a.title.set_fontsize(9.5)
        a.legend(fontsize=8, loc="lower right")
    for a in ax:
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_xticks([5, 10, 20, 40, 80])
        a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax[0].set_yticks([5, 10, 20, 40, 80])
    save(fig, "pred_vs_true")


def fig_error_vs_noise(m):
    snr = np.array(m["snr_levels"])
    keys = [f"{s:g}" for s in snr]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for meth, st, lab in (("nn", NN, "Neural network"), ("lsq", LSQ, "Least squares"), ("hybrid", HYB, "Hybrid (NN start + 4 LM steps)")):
        med = [m["by_snr"][k][meth]["median_abs_rel_err"] * 100 for k in keys]
        p90 = [m["by_snr"][k][meth]["p90_abs_rel_err"] * 100 for k in keys]
        ax[0].plot(snr, med, label=f"{lab}, median", **st)
        if meth != "hybrid":
            ax[0].plot(snr, p90, color=st["color"], ls=":", marker=st["marker"], mfc="white", ms=4, lw=1.2,
                       label=f"{lab}, 90th percentile")
        if meth != "hybrid":
            sig = [m["by_snr"][k][meth]["median_sigma_ln"] * 100 for k in keys]
            ax[1].plot(snr, sig, label=lab, **st)
    ax[0].set(xscale="log", yscale="log", xlabel="peak SNR per 1 ns sample", ylabel="|relative error| in d (%)",
              title="(a) Accuracy against detector noise")
    ax[0].legend(fontsize=8)
    ax[1].set(xscale="log", yscale="log", xlabel="peak SNR per 1 ns sample", ylabel="median predicted σ(ln d) (%)",
              title="(b) Stated uncertainty")
    ax[1].legend(fontsize=8)
    save(fig, "error_vs_noise")


def fig_calibration(m):
    lv = np.array(m["coverage_levels"])
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for a, k in zip(ax, ("3", "30", "300")):
        r = m["by_snr"][k]
        a.plot([0, 1], [0, 1], color="0.75", lw=1)
        a.plot(lv, r["nn"]["coverage_curve"], label="Network (recalibrated)", **NN)
        a.plot(lv, r["nn_uncalibrated"]["coverage_curve"], color="0.0", ls=":", lw=1.2, label="Network (raw ensemble)")
        a.plot(lv, r["lsq"]["coverage_curve"], label="Least squares (linearised)", **LSQ)
        a.set(xlabel="nominal probability of the interval", title=f"peak SNR {k}", xlim=(0, 1), ylim=(0, 1))
    ax[0].set_ylabel("fraction of true d inside")
    ax[0].legend(fontsize=8)
    save(fig, "calibration")


def fig_speed(m):
    s = m["speed"]
    costs_path = C.EXPORT_DIR / "costs.json"
    ts = json.loads(costs_path.read_text()) if costs_path.exists() else {}
    err = {k: m["by_snr"]["30"][k]["median_abs_rel_err"] * 100 for k in ("nn", "lsq", "hybrid")}
    w = s["lsq_batched_workers"]
    rows = [
        ("Network, PyTorch, batched", s["nn_batched_us_per_signal"] * 1e-6, "nn"),
        ("Network, PyTorch, one signal", s["nn_single_ms"] * 1e-3, "nn"),
    ]
    if ts:
        rows.append(("Network, TypeScript, one signal", ts["nn_ms_per_call"] * 1e-3, "nn"))
    rows += [(f"Hybrid, NumPy, batched on {w} cores", s["hybrid_batched_ms_per_fit"] * 1e-3, "hybrid")]
    if ts:
        rows.append((f"Hybrid, TypeScript ({s['hybrid_forward_evals_per_fit']} model runs, est.)",
                     ts["forward_ms_per_call"] * 1e-3 * s["hybrid_forward_evals_per_fit"], "hybrid"))
    rows.append((f"Least squares, NumPy, batched on {w} cores", s["lsq_batched_ms_per_fit"] * 1e-3, "lsq"))
    if ts:
        rows.append((f"Least squares, TypeScript ({s['lsq_forward_evals_per_fit']} model runs, est.)",
                     ts["forward_ms_per_call"] * 1e-3 * s["lsq_forward_evals_per_fit"], "lsq"))
    rows.append(("Least squares, NumPy, one signal", s["lsq_single_s"], "lsq"))
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.0))
    shade = {"nn": "0.1", "hybrid": "0.45", "lsq": "0.7"}
    y = np.arange(len(rows))[::-1]
    for yi, (lab, t, k) in zip(y, rows):
        ax.barh(yi, t, color=shade[k], height=0.6)
        txt = f"{t * 1e6:.0f} µs" if t < 1e-3 else (f"{t * 1e3:.1f} ms" if t < 1 else f"{t:.1f} s")
        ax.text(t * 1.4, yi, f"{txt}   (median error {err[k]:.2f} %)", va="center", fontsize=8)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.set(xscale="log", xlabel="time per estimate (s), one desktop CPU", xlim=(1e-7, 1e3),
           title="Speed, with the accuracy at peak SNR 30")
    ax.grid(axis="y", visible=False)
    save(fig, "speed_accuracy")


def fig_failure_map(p, snr="30"):
    d, F = p["true_d"], p["true_F"]
    db = np.geomspace(*C.D_RANGE, 9)
    fb = np.linspace(*C.F_RANGE, 5)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    grids = []
    for est in (p[f"nn_mu_{snr}"], p[f"lsq_ln_d_{snr}"]):
        rel = np.abs(np.expm1(est - np.log(d / 1e-9))) * 100
        grid = np.full((4, 8), np.nan)
        for i in range(8):
            for j in range(4):
                sel = (d >= db[i]) & (d < db[i + 1]) & (F >= fb[j]) & (F < fb[j + 1])
                if sel.any():
                    grid[j, i] = np.median(rel[sel])
        grids.append(grid)
    vmax = max(np.nanmax(g) for g in grids)
    for a, name, grid in zip(ax, ("Neural network", "Least squares"), grids):
        im = a.pcolormesh(db * 1e9, fb / 1e4, grid, cmap="Greys", vmin=0, vmax=vmax)
        for i in range(8):
            for j in range(4):
                xc, yc = np.sqrt(db[i] * db[i + 1]) * 1e9, 0.5 * (fb[j] + fb[j + 1]) / 1e4
                v = grid[j, i]
                a.text(xc, yc, f"{v:.1f}", ha="center", va="center", fontsize=7,
                       color="white" if v > 0.6 * vmax else "black")
        a.set(xscale="log", xlabel="true diameter (nm)", title=f"{name}: median |error| (%), SNR {snr}")
        a.set_xticks([5, 10, 20, 40, 80], ["5", "10", "20", "40", "80"])
        a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        a.grid(False)
        fig.colorbar(im, ax=a, fraction=0.05)
    ax[0].set_ylabel("fluence (J/cm²)")
    save(fig, "failure_map")


def fig_poly(m, p, snr="100"):
    cmd, sg = p["poly_true_d"] * 1e9, p["poly_true_sigma_g"]
    mu, var = p[f"poly_mu_{snr}"], p[f"poly_var_{snr}"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    fig.subplots_adjust(wspace=0.3)
    ax[0].scatter(cmd, np.exp(mu[:, 0]), s=3, color="0.25", alpha=0.6, lw=0)
    ax[0].plot([4, 100], [4, 100], color="0.6", lw=1)
    r = m["poly"]["by_snr"][snr]
    ax[0].set(xscale="log", yscale="log", xlim=(4, 100), ylim=(4, 100), xlabel="true CMD (nm)", ylabel="network CMD (nm)",
              title=f"(a) Count median diameter\nmedian error {100 * r['cmd']['median_abs_rel_err']:.0f} %")
    ax[1].scatter(sg, np.exp(mu[:, 1]), s=3, color="0.25", alpha=0.6, lw=0)
    ax[1].plot([1, 1.6], [1, 1.6], color="0.6", lw=1)
    ax[1].axhline(np.mean(sg), color="0.6", ls=":", lw=1)
    ax[1].set(xlim=(0.98, 1.62), ylim=(0.98, 1.62), xlabel="true σg", ylabel="network σg",
              title=f"(b) Width: RMSE {r['sigma_g_rmse']:.3f} (prior {r['sigma_g_prior_rmse']:.3f})")
    n = len(p["poly_lsq_ln_d_100"])
    fit = np.exp(p["poly_lsq_ln_d_100"])
    ls = np.log(sg[:n])
    ax[2].scatter(sg[:n], fit / cmd[:n], s=4, color="0.25", alpha=0.6, lw=0, label="monodisperse fit / CMD")
    xs = np.linspace(1, 1.6, 50)
    for k, (q, st) in enumerate(((2.5, "--"), (3.5, ":"))):
        ax[2].plot(xs, np.exp(q * np.log(xs) ** 2), color="0.0", ls=st, lw=1.2, label=["d32 / CMD", "d43 / CMD"][k])
    ax[2].set(xlabel="true σg", ylabel="fitted diameter / CMD", title="(c) A monodisperse fit sees a larger size")
    ax[2].legend(fontsize=8)
    fig.suptitle(f"Lognormal size distributions, peak SNR {snr}", y=1.02, fontsize=10)
    save(fig, "polydisperse")


def main():
    fig_signals()
    fig_temperatures()
    m, p = load()
    fig_pred_vs_true(m, p)
    fig_error_vs_noise(m)
    fig_calibration(m)
    fig_speed(m)
    fig_failure_map(p)
    fig_poly(m, p)


def main_svg():
    global SVG
    from .svg_neutral import Exporter

    SVG = Exporter("soot", C.GRAPHS_DIR / "svg", SITE)
    main()
    SVG.finish("inverse-soot")


if __name__ == "__main__":
    main_svg() if "--svg-neutral" in sys.argv[1:] else main()
