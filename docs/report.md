---
title: "Inverse soot: sizing soot primary particles from laser-induced incandescence with a neural network and a least-squares baseline"
author: Alex Costrita
date: December 2026
---

The typeset version, with the same content, is [`report.pdf`](report.pdf) (source
[`report.typ`](report.typ), references [`refs.bib`](refs.bib)). The numbers below come from
[`../results/metrics.json`](../results/metrics.json) and [`../export/costs.json`](../export/costs.json).

# Abstract

Time-resolved laser-induced incandescence (LII) infers the primary-particle size of soot from how
fast laser-heated particles cool. This report builds a standard nanosecond LII model (absorption,
conduction in the transition regime, sublimation with mass loss, radiation), generates synthetic
two-colour signals with photomultiplier noise, and inverts them in two ways. The first is a weighted
least-squares fit of the model (Levenberg–Marquardt, signal scale profiled out). The second is a deep
ensemble of five small heteroscedastic networks (125 770 parameters in total). The laser fluence is an
unknown nuisance; the gas temperature and pressure are known. On 2000 unseen signals per noise level,
the network's median error in the diameter is 7.8 % at a peak SNR of 3, 0.75 % at 30 and 0.12 % at 300,
against 8.4 %, 0.71 % and 0.07 % for least squares. After one validation-fitted variance scale, its 68 %
intervals cover 62–75 % of the true sizes up to SNR 30, but they are too wide at higher SNR. It runs in
0.17 ms in plain TypeScript, about a thousand times faster than the fit. Both methods fail in the same
regions (strong sublimation, small particles at low SNR), and both are biased by 10–21 % when the gas
temperature or the thermal accommodation coefficient is wrong. Model error, not the inversion method,
limits real LII sizing.

# 1. Introduction

Soot primary particles are nearly spherical carbon units of roughly 5–80 nm that form fractal
aggregates in flames. In time-resolved LII (TiRe-LII), a short laser pulse heats them to 3000–4500 K
and their thermal emission is recorded as they cool back to the gas temperature (Melton 1984; Will
et al. 1995). The heat stored scales with d³ and the heat lost by conduction with d², so in the
free-molecular regime the cooling time is proportional to d (Michelsen et al. 2015).

Recovering d from a decay is an inverse problem, usually solved by fitting a heat- and mass-transfer
model, often in a Bayesian framework that propagates parameter uncertainty (Hadwin et al. 2016;
Daun et al. 2007). Fitting needs many evaluations of a stiff ODE per signal. A network trained on
simulated signals amortises that cost. The questions here are how accurate it is compared with the
fit, whether its uncertainty can be trusted, how much faster it is, and where both break down.

**Relation to earlier work.** The project was inspired by the report
*Spectrometry of the signal emitted by soot particles exposed to an ultra-short laser pulse*. That
report was a feasibility study of a different diagnostic. It searched for second- and third-harmonic
generation (non-linear optics) from soot with an 800 nm femtosecond Ti:sapphire laser, on collected
soot and in a flame, and reviewed the theory of non-linear optics. No harmonic signal from soot was
detected in the time available. This work takes up the better-established part of the question, the
incandescence a laser-heated soot particle emits. It uses no result of that report.

**Why a nanosecond model.** The standard LII energy balance assumes the absorbed energy is
thermalised at once over the particle and that absorption is linear in the fluence. With a ~100 fs
pulse, the light first heats the electrons, which heat the lattice over picoseconds. At those
intensities multiphoton absorption and ionisation are also likely. Neither is described by the models
compared by Michelsen et al. (2007). After a few picoseconds the particle cools by the same mechanisms,
but the heating stage would need a two-temperature model with poorly known parameters. The nanosecond
model, used with Q-switched Nd:YAG lasers in practice, is the validated choice.

# 2. Forward model

## 2.1 Energy and mass balance

For an isolated spherical primary particle (Michelsen et al. 2007, 2015):

$$ \rho_s c_s(T)\,\frac{\pi d^3}{6}\,\frac{dT}{dt} = \dot Q_{abs} - \dot Q_{cond} - \dot Q_{sub} - \dot Q_{rad}, \qquad \frac{dM}{dt} = -\pi d^2 \alpha_M p_v(T) \sqrt{\frac{W_v}{2\pi R T}} $$

* absorption (Rayleigh): $\dot Q_{abs} = \pi^2 d^3 E(m) F q(t) / \lambda_L$, with a Gaussian q(t) of unit integral;
* conduction: free-molecular $\dot Q_{fm} = \frac{\pi d^2 \alpha_T p}{2T_g}\sqrt{\frac{R T_g}{2\pi W_a}}\frac{\gamma+1}{\gamma-1}(T - T_g)$,
  combined with the continuum $\dot Q_c = 2\pi d\kappa(T_g)(T-T_g)$ as $\dot Q_{fm}\dot Q_c/(\dot Q_{fm}+\dot Q_c)$ (McCoy & Cha 1974; Liu et al. 2006);
* sublimation of C₃: Clausius–Clapeyron $p_v = p_{ref}\exp[-(\Delta H_v/R)(1/T - 1/T_{ref})]$ and $\dot Q_{sub} = -(\Delta H_v/W_v)\,dM/dt$;
* radiation: $\dot Q_{rad} = 199\pi^3 d^3 E(m) k_B^5 (T^5 - T_g^5) / (h (hc)^3)$ (199 = 8Γ(5)ζ(5), rounded).

Oxidation, thermionic emission, annealing and non-linear absorption are neglected (an order of
magnitude below conduction at these fluences; Michelsen et al. 2007).

## 2.2 Parameters

| Quantity | Value | Source / choice |
|---|---|---|
| Soot density ρs | 1860 kg/m³ | constant (Liu, Kock, Dreier models; Michelsen 2007, Table 1) |
| Specific heat cs(T) | 1.878 + 1.082·10⁻⁴ T − 1.5149·10⁵/T² J/(g K) | Michelsen 2007, Table 1, footnote b |
| E(m) | 0.38, all wavelengths | Liu model (Michelsen 2007, Table 2) |
| Laser | 1064 nm, Gaussian, 8 ns FWHM | typical Q-switched Nd:YAG |
| αT | 0.37 | Snelling et al. 2004 |
| Gas | Wa = 28.97 g/mol, γ(Tg) polynomial, γ(1800 K) = 1.266 | Michelsen 2007, Table 4, footnote c |
| κ (transition correction only) | 0.0263 (T/300 K)^0.773 W/(m K) | power-law fit to air tables |
| Vapour pressure | pref = 61.5 Pa at 3000 K, ΔHv = 7.9078·10⁵ J/mol | Michelsen 2007, Table 3, from Leider et al. 1973; 1 atm at 3915 K |
| Sublimed species | C₃, Wv = 36 g/mol, αM = 0.77 | αM of the Liu model |
| Detection | 450 and 650 nm, 64 gates each, −10 ns to 2 µs | 12 linear 2.5 ns gates, 52 log-spaced |

## 2.3 Signal, detection and pyrometry

The detected photon rate is $S_\lambda \lambda / hc$ with
$S_\lambda = 8\pi^3 h c^2 d^3 E(m) / (\lambda^6 (e^{hc/\lambda k_B T} - 1))$ (eq. 13 in Michelsen et
al. 2007). The particle's emission at the flame temperature before the pulse is subtracted as a
baseline. The signal is integrated over 64 gates per channel. With a grey E(m), the two-channel ratio
gives the temperature (bisection on the exact Planck ratio).

## 2.4 Numerical solution and verification

Fixed-step RK4: 0.02 ns from −20 to 20 ns, 0.1 ns to 60 ns, 1 ns to 2 µs (4340 steps). Gates come
from the trapezoidal cumulative integral, interpolated at the gate edges. The tests check the energy
balance (2·10⁻⁴), the conduction limits, the d/p scaling of the cooling time, the 3915 K sublimation
point, the radiation constant against a Planck integral, shrinkage only at high fluence, and
convergence: half step < 10⁻³ K, implicit Radau (rtol 10⁻¹⁰) < 10⁻³ K (5·10⁻⁶ K observed).

## 2.5 Size distributions

Lognormal number distributions (CMD, σg) are handled with 12 Gauss–Hermite nodes in ln d.

# 3. Inverse problem

## 3.1 Data and noise

d is drawn log-uniformly in 5–80 nm, F uniformly in 0.08–0.40 J/cm², Tg uniformly in 1400–2200 K
and p log-uniformly in 0.5–2 bar. The sets are 60 000 / 4000 / 2000 signals, plus 30 000 / 2000 /
1000 lognormal ensembles with σg in 1.0–1.6. The noise model is a photomultiplier: shot noise with
excess noise factor 1.3, plus read noise per 1 ns sample (variance 10 % of the peak shot variance).
The level is set by the peak SNR of one 1 ns red-channel sample: log-uniform 3–300 in training, and
3/10/30/100/300 with fixed seeds in evaluation. The signal scale is unknown. Tg and p are measured,
because d and αT·p are degenerate in the free-molecular regime.

## 3.2 Network

Inputs: 2 × 64 gate counts per sample divided by the total red counts, plus Tg and ln p. Each of 5
members is an MLP 130 → 128 → 64 → 2 (SiLU) giving the mean and softplus-variance of a Gaussian
over ln(d/1 nm) (Nix & Weigend 1994). Training uses the Gaussian NLL with AdamW (one-cycle schedule,
peak learning rate 2·10⁻³), batch 256, 100 epochs, fresh noise each epoch, keeping the best
validation epoch. The members form a deep ensemble (Lakshminarayanan et al. 2017), and one variance
scale s = 0.55 is fitted on validation (Kuleshov et al. 2018). Training took 411 s (sizes) and 116 s
(distributions) on 16 CPU threads; it always runs on the CPU, so the weights are reproducible bit for bit.

## 3.3 Least squares and hybrid

θ = (ln d, ln F) minimises the weighted χ² over both channels, with the scale A eliminated in closed
form (variable projection; Golub & Pereyra 1973). The fit starts from a 12 × 4 grid and runs 15
Levenberg–Marquardt steps (Marquardt 1963) with finite-difference Jacobians, 95 forward runs per
signal. The uncertainty is the linearised (JᵀJ)⁻¹. The hybrid starts at the network's diameter, scans
4 fluences and takes 4 steps: 18 runs.

# 4. Results

## 4.1 Signals and temperatures

Peak temperatures go from about 3150 K at 0.08 J/cm² to 4400–4700 K at 0.40 J/cm². Above about 0.15 J/cm²,
sublimation caps the peak and removes up to 15 % of the diameter during the pulse. The pyrometric
temperature follows the model where both channels carry signal
(`graphs/signals_vs_d`, `graphs/temperature_decays`).

## 4.2 Accuracy

| Peak SNR | NN median | NN 90th pct. | LSQ median | LSQ 90th pct. | Hybrid median |
|---|---|---|---|---|---|
| 3 | 7.80 % | 26.4 % | 8.38 % | 26.6 % | 8.38 % |
| 10 | 2.17 % | 6.55 % | 2.01 % | 6.09 % | 2.01 % |
| 30 | 0.75 % | 2.24 % | 0.71 % | 1.99 % | 0.71 % |
| 100 | 0.25 % | 0.69 % | 0.20 % | 0.60 % | 0.20 % |
| 300 | 0.12 % | 0.35 % | 0.07 % | 0.19 % | 0.07 % |

The network is within 6–8 % of least squares at SNR 10–30. It is better at SNR 3, because it has learned
the training range (a prior), while the fit runs into its bounds for the smallest particles. At high
SNR it reaches a capacity floor. The test data come from the fit's own model, so least squares is
essentially the efficient estimator here. The hybrid matches it at every SNR.

## 4.3 Calibration

| Peak SNR | NN 68 % | NN 95 % | NN raw 68 % | LSQ 68 % | LSQ 95 % |
|---|---|---|---|---|---|
| 3 | 74.9 % | 95.7 % | 84.9 % | 63.7 % | 89.8 % |
| 10 | 62.3 % | 89.5 % | 76.2 % | 67.8 % | 94.3 % |
| 30 | 63.0 % | 91.1 % | 77.1 % | 66.8 % | 95.1 % |
| 100 | 86.8 % | 99.1 % | 94.1 % | 69.0 % | 95.5 % |
| 300 | 98.7 % | 100.0 % | 99.9 % | 69.2 % | 95.4 % |

Least squares is close to nominal throughout. The network's stated σ stops shrinking at about 0.55 %,
so at SNR 100–300 it is too cautious; one global variance scale cannot fix an SNR-dependent miscalibration.

## 4.4 Speed

| Per estimate | Network | Least squares (95 runs) | Hybrid (18 runs) |
|---|---|---|---|
| Python, one signal | 0.14 ms | 11.6 s | – |
| Python, batched | 5.6 µs | 25 ms (30 processes) | 6.4 ms |
| TypeScript, one signal | 0.17 ms | ≈ 173 ms (95 × 1.8 ms, estimated) | ≈ 33 ms |

One forward run costs 1.8 ms in TypeScript and 0.40 s in NumPy for a single particle, where Python
overhead dominates (0.91 ms per particle in batches of 1000). At equal implementation the network is
about 1000 times faster.

## 4.5 Failure regions

At SNR 30 the error is 0.3–0.4 % for large particles at low fluence. It is two to three times higher at
0.32–0.40 J/cm² (sublimation: the mass loss depends on the unknown fluence and the peak temperature
saturates) and for the smallest particles (fewer gates carry the decay). Both methods show the same map.

## 4.6 Model error (SNR 100, 500 signals)

| Case | NN bias (ln d) | LSQ bias (ln d) | 68 % coverage NN / LSQ |
|---|---|---|---|
| correct model | +0.000 | -0.000 | 86 % / 70 % |
| Tg given 100 K too high | -0.104 | -0.104 | 0 % / 0 % |
| true αT = 0.30, assumed 0.37 | +0.208 | +0.212 | 0 % / 0 % |

The αT bias equals ln(0.37/0.30): the decay fixes d/αT. The fit's reduced χ² rises only to 1.42.
These parameter errors dominate the noise-limited errors (Hadwin et al. 2016).

## 4.7 Size distributions

| Peak SNR | CMD median error | CMD 68 % cov. | σg RMSE | σg 68 % cov. |
|---|---|---|---|---|
| 3 | 18.6 % | 66 % | 0.163 | 58 % |
| 10 | 12.1 % | 65 % | 0.126 | 65 % |
| 30 | 5.6 % | 63 % | 0.070 | 67 % |
| 100 | 2.1 % | 72 % | 0.040 | 70 % |
| 300 | 0.9 % | 93 % | 0.034 | 81 % |

The prior spread of σg is 0.174. The estimates are biased upwards near σg = 1 (the edge of the prior).
A monodisperse fit to the same signals returns about d₄₃ (0.7 % above it, 24 % above the CMD), with a
reduced χ² of 1.53: the known bias of monodisperse TiRe-LII (Daun et al. 2007).

# 5. Browser export

The size network is a 16 KB JSON manifest plus a 491 KB binary file of little-endian float32
weights, read by ~150 lines of plain TypeScript. Together they take 507 KB raw, 459 KB with gzip
and 454 KB with brotli; the previous base64-in-JSON format took 682 / 496 / 488 KB. float16 weights
were tested on the full evaluation (2000 signals × 5 noise levels). They moved the mean ln d by up to
7.3·10⁻⁴ and changed several reported metrics in their last digit (e.g. the 68 % coverage at SNR 10:
62.3 % → 62.2 %), so float32 was kept. It reproduces the trained model to 1.1·10⁻⁶ in ln d and leaves
every metric unchanged (`export/models/precision.json`). The forward model is ported line by line and
reads a 3 KB constants file. Node tests check the network against PyTorch with the exported weights
(10⁻⁹), that the export precision leaves the metrics unchanged, and the forward model against Python
(10⁻⁷ K in temperature, 10⁻⁹ of the peak in the gates) on eight cases. An end-to-end test simulates,
adds noise and estimates in TypeScript.

# 6. Limitations

* The data are synthetic and come from the fit's own model. Real signals add model error (parameters,
  aggregate effects, annealing, laser profile, detector bandwidth).
* E(m) is grey and the fluence uniform. Shot noise is approximated as Gaussian, with no jitter or drift.
* The network is conservative at very high SNR and gives no out-of-range warning.
* The femtosecond regime of the earlier report is not modelled.

# 7. Conclusion

Trained only on simulated signals, a small network recovers soot primary-particle size almost as
accurately as a least-squares fit of the same physics. Its uncertainty is reasonably calibrated
except at very low noise, and it is about a thousand times faster, fast enough for a browser. Neither
method is better than its model: plausible errors in Tg or αT bias both by 10–21 %. The network is
useful for speed and a quick error bar; the fit, started from the network, remains the reference.

# References

* Daun, Stagg, Liu, Smallwood, Snelling (2007). Determining aerosol particle size distributions using time-resolved laser-induced incandescence. *Appl. Phys. B* 87, 363–372.
* Golub, Pereyra (1973). The differentiation of pseudo-inverses and nonlinear least squares problems whose variables separate. *SIAM J. Numer. Anal.* 10, 413–432.
* Hadwin, Sipkens, Thomson, Liu, Daun (2016). Quantifying uncertainty in soot volume fraction estimates using Bayesian inference of auto-correlated laser-induced incandescence measurements. *Appl. Phys. B* 122, 1.
* Kuleshov, Fenner, Ermon (2018). Accurate uncertainties for deep learning using calibrated regression. *ICML*, PMLR 80, 2796–2804.
* Lakshminarayanan, Pritzel, Blundell (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*.
* Leider, Krikorian, Young (1973). Thermodynamic properties of carbon up to the critical point. *Carbon* 11, 555–563.
* Liu, Daun, Snelling, Smallwood (2006). Heat conduction from a spherical nano-particle: status of modeling heat conduction in laser-induced incandescence. *Appl. Phys. B* 83, 355–382.
* Marquardt (1963). An algorithm for least-squares estimation of nonlinear parameters. *J. SIAM* 11, 431–441.
* McCoy, Cha (1974). Transport phenomena in the rarefied gas transition regime. *Chem. Eng. Sci.* 29, 381–388.
* Melton (1984). Soot diagnostics based on laser heating. *Appl. Opt.* 23, 2201–2208.
* Michelsen et al. (2007). Modeling laser-induced incandescence of soot: a summary and comparison of LII models. *Appl. Phys. B* 87, 503–521.
* Michelsen, Schulz, Smallwood, Will (2015). Laser-induced incandescence: particulate diagnostics for combustion, atmospheric, and industrial applications. *Prog. Energy Combust. Sci.* 51, 2–48.
* Nix, Weigend (1994). Estimating the mean and variance of the target probability distribution. *Proc. IEEE ICNN*, 55–60.
* Snelling, Liu, Smallwood, Gülder (2004). Determination of the soot absorption function and thermal accommodation coefficient using low-fluence LII in a laminar coflow ethylene diffusion flame. *Combust. Flame* 136, 180–190.
* Will, Schraml, Leipertz (1995). Two-dimensional soot-particle sizing by time-resolved laser-induced incandescence. *Opt. Lett.* 20, 2342–2344.
