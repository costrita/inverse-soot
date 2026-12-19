// Inverse soot: report. Build with `make report` (Typst from PyPI, no system install).
// Numbers in the tables are read from results/metrics.json and export/costs.json.

#let m = json("/results/metrics.json")
#let costs = json("/export/costs.json")
#let ckpt = json("/checkpoints/mono.json")
#let ckpt-poly = json("/checkpoints/poly.json")
#let prec = json("/export/models/precision.json")
#let kb(b) = str(calc.round(b / 1024)) + " KB"
#let snrs = ("3", "10", "30", "100", "300")
// fixed number of decimals, e.g. r(0.2, d: 2) = "0.20"
#let r(x, d: 2) = {
  let s = str(calc.round(x, digits: d))
  if d == 0 { return s.split(".").first() }
  if not s.contains(".") { s += "." }
  let have = s.split(".").last().len()
  s + "0" * (d - have)
}
#let pct(x, d: 2) = r(100 * x, d: d) + " %"

#set document(title: "Inverse soot", author: "Alex Costrita", date: none)
#set page(
  paper: "a4",
  margin: (x: 2.3cm, top: 2.5cm, bottom: 2.4cm),
  numbering: "1",
  header: context {
    if counter(page).get().first() > 1 {
      set text(size: 8.5pt, fill: luma(90))
      [_Inverse soot_ #h(1fr) A. Costrita]
    }
  },
)
#set text(font: "New Computer Modern", size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.62em, spacing: 1.1em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.6em, below: 0.9em, text(size: 12.5pt, it))
#show heading.where(level: 2): it => block(above: 1.3em, below: 0.7em, text(size: 11pt, it))
#set math.equation(numbering: "(1)")
#show figure.caption: set text(size: 9pt)
#set figure(gap: 0.8em)
#show figure: set block(above: 1.4em, below: 1.4em)
#set table(stroke: none, inset: (x: 6pt, y: 3.5pt))
#show table: set par(justify: false)
#show table: set text(size: 9.5pt)
#show figure.caption: it => align(left, it)
#show table.cell.where(y: 0): set text(weight: "bold")

// ---------------------------------------------------------------- title
#align(center)[
  #v(1.2em)
  #text(size: 19pt, weight: "bold")[Inverse soot]
  #v(0.2em)
  #text(size: 12.5pt)[Sizing soot primary particles from laser-induced incandescence\ with a neural network and a least-squares baseline]
  #v(1em)
  #text(size: 11.5pt)[Alex Costrita]
  #v(0.1em)
  #text(size: 9.5pt, fill: luma(70))[December 2026 · code and data: `inverse-soot`]
  #v(1.4em)
]

#pad(x: 1.6cm)[
  #set text(size: 9.5pt)
  #set par(justify: true)
  *Abstract.* Time-resolved laser-induced incandescence (LII) infers the primary-particle size of
  soot from how fast laser-heated particles cool. This report builds a standard nanosecond LII
  model (absorption, conduction in the transition regime, sublimation with mass loss, radiation),
  generates synthetic two-colour signals with photomultiplier noise, and inverts them in two
  ways: a weighted least-squares fit of the model (Levenberg–Marquardt, signal scale profiled out)
  and a deep ensemble of five small heteroscedastic networks (#ckpt.n_params parameters in total).
  The laser fluence is an unknown nuisance; the gas temperature and pressure are known. On 2000
  unseen signals per noise level, the network's median error in the diameter is
  #pct(m.by_snr.at("3").nn.median_abs_rel_err, d: 1) at a peak SNR of 3,
  #pct(m.by_snr.at("30").nn.median_abs_rel_err) at 30 and #pct(m.by_snr.at("300").nn.median_abs_rel_err) at 300,
  against #pct(m.by_snr.at("3").lsq.median_abs_rel_err, d: 1), #pct(m.by_snr.at("30").lsq.median_abs_rel_err)
  and #pct(m.by_snr.at("300").lsq.median_abs_rel_err) for least squares. After one validation-fitted variance scale its 68 %
  intervals cover 62–75 % of the true sizes up to SNR 30, but are too wide at higher SNR. It runs in
  #r(costs.nn_ms_per_call) ms in plain TypeScript, about a thousand times faster than the fit. Both
  methods fail in the same regions (strong sublimation, small particles at low SNR), and both are
  biased by 10–21 % when the gas temperature or the thermal accommodation coefficient is wrong.
  Model error, not the inversion method, limits real LII sizing.
]

= Introduction

Soot primary particles are nearly spherical carbon units of roughly 5–80 nm that form fractal
aggregates in flames. Their size controls the radiative properties of a flame and the health and
climate effects of the emitted particles. In time-resolved LII (TiRe-LII), a short laser pulse heats
the particles to 3000–4500 K and their thermal emission is recorded as they cool back to the gas
temperature #cite(<melton1984>) #cite(<will1995>). The heat a particle stores scales with $d^3$; the heat it loses
by conduction scales with $d^2$. In the free-molecular regime the cooling time is therefore
proportional to $d$, and the decay of the signal encodes the size
#cite(<michelsen2015>).

Recovering $d$ from a measured decay is an inverse problem. The usual approach is to fit a heat- and
mass-transfer model to the signal or to the pyrometric temperature, often in a Bayesian framework
that propagates the uncertainty of the model parameters #cite(<hadwin2016>) #cite(<daun2007>). Fitting
requires many evaluations of a stiff ODE per signal. A neural network trained on simulated signals
amortises that cost: once trained, one forward pass gives the estimate. The questions here are how
accurate such a network is compared with the fit it replaces, whether its stated uncertainty can be
trusted, how much faster it is, and where both break down.

*Relation to earlier work.* This project was inspired by the report
_Spectrometry of the signal emitted by soot particles exposed to an ultra-short laser pulse_. That
report was a feasibility study of a different diagnostic. It searched for second- and third-harmonic
generation (non-linear optics) from soot with an 800 nm femtosecond Ti:sapphire laser, on collected
soot and in a flame, and reviewed the theory of non-linear optics. No harmonic signal from soot was
detected in the time available. The present work takes up the better-established part of the same
question, the incandescence a laser-heated soot particle emits. It uses no result of that report.

*Why a nanosecond model.* The standard LII energy balance assumes that the absorbed energy is
thermalised at once over the particle (a single temperature) and that absorption is linear in the
fluence. With a pulse of about 100 fs, the light first heats the electrons, which transfer their energy to
the lattice over picoseconds. At femtosecond intensities, multiphoton absorption and ionisation are
also likely. Neither is described by the model compared by #cite(<michelsen2007>, form: "prose"). After a few
picoseconds the particle cools by the same mechanisms, but the heating stage would need a
two-temperature model with poorly known parameters. The nanosecond model, used with Q-switched
Nd:YAG lasers in practice, is the validated choice, and it is the one built here.

= Forward model

== Energy and mass balance

An isolated spherical primary particle of diameter $d$ and temperature $T$ in a gas at $T_g$ and $p$
obeys #cite(<michelsen2007>) #cite(<michelsen2015>)

$ rho_s c_s (T) (pi d^3) / 6 (dif T) / (dif t) = dot(Q)_"abs" - dot(Q)_"cond" - dot(Q)_"sub" - dot(Q)_"rad" , quad
  (dif M) / (dif t) = - pi d^2 alpha_M p_v (T) sqrt(W_v / (2 pi R T)) , $ <balance>

with $d = (6 M \/ pi rho_s)^(1\/3)$. Laser absorption is taken in the Rayleigh limit with a Gaussian
temporal profile $q(t)$ of unit integral:

$ dot(Q)_"abs" = (pi^2 d^3 E(m) F q(t)) / lambda_L . $

Conduction uses the free-molecular rate, corrected towards the continuum with the McCoy–Cha form
#cite(<mccoy1974>) #cite(<liu2006>), which reduces to $dot(Q)_"fm"$ at low pressure and to
$2 pi d kappa (T - T_g)$ at high pressure:

$ dot(Q)_"fm" = (pi d^2 alpha_T p) / (2 T_g) sqrt((R T_g) / (2 pi W_a)) (gamma + 1) / (gamma - 1) (T - T_g) , quad
  dot(Q)_"cond" = (dot(Q)_"fm" dot(Q)_c) / (dot(Q)_"fm" + dot(Q)_c) , quad dot(Q)_c = 2 pi d kappa(T_g) (T - T_g) . $

Sublimation of C#sub[3] follows the Hertz–Knudsen flux in @balance with a Clausius–Clapeyron
vapour pressure, and carries away $dot(Q)_"sub" = -(Delta H_v \/ W_v) dif M \/ dif t$:

$ p_v (T) = p_"ref" exp[-(Delta H_v)/R (1/T - 1/T_"ref")] . $

Thermal radiation, for a wavelength-independent $E(m)$, integrates to

$ dot(Q)_"rad" = (199 pi^3 d^3 E(m) k_B^5) / (h (h c)^3) (T^5 - T_g^5) , $

where 199 is $8 Gamma(5) zeta(5)$ rounded. Oxidation, thermionic emission, annealing and non-linear
absorption are neglected. At the fluences used here they are about an order of magnitude smaller
than conduction #cite(<michelsen2007>).

== Parameters

#figure(
  table(
    columns: (24%, 38%, 38%),
    align: (left, left, left),
    table.hline(stroke: 0.6pt),
    [Quantity], [Value], [Source / choice],
    table.hline(stroke: 0.3pt),
    [Soot density $rho_s$], [1860 kg/m³], [constant (Liu, Kock, Dreier models, Michelsen 2007 Table 1)],
    [Specific heat $c_s (T)$], [$1.878 + 1.082 dot 10^(-4) T - 1.5149 dot 10^5 \/ T^2$ J/(g K)], [Michelsen 2007, Table 1, footnote b],
    [Absorption function $E(m)$], [0.38, all wavelengths], [Liu model (Michelsen 2007, Table 2)],
    [Laser], [1064 nm, Gaussian, 8 ns FWHM], [typical Q-switched Nd:YAG],
    [Thermal accommodation $alpha_T$], [0.37], [#cite(<snelling2004>, form: "prose")],
    [Gas], [$W_a$ = 28.97 g/mol; $gamma(T_g)$ polynomial; $gamma$(1800 K) = 1.266], [Michelsen 2007, Table 4, footnote c],
    [Gas conductivity $kappa$], [$0.0263 (T\/300 "K")^0.773$ W/(m K)], [power-law fit to air tables (transition correction only)],
    [Vapour pressure], [$p_"ref"$ = 61.5 Pa at 3000 K, $Delta H_v$ = 7.9078·10⁵ J/mol], [Michelsen 2007, Table 3, from #cite(<leider1973>, form: "prose"); gives 1 atm at 3915 K],
    [Sublimed species], [C#sub[3], $W_v$ = 36 g/mol, $alpha_M$ = 0.77], [Liu model value of $alpha_M$],
    [Detection], [450 and 650 nm, 64 gates each, −10 ns to 2 µs], [12 linear 2.5 ns gates, 52 log-spaced],
    table.hline(stroke: 0.6pt),
  ),
  caption: [Model parameters (SI units). Where the ten models of #cite(<michelsen2007>, form: "prose") differ, one documented choice is made.],
) <tab:params>

== Signal, detection and pyrometry

The spectral power emitted by the particle at wavelength $lambda$ is
$S_lambda = 8 pi^3 h c^2 d^3 E(m) \/ (lambda^6 (exp(h c \/ lambda k_B T) - 1))$ , eq. 13 in
#cite(<michelsen2007>, form: "prose"). The detector counts photons, $S_lambda lambda \/ h c$. The particle's
emission at the flame temperature before the pulse is measured as a baseline and subtracted. The
signal is integrated over 64 gates per channel, which is what a 1 GS/s digitiser summed into
gates would record: 12 linear gates of 2.5 ns from −10 to 20 ns, then 52 logarithmically spaced gates up
to 2 µs. With a grey $E(m)$, the ratio of the two channels depends only on $T$. Inverting it
(bisection on the exact Planck ratio) gives the two-colour pyrometric temperature.

== Numerical solution and verification

@balance is integrated with classical fourth-order Runge–Kutta on a fixed schedule: 0.02 ns steps
from −20 to 20 ns (around the pulse, where sublimation is stiff), 0.1 ns to 60 ns, then 1 ns to 2 µs,
4340 steps in all. The gate integrals use the trapezoidal cumulative integral, read at the gate
edges by linear interpolation. The tests (`tests/test_physics.py`) check:

- *energy balance*: without gas and at low fluence, the stored internal energy equals the absorbed
  minus the radiated energy to 2·10⁻⁴;
- *limiting cases*: the conduction term tends to the free-molecular and continuum expressions; the
  low-fluence cooling time scales as $d\/p$ (ratios 2.0 and 0.5 within 5 %); the vapour pressure is
  1 atm at 3915 K; the radiation constant matches a numerical Planck integral; particles only
  shrink, and only at high fluence;
- *convergence*: halving every step changes $T$ by less than 10⁻³ K, and an implicit Radau solution
  (relative tolerance 10⁻¹⁰) agrees to better than 10⁻³ K (5·10⁻⁶ K observed) at 0.08 and 0.40 J/cm².

== Size distributions

For a lognormal number distribution with count median diameter (CMD) and geometric standard
deviation $sigma_g$, the signal is the number-weighted sum over 12 Gauss–Hermite nodes in $ln d$,
each node a full monodisperse run.

= Inverse problem

== Synthetic data and noise

Each sample draws $d$ log-uniformly in 5–80 nm, the fluence $F$ uniformly in 0.08–0.40 J/cm² (from
moderate heating to strong sublimation), $T_g$ uniformly in 1400–2200 K and $p$ log-uniformly in
0.5–2 bar. There are 60 000 training, 4000 validation and 2000 test signals. A second set of
30 000 / 2000 / 1000 lognormal ensembles adds $sigma_g$ uniform in 1.0–1.6. Clean signals are stored;
noise is added on the fly. The noise model is a photomultiplier: shot noise with an excess noise
factor of 1.3, plus Gaussian read noise per 1 ns sample whose variance is 10 % of the shot-noise
variance at the peak. The noise level is set by the *peak SNR*: the SNR of one 1 ns sample at the
red-channel peak. Training draws it log-uniformly in 3–300; evaluation uses 3, 10, 30, 100 and 300,
with fixed seeds. The absolute signal level (particle number, collection efficiency) is treated as
unknown. The gas temperature and pressure are treated as measured, because $d$ and $alpha_T p$ are
degenerate in the free-molecular regime and cannot be separated from the decay alone.

== Neural network

The inputs are the 2 × 64 gate counts per digitiser sample, divided by the total red-channel
counts. This removes the unknown scale but keeps the colour ratio, which carries the temperature.
Two more inputs give $T_g$ and $ln p$; all are standardised. Each ensemble member is an MLP
(130 → 128 → 64 → 2, SiLU) whose outputs are the mean and, through a softplus, the variance of a
Gaussian over $ln(d \/ 1 "nm")$ #cite(<nix1994>). It is trained by the Gaussian negative log-likelihood
(AdamW, one-cycle learning rate up to 2·10⁻³, batch 256, 100 epochs), with fresh noise each epoch.
The best validation epoch is kept. Five members with different seeds form a deep ensemble
#cite(<lakshminarayanan2017>). The prediction is the mixture mean and variance. A single factor
$s$ multiplying the variance is then fitted on the validation set: $s$ = #r(ckpt.var_scale) for the size
network, i.e. the raw ensemble is slightly too cautious (recalibration in the sense of
#cite(<kuleshov2018>, form: "prose")). Training took #r(ckpt.seconds, d: 0) s (sizes) and
#r(ckpt-poly.seconds, d: 0) s (distributions) on 16 CPU threads. Training always runs on the CPU, so
the weights are reproducible bit for bit.

== Least-squares baseline

For each signal, $theta = (ln d, ln F)$ is fitted by minimising
$chi^2 = sum_k w_k (y_k - A g_k (theta))^2$ over both channels. Here the weights $w_k$ are the inverse noise
variances, and the scale $A$ is eliminated in closed form at each $theta$ (variable projection,
#cite(<golub1973>, form: "prose")). The fit starts from the best point of a 12 × 4 grid in $(d, F)$ and runs
15 Levenberg–Marquardt steps #cite(<marquardt1963>) with finite-difference Jacobians: 95 forward runs
per signal. The uncertainty is the linearised $(J^T J)^(-1)$. All signals are fitted together,
so the forward model runs in vectorised batches on 30 processes. The *hybrid* starts the same fit at
the network's diameter, scans four fluences, and takes four Levenberg–Marquardt steps: 18 forward runs.

= Results

== Signals and temperatures

#figure(image("/graphs/signals_vs_d.pdf", width: 100%),
  caption: [(a) Red-channel LII signal for five sizes at 0.15 J/cm², 1800 K, 1 bar. (b) The gated signal at peak SNR 30 (dots) and noise-free (lines).]) <fig:signals>

#figure(image("/graphs/temperature_decays.pdf", width: 100%),
  caption: [(a) Particle temperature by size; circles are the two-colour pyrometric temperature from the gates. (b) Fluence dependence at 30 nm. (c) Diameter loss by sublimation.]) <fig:temps>

@fig:signals and @fig:temps show the behaviour expected from the literature. Peak temperatures go
from about 3150 K at 0.08 J/cm² to 4400–4700 K at 0.40 J/cm². Above about 0.15 J/cm², sublimation
caps the peak and removes up to 15 % of the diameter within the pulse. After the pulse, cooling is
conductive, and the decay time grows with size. The pyrometric temperature follows the model
temperature wherever both channels carry signal.

== Accuracy against noise

#figure(
  table(
    columns: 7,
    align: (center, right, right, right, right, right, right),
    table.hline(stroke: 0.6pt),
    table.header([Peak SNR], [NN median], [NN 90th pct.], [LSQ median], [LSQ 90th pct.], [Hybrid median], [NN bias]),
    table.hline(stroke: 0.3pt),
    ..snrs.map(k => {
      let b = m.by_snr.at(k)
      (k, pct(b.nn.median_abs_rel_err), pct(b.nn.p90_abs_rel_err), pct(b.lsq.median_abs_rel_err),
       pct(b.lsq.p90_abs_rel_err), pct(b.hybrid.median_abs_rel_err), pct(b.nn.bias_ln))
    }).flatten(),
    table.hline(stroke: 0.6pt),
  ),
  caption: [Absolute relative error in $d$ on #m.n_test test signals per noise level. Bias is the mean of $ln hat(d) - ln d$.],
) <tab:acc>

#figure(image("/graphs/pred_vs_true.pdf", width: 100%),
  caption: [(a) Estimates against truth at peak SNR 3. (b, c) Relative error at SNR 30 with the running mean of the stated ±2σ.]) <fig:pvt>

#figure(image("/graphs/error_vs_noise.pdf", width: 100%),
  caption: [(a) Median and 90th-percentile error against SNR. (b) Median stated uncertainty.]) <fig:noise>

At SNR 10–30 the network's median error is within 6–8 % of the least-squares error (@tab:acc,
@fig:noise). At SNR 3 it is better (7.8 % against 8.4 %). That is because it has learned the
training range of sizes, which acts as a prior, while the fit has no such information; for the
smallest particles the fit runs into its lower bound (@fig:pvt a). At high SNR the network reaches
a floor set by its finite capacity: 0.12 % against 0.07 % at SNR 300. Since the test signals are
generated by the same model the fit uses, least squares with correct weights is essentially the
efficient estimator here, the best that can be expected. The hybrid reproduces its accuracy at
every SNR.

== Calibration

#figure(
  table(
    columns: 7,
    align: (center, right, right, right, right, right, right),
    table.hline(stroke: 0.6pt),
    table.header([Peak SNR], [NN 68 %], [NN 95 %], [NN raw 68 %], [LSQ 68 %], [LSQ 95 %], [median σ NN / LSQ]),
    table.hline(stroke: 0.3pt),
    ..snrs.map(k => {
      let b = m.by_snr.at(k)
      (k, pct(b.nn.coverage_68, d: 1), pct(b.nn.coverage_95, d: 1), pct(b.nn_uncalibrated.coverage_68, d: 1),
       pct(b.lsq.coverage_68, d: 1), pct(b.lsq.coverage_95, d: 1),
       pct(b.nn.median_sigma_ln) + " / " + pct(b.lsq.median_sigma_ln))
    }).flatten(),
    table.hline(stroke: 0.6pt),
  ),
  caption: [Fraction of true diameters inside the central 68 % and 95 % intervals. "Raw" is the ensemble before the validation-fitted variance scale.],
) <tab:cal>

#figure(image("/graphs/calibration.pdf", width: 100%),
  caption: [Observed against nominal coverage of central intervals, at three noise levels.]) <fig:cal>

The linearised least-squares intervals are close to nominal at every SNR (64–69 % for 68 %). The
network's recalibrated intervals cover 62–75 % for SNR 3–30. At SNR 100 and 300 its stated σ
stops shrinking at about 0.55 % (@fig:noise b) while its actual error keeps falling, so the intervals
become conservative (87 % and 99 % coverage). A single variance scale cannot fix an SNR-dependent
miscalibration. An SNR-conditioned recalibration, or more capacity, would be the next step.

== Speed

#figure(image("/graphs/speed_accuracy.pdf", width: 88%),
  caption: [Time per estimate on one desktop CPU (#costs.cpu). TypeScript least-squares times are estimated as the number of forward runs times the measured TypeScript forward-model cost.]) <fig:speed>

One forward-model run (4340 RK4 steps) costs #r(costs.forward_ms_per_call) ms in TypeScript and
#r(m.speed.forward_single_ms, d: 0) ms in NumPy for a single particle, where Python overhead dominates
(#r(m.speed.forward_batched_us_per_particle, d: 0) µs per particle in batches of 1000). The network costs
#r(costs.nn_ms_per_call) ms per signal in TypeScript, #r(m.speed.nn_single_ms) ms in PyTorch
for one signal, and #r(m.speed.nn_batched_us_per_signal, d: 1) µs per signal in batches. A least-squares fit
needs 95 runs: #r(m.speed.lsq_single_s, d: 1) s for one signal in NumPy, #r(m.speed.lsq_batched_ms_per_fit, d: 1) ms per fit when
2000 fits are batched over 30 processes, and about #r(costs.forward_ms_per_call * 95, d: 0) ms in
TypeScript. At equal implementation the network is roughly 1000 times faster. The hybrid needs 18
runs: 5 times fewer than the full fit, at the same accuracy.

== Where it fails

#figure(image("/graphs/failure_map.pdf", width: 100%),
  caption: [Median absolute error by size and fluence at peak SNR 30.]) <fig:fail>

The error depends on the regime (@fig:fail). It is lowest for large particles at low fluence
(0.3–0.4 %) and two to three times higher at 0.32–0.40 J/cm² and for the smallest particles. With
strong sublimation the particle loses an amount of mass that depends on the unknown fluence, and
the peak temperature saturates, so part of the decay is explained by $F$ as well as by $d$. Small
particles cool within a few hundred nanoseconds, in fewer gates. The two methods have nearly the same
map, which says the difficulty is in the physics, not in the estimator.

== Model error

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    table.hline(stroke: 0.6pt),
    table.header([Case (SNR 100, 500 signals)], [NN bias in ln d], [LSQ bias in ln d], [NN 68 % cov.], [LSQ 68 % cov.]),
    table.hline(stroke: 0.3pt),
    ..(("baseline", "Correct model"), ("Tg_plus_100K", [$T_g$ given 100 K too high]),
       ("alpha_T_true_0.30", [true $alpha_T$ = 0.30, assumed 0.37])).map(((k, lab)) => {
      let b = m.robustness_snr100.at(k)
      (lab, r(b.nn.bias_ln, d: 3), r(b.lsq.bias_ln, d: 3), pct(b.nn.coverage_68, d: 0), pct(b.lsq.coverage_68, d: 0))
    }).flatten(),
    table.hline(stroke: 0.6pt),
  ),
  caption: [Effect of wrong model inputs. The least-squares reduced χ² rises only to #r(m.robustness_snr100.at("alpha_T_true_0.30").lsq_median_chi2_red) for the accommodation-coefficient case.],
) <tab:robust>

Both methods inherit the model's assumptions (@tab:robust). A 100 K error in the gas temperature
biases $d$ by −10 %. A true accommodation coefficient of 0.30 instead of 0.37 biases it by +21 %, which
is $ln(0.37\/0.30)$: in the free-molecular regime the decay fixes $d \/ alpha_T$. The stated
uncertainties do not include these errors, so they cover none of the true sizes. The fit's
reduced χ² is a weak warning (1.4 at SNR 100); the network has no built-in warning. For real
measurements these parameter uncertainties, which Bayesian treatments
#cite(<hadwin2016>) propagate explicitly, dominate the noise-limited errors above.

== Size distributions

#figure(image("/graphs/polydisperse.pdf", width: 100%),
  caption: [Lognormal ensembles at peak SNR 100: (a) CMD and (b) $sigma_g$ from the second network; (c) diameter returned by a monodisperse least-squares fit, divided by the CMD, with the moment diameters $d_32$ and $d_43$ of the distribution.]) <fig:poly>

#figure(
  table(
    columns: 5,
    align: (center, right, right, right, right),
    table.hline(stroke: 0.6pt),
    table.header([Peak SNR], [CMD median error], [CMD 68 % cov.], [$sigma_g$ RMSE], [$sigma_g$ 68 % cov.]),
    table.hline(stroke: 0.3pt),
    ..snrs.map(k => {
      let b = m.poly.by_snr.at(k)
      (k, pct(b.cmd.median_abs_rel_err, d: 1), pct(b.cmd.coverage_68, d: 0), r(b.sigma_g_rmse, d: 3), pct(b.sigma_g_coverage_68, d: 0))
    }).flatten(),
    table.hline(stroke: 0.6pt),
  ),
  caption: [Network trained on lognormal ensembles. The standard deviation of $sigma_g$ over the prior is #r(m.poly.by_snr.at("3").sigma_g_prior_rmse, d: 3).],
) <tab:poly>

With polydisperse soot the decay is a sum of decays, and the large particles dominate the late signal
because they glow longest and the signal scales with $d^3$. A network trained on lognormal ensembles
recovers the CMD to 2 % and $sigma_g$ to ±0.04 at SNR 100. Its accuracy degrades quickly with noise,
and it is biased upwards near $sigma_g$ = 1, the edge of the prior (@tab:poly, @fig:poly). A monodisperse
least-squares fit to the same signals returns a diameter close to $d_43$ (median ratio to $d_43$:
#r(1 + m.poly.mono_lsq_on_poly_snr100.at("d_43"), d: 3)), #pct(m.poly.mono_lsq_on_poly_snr100.cmd, d: 0) above the CMD, with a reduced χ²
of #r(m.poly.mono_lsq_on_poly_snr100_chi2_red_median) that hints at the mismatch. This is the known bias
of monodisperse TiRe-LII analysis #cite(<daun2007>).

= Browser export

The size network is exported as a small JSON manifest (architecture, normalisation, variance scale,
feature recipe; #kb(costs.bytes_model_manifest.raw)) and a binary file of little-endian
#costs.weights_dtype weights (#kb(costs.bytes_model_weights.raw)), read by a plain-TypeScript inference
of about 150 lines. Together they take #kb(costs.bytes_model_manifest.raw + costs.bytes_model_weights.raw)
raw, #kb(costs.bytes_model_manifest.gzip + costs.bytes_model_weights.gzip) with gzip and
#kb(costs.bytes_model_manifest.brotli + costs.bytes_model_weights.brotli) with brotli. The previous
format, base64 float32 inside JSON, took 682 KB, 496 KB and 488 KB. Trained float32 weights barely
compress, so most of the gain is removing the base64 overhead.

Half precision would halve the weights file. It was tested by re-running the network part of the
evaluation (2000 signals at each of the five noise levels) with float16 weights. The mean of ln d moved
by up to $#r(prec.max_abs_diff_mean_ln_d.float16 * 1e4, d: 1) times 10^(-4)$, a sizeable fraction of the error at SNR 300,
and several reported metrics changed in their last printed digit (e.g. the 68 % coverage at SNR 10:
#pct(prec.by_snr.at("10").float16.coverage_68.reported, d: 1) → #pct(prec.by_snr.at("10").float16.coverage_68.recomputed, d: 1)).
The export therefore keeps float32, which reproduces the trained model to
$#r(prec.max_abs_diff_mean_ln_d.float32 * 1e6, d: 1) times 10^(-6)$ in ln d and leaves every metric unchanged.

The forward model is ported line by line to TypeScript and reads its constants from a 3 KB JSON file
written by Python. Node tests check that the network reproduces PyTorch run with the exported weights
to 10⁻⁹, that the export precision leaves the metrics unchanged, and that the forward model
reproduces the Python temperatures to 10⁻⁷ K and the gates to 10⁻⁹ of their peak. The forward-model
tests cover eight cases, including strong sublimation and a vanishing 5 nm particle. An end-to-end
test simulates, adds noise and estimates in TypeScript. A live demo can therefore move a size
slider, run the physics (#r(costs.forward_ms_per_call, d: 1) ms) and the network
(#r(costs.nn_ms_per_call) ms) on every frame, and show the estimate with its 95 % interval.

= Limitations

- The data are synthetic and come from the same model that the fit uses. Real signals add model
  error (parameters, aggregate shielding and bridging, annealing, non-uniform laser profiles,
  detector bandwidth), which is likely to dominate.
- $E(m)$ is taken wavelength independent, so pyrometry is exact by construction. The fluence is
  uniform over the probe volume.
- The detector model uses a Gaussian approximation to shot noise and no trigger jitter or baseline drift.
- The network's uncertainty is conservative at very high SNR, and it gives no warning outside the
  training ranges.
- The femtosecond regime of the earlier report is not modelled.

= Conclusion

A small neural network, trained only on simulated signals, recovers soot primary-particle size from
two-colour LII decays almost as accurately as a least-squares fit of the same physics. Its median
error is within 10 % of the fit's for SNR up to 30, and within a factor 1.7 at SNR 300. Its
uncertainty is reasonably calibrated after one validation-fitted scale, except at very low noise
where it is too cautious. It is about a thousand times faster at equal implementation, fast enough
to run in a browser beside the forward model. Neither method is better than the model behind it:
plausible errors in the gas temperature or the accommodation coefficient bias both by 10–21 %, far
more than the noise. The network is useful for speed and for a quick error bar, while the fit,
started from the network's answer, remains the reference when every last digit counts.

#v(0.8em)
#bibliography("refs.bib", title: "References", style: "american-physics-society")
