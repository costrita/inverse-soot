# Inverse soot

Soot is made of tiny carbon spheres, **primary particles** of 5 to 80 nanometres, stuck together
in chains. Their size matters for how a flame radiates, how an engine pollutes and how deep the
particles get into the lungs. But they are far too small to see with light. One way to size
them in a flame is to heat them with a short laser pulse and watch them glow: this is
**laser-induced incandescence (LII)**. A particle absorbs the pulse, reaches 3000–4500 K in a
few nanoseconds and then cools back to the flame temperature. Small particles cool fast and large
ones slowly, because the heat they store grows like d³ while the heat they lose to the gas grows
like d². So the decay of the glow encodes the size.

![candle flame](docs/img/candle-flame.jpg)
Image credits: domdomegg,
[*Candle flame closeup.jpg*](https://commons.wikimedia.org/wiki/File:Candle_flame_closeup.jpg),
Wikimedia Commons, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); resized to 960 px
wide. The yellow light of a candle is soot incandescing at flame temperature; LII adds a laser
pulse and reads the size from the cooling.

Reading the size back from the signal is an **inverse problem**. This project builds the forward
physics (a standard nanosecond LII model), generates synthetic signals with realistic detector
noise, and compares two ways of inverting them: the classical least-squares fit of the model, and
a small neural network that predicts the size *with an uncertainty*, fast enough to run in a web
page. It was inspired by the report *Spectrometry of the signal emitted by soot particles exposed to
an ultra-short laser pulse* (see [how they relate](#relation-to-the-earlier-report)).

The science behind it: [Laser-induced incandescence](https://en.wikipedia.org/wiki/Laser-induced_incandescence),
[Soot](https://en.wikipedia.org/wiki/Soot),
[Planck's law](https://en.wikipedia.org/wiki/Planck%27s_law),
[Clausius–Clapeyron relation](https://en.wikipedia.org/wiki/Clausius%E2%80%93Clapeyron_relation),
[Knudsen number](https://en.wikipedia.org/wiki/Knudsen_number),
[Deep ensembles](https://arxiv.org/abs/1612.01474).
The problem: [below](#the-problem).
The solution: [`soot/`](soot/) (physics, data, network, baseline, evaluation).
The graphs associated with the solution: [`graphs/`](graphs/).
Language-neutral SVGs of the same figures, for translation: `make plots-svg` writes [`graphs/svg/`](graphs/svg/), text kept as `<text>` keyed in `data-i18n`, keys and English text in [`graphs/svg/texts.json`](graphs/svg/texts.json).
The report: [`docs/report.pdf`](docs/report.pdf) (source [`docs/report.typ`](docs/report.typ), Markdown version [`docs/report.md`](docs/report.md)).

## The problem

1. Model one soot primary particle heated by a 1064 nm, 8 ns laser pulse in a flame: laser
   absorption, conduction to the gas, sublimation (which makes the particle shrink) and thermal
   radiation, with literature parameter values (Michelsen et al. 2007; Michelsen et al. 2015;
   Liu et al. 2006).
2. Record the glow as a real detector would: two colours (450 and 650 nm), 64 time gates per
   colour up to 2 µs, photomultiplier shot noise and read noise. The two-colour ratio gives the
   particle temperature (pyrometry).
3. Hide the parts an experiment does not control: the local laser fluence is unknown
   (0.08–0.40 J/cm², from gentle heating to strong sublimation), and so is the absolute signal level.
   The gas temperature (1400–2200 K) and pressure (0.5–2 bar) vary but are measured.
4. Recover the diameter (5–80 nm) and say how sure the estimate is, then check that
   claim: is the true size inside the 68 % interval 68 % of the time?
5. Compare the network with the least-squares fit of the same model, for accuracy, calibration,
   speed and the regions where both fail.

## The solution

| Step | Code |
|---|---|
| Heat and mass balance, RK4 integration, signal, gates, two-colour pyrometry, lognormal sizes | [`soot/physics.py`](soot/physics.py) |
| Parameter values with sources | [`soot/config.py`](soot/config.py) |
| Datasets (60 000 / 4000 / 2000 signals, plus 30 000 lognormal ensembles) and the detector-noise model | [`soot/data.py`](soot/data.py) |
| The network: deep ensemble of 5 heteroscedastic MLPs | [`soot/models.py`](soot/models.py), [`soot/train.py`](soot/train.py) |
| Classical baseline: weighted least squares (Levenberg–Marquardt, scale profiled out) | [`soot/baseline.py`](soot/baseline.py) |
| Evaluation: accuracy, calibration, robustness, speed | [`soot/evaluate.py`](soot/evaluate.py) |
| Figures | [`soot/plots.py`](soot/plots.py) |
| Browser export: network and forward model in plain TypeScript | [`soot/export.py`](soot/export.py), [`export/`](export/) |
| PDF report (Typst) | [`soot/report.py`](soot/report.py), [`docs/report.typ`](docs/report.typ) |
| Tests: energy balance, limiting cases, convergence against an implicit solver, noise, fit | [`tests/`](tests/) |

* **The network** sees the 2 × 64 gate counts divided by the total red counts (so the unknown
  signal level drops out, but the colour ratio stays), plus the gas temperature and pressure. Each of
  the 5 members (128 and 64 hidden units, SiLU) predicts a Gaussian over ln d: a mean and a
  variance. The ensemble combines them (Lakshminarayanan et al. 2017). Fresh noise is drawn every
  epoch, and one variance scale is fitted on the validation set.
* **The least-squares fit** adjusts ln d and ln F; the signal scale is solved for exactly at each
  step. It starts from the best point of a 48-point grid and runs 15 Levenberg–Marquardt steps: 95
  runs of the forward model per signal. Its uncertainty is the usual linearised (JᵀJ)⁻¹.
* **The hybrid** starts the same fit from the network's answer: 18 forward runs instead of 95.

### Relation to the earlier report

That report was a feasibility study for a different diagnostic. It looked for second- and
third-harmonic generation (non-linear optics) from soot, using a femtosecond Ti:sapphire laser at
800 nm, with soot collected on a sample and then soot in a flame. It covered the theory of non-linear
optics and the optical set-ups. No harmonic signal from soot was detected in that time. This project
takes the part of the same question that is well established: what a laser-heated soot particle
emits, and what that emission says about its size. It does not use or reproduce any result of
the report.

It also uses a **nanosecond** model, not a femtosecond one. The standard LII energy balance
assumes that the absorbed energy is shared at once among the whole particle (one temperature) and
that absorption is linear in the fluence. A ~100 fs pulse heats the electrons first, which then
heat the lattice over picoseconds. At those intensities, multiphoton absorption and ionisation also
matter. None of that is in the standard model. After a few picoseconds the particle cools by the
same conduction, sublimation and radiation, but the heating stage would need a different, less
validated model. The nanosecond model is the one compared across ten research groups (Michelsen
et al. 2007) and used in practice with Nd:YAG lasers, so it is the honest choice here.

## Graphs

| | |
|---|---|
| ![signals](graphs/signals_vs_d.png) | ![temperatures](graphs/temperature_decays.png) |
| **The signal against size.** Same laser, same flame: a 5 nm particle has stopped glowing after 0.5 µs, an 80 nm one still glows at 2 µs. Right: the 64 detector gates at peak SNR 30. | **Temperatures.** Small particles cool first. Above about 0.15 J/cm² sublimation caps the peak near 4000–4500 K and removes up to 15 % of the diameter during the pulse. The two-colour pyrometric temperature (circles) follows the model. |
| ![predicted vs true](graphs/pred_vs_true.png) | ![error vs noise](graphs/error_vs_noise.png) |
| **Predicted against true diameter** on 2000 unseen signals. At SNR 30, 90 % of the estimates of both methods are within ±2.3 %; the stated ±2σ band narrows for larger particles. | **Error against noise.** The network is within 10 % of least squares down to SNR 10 and 1.25–1.7 times worse at SNR 100–300. The hybrid matches least squares everywhere. |
| ![calibration](graphs/calibration.png) | ![speed](graphs/speed_accuracy.png) |
| **Calibration.** Fraction of true sizes inside the predicted interval. Least squares is close to the diagonal. The network is close up to SNR 30 and too cautious at SNR 100–300. | **Speed.** The network gives an estimate in about 0.17 ms in TypeScript; least squares needs 95 model runs, about 0.17 s even in TypeScript. |
| ![failure map](graphs/failure_map.png) | ![polydisperse](graphs/polydisperse.png) |
| **Where it gets hard.** Error by size and fluence: high fluence (sublimation) and small particles are 2–3 times harder, for both methods. | **Size distributions.** A second network recovers the median and width of a lognormal distribution. A monodisperse fit returns roughly d₄₃, 24 % above the median. |

## Results and conclusion

Measured on 2000 unseen synthetic signals per noise level (all numbers in
[`results/metrics.json`](results/metrics.json); the full analysis is in the
**[PDF report](docs/report.pdf)**):

| Peak SNR | Network: median error | Least squares: median error | Network: 68 % interval covers | Least squares: 68 % interval covers |
|---|---|---|---|---|
| 3 | 7.8 % | 8.4 % | 75 % | 64 % |
| 10 | 2.2 % | 2.0 % | 62 % | 68 % |
| 30 | 0.75 % | 0.71 % | 63 % | 67 % |
| 100 | 0.25 % | 0.20 % | 87 % | 69 % |
| 300 | 0.12 % | 0.07 % | 99 % | 69 % |

| Cost per estimate (one desktop CPU) | Network | Least squares | Hybrid |
|---|---|---|---|
| Forward-model runs | 0 | 95 | 18 |
| Python, one signal | 0.14 ms | 11.6 s | – |
| Python, batched (30 processes for the fits) | 5.6 µs | 25 ms | 6.4 ms |
| TypeScript, one signal | 0.17 ms | ≈ 173 ms (95 × 1.8 ms) | ≈ 33 ms |

* **The network is as accurate as the classical fit where it matters.** For SNR 3–30 its median
  error is within 10 % of least squares (better at SNR 3, where it benefits from knowing the
  training range). At very low noise it reaches a floor: 0.12 % against 0.07 % at SNR 300.
* **Its uncertainties are honest, with one exception.** After one variance scale fitted on
  validation data, its 68 % intervals cover 62–75 % for SNR 3–30. At SNR 100–300 the stated σ
  stops shrinking at about 0.55 %, so the intervals are too wide (87 % and 99 % coverage). Least
  squares covers 64–69 %.
* **It is about 1000 times faster** (0.17 ms against ≈ 173 ms per signal in TypeScript; 170 to
  4400 times in Python, depending on batching), and needs no forward model at inference time. That is what
  a live demo or an imaging set-up (one estimate per pixel) needs. The hybrid gives the
  least-squares accuracy with 5 times fewer model runs.
* **Both fail in the same places.** Strong sublimation (high fluence) doubles or triples the error,
  and small particles at low SNR are pulled towards the edges of the range.
* **Model errors dominate noise.** If the gas temperature is wrong by 100 K, both methods are
  10 % off. If the accommodation coefficient is 0.30 instead of the assumed 0.37, both are
  21 % off (d scales with it). In both cases the stated intervals cover 0 % of the true sizes. The fit's
  χ² rises only to 1.4, a weak warning; the network gives none. Real LII accuracy is set by
  these parameters, not by the inversion method.
* **Polydispersity matters.** With a lognormal distribution (σg 1–1.6), a second network finds
  the median diameter to 2 % and σg to ±0.04 at SNR 100. A monodisperse fit of the same
  signals returns about d₄₃, 24 % above the median.

So the neural network does not beat the physics. It is trained on the physics, and when the model
is right the classical fit remains the most accurate estimator. What the network adds is speed and a
calibrated error bar in one shot. That is enough to run a size estimate live in a browser, next to the
forward model it was trained on.

## How to run

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12, pinned dependencies in `uv.lock`) and,
for the TypeScript tests and benchmark, Node ≥ 23.6. Training runs on the CPU, so `make all`
reproduces the committed weights bit for bit. `INVERSE_SOOT_DEVICE=cuda make train` uses a GPU if it
has at least 1 GB free, but CPU and GPU follow different floating-point paths, so the weights and
the network's metrics then differ from the committed ones.

```sh
uv sync              # create the environment (includes the Typst compiler for the PDF)
make all             # data -> train -> evaluate -> export -> plots -> tests -> report
```

or step by step: `make data`, `make train`, `make evaluate`, `make export`, `make plots`,
`make test`, `make report`. Seeds are fixed. On a 32-thread desktop CPU: data 1.5 min, training
9 min, evaluation 8 min (the least-squares fits dominate), tests 1 min. The datasets (about 100 MB)
are not committed; the trained weights (`checkpoints/`, 1.2 MB), results, figures, browser export
and PDF are, so `make evaluate` works straight after `make data`. Timings in `results/metrics.json`
and `export/costs.json` depend on the machine.

## Project structure

```
soot/           physics, data and noise, network, least squares, evaluation, plots, export, report
tests/          pytest: energy balance, limits, convergence, noise, features, fit
checkpoints/    trained ensembles (*.pt) and training logs (*.json)
results/        metrics.json (headline numbers) and predictions.npz (data behind the figures)
graphs/         figures, PNG and PDF
export/         browser network (JSON manifest + float32 .bin, 454 KB brotli) and forward model, plain TypeScript, Node tests, costs
docs/           report.typ -> report.pdf, report.md, refs.bib, img/ (header image, CC BY 4.0)
data/           generated datasets (git-ignored)
```

## License

MIT, see [LICENSE](LICENSE), except the header image
[`docs/img/candle-flame.jpg`](docs/img/candle-flame.jpg): © domdomegg,
[*Candle flame closeup.jpg*](https://commons.wikimedia.org/wiki/File:Candle_flame_closeup.jpg),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), resized. The Inter subset in `fonts/` is under the SIL
Open Font License 1.1 ([`fonts/OFL.txt`](fonts/OFL.txt)).
