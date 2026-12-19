# Browser export

Everything a web page needs to simulate an LII signal and estimate the particle size, with no ML
library and no dependencies.

| File | What it is |
|---|---|
| `soot-params.json` | Every constant of the forward model (physics, laser, gates, RK4 schedule, noise), written by `python -m soot.export` |
| `soot-forward.ts` | Plain TypeScript port of the forward model: `loadForward(params).simulate({d, F, Tg, p})`, plus `addNoise`, `ratioTemperature` and a seeded `seededRandn` |
| `models/mono.json` | Manifest of the size network: ensemble of 5 MLPs, architecture, normalisation, variance scale, feature recipe, weight-file description and SHA-256 (16 KB) |
| `models/mono.bin` | The 125 770 weights, little-endian float32 (491 KB) |
| `models/precision.json` | Why float32: the network metrics re-computed with float16 and float32 weights, against `results/metrics.json` |
| `soot-model.ts` | Plain TypeScript inference: `loadModel(spec, bin).predict(counts, Tg, p)` |
| `soot-forward.test.ts`, `soot-model.test.ts` | Node tests against Python / PyTorch reference outputs |
| `test_vectors.json` | The reference outputs |
| `bench.ts`, `costs.json` | Per-call cost on the build machine |

## Use

```ts
import { loadForward, seededRandn } from './soot-forward.ts';
import { loadModel } from './soot-model.ts';

const sim = loadForward(await (await fetch('/soot-params.json')).json());
const spec = await (await fetch('/models/mono.json')).json();
const model = loadModel(spec, await (await fetch(`/models/${spec.weights.file}`)).arrayBuffer());
const randn = seededRandn(1);

function update(dNm: number, snr = 30) {
  const r = sim.simulate({ d: dNm * 1e-9, F: 0.15e4, Tg: 1800, p: 1e5 }); // SI, F in J/m^2
  const counts = sim.addNoise(r.gates, snr, randn);                        // what a detector records
  const est = model.predict(counts, 1800, 1e5);                            // { d_nm, lo95_nm, hi95_nm }
  // plot r.t against r.signal[1] (red) or r.T, show est.d_nm with [est.lo95_nm, est.hi95_nm]
}
```

`r.signal` is the baseline-subtracted photon signal at 450 and 650 nm at every RK4 step (4341
points from −20 ns to 2 µs); `r.gates` are the 64 gates per channel the network expects.
The network was trained for d = 5–80 nm, F = 0.08–0.40 J/cm², Tg = 1400–2200 K, p = 0.5–2 bar and
peak SNR 3–300. Outside these ranges it extrapolates without warning.

## Size

| Download | Raw | gzip | brotli |
|---|---|---|---|
| `mono.json` + `mono.bin` (this format) | 507 KB | 459 KB | 454 KB |
| previous single JSON with base64 float32 | 682 KB | 496 KB | 488 KB |
| `soot-params.json` | 3 KB | 1 KB | 1 KB |

Trained float32 weights barely compress; the gain comes from dropping base64. float16 would halve the
weights file, but on the full evaluation (2000 test signals × 5 noise levels) it moves the mean ln d
by up to 7.3·10⁻⁴ and changes several reported metrics in their last digit (`models/precision.json`).
So the export keeps float32, which leaves every metric unchanged. `python -m soot.export` makes
this decision automatically, and the loader understands both.

## Cost (AMD Ryzen 9 7950X, Node 26, from `costs.json`)

| Call | Time |
|---|---|
| `simulate` (4340 RK4 steps, both channels, gates) | ≈ 1.8 ms |
| `predict` (5 members, about 125 000 multiply-adds) | ≈ 0.17 ms |

Both fit comfortably in a 60 fps frame, so a slider can re-run the physics and the network live.

## Test

```sh
node --test export/soot-model.test.ts export/soot-forward.test.ts   # Node >= 23.6 runs TypeScript directly
node export/bench.ts                                                # rewrites costs.json
```

The network matches PyTorch run with the exported weights to 1e-9, and the trained float32 model
within the worst case measured over the whole test set (1.1e-6 in ln d). The forward model matches
Python to 1e-7 K in temperature and 1e-9 of the peak in the gates.
