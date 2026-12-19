# Browser export

Everything a web page needs to simulate an LII signal and estimate the particle size, with no ML
library and no dependencies.

| File | What it is |
|---|---|
| `soot-params.json` | Every constant of the forward model (physics, laser, gates, RK4 schedule, noise), written by `python -m soot.export` |
| `soot-forward.ts` | Plain TypeScript port of the forward model: `loadForward(params).simulate({d, F, Tg, p})`, plus `addNoise`, `ratioTemperature` and a seeded `seededRandn` |
| `models/mono.json` | The size network: ensemble of 5 MLPs, normalisation, variance scale, weights as base64 little-endian float32 (682 KB, 125 770 parameters) |
| `soot-model.ts` | Plain TypeScript inference: `loadModel(spec).predict(counts, Tg, p)` |
| `soot-forward.test.ts`, `soot-model.test.ts` | Node tests against Python / PyTorch reference outputs |
| `test_vectors.json` | The reference outputs |
| `bench.ts`, `costs.json` | Per-call cost on the build machine |

## Use

```ts
import { loadForward, seededRandn } from './soot-forward.ts';
import { loadModel } from './soot-model.ts';

const sim = loadForward(await (await fetch('/soot-params.json')).json());
const model = loadModel(await (await fetch('/models/mono.json')).json());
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

## Cost (AMD Ryzen 9 7950X, Node 26, from `costs.json`)

| Call | Time |
|---|---|
| `simulate` (4340 RK4 steps, both channels, gates) | ≈ 1.4 ms |
| `predict` (5 members, about 125 000 multiply-adds) | ≈ 0.14 ms |

Both fit comfortably in a 60 fps frame, so a slider can re-run the physics and the network live.

## Test

```sh
node --test export/soot-model.test.ts export/soot-forward.test.ts   # Node >= 23.6 runs TypeScript directly
node export/bench.ts                                                # rewrites costs.json
```

The network matches PyTorch to 1e-9 in float64 (same float32 weights) and to 1e-4 in float32. The
forward model matches Python to 1e-7 K in temperature and 1e-9 of the peak in the gates.
