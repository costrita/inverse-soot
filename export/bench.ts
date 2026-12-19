/**
 * Per-call cost of the two TypeScript ports on this machine; writes export/costs.json.
 * Run: node export/bench.ts
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { brotliCompressSync, constants, gzipSync } from 'node:zlib';
import { loadForward, seededRandn, type ForwardParams } from './soot-forward.ts';
import { loadModel, type ModelSpec } from './soot-model.ts';

const here = new URL('.', import.meta.url);
const params: ForwardParams = JSON.parse(readFileSync(new URL('soot-params.json', here), 'utf8'));
const spec: ModelSpec = JSON.parse(readFileSync(new URL('models/mono.json', here), 'utf8'));
const bin = readFileSync(new URL(`models/${spec.weights.file}`, here));
const sim = loadForward(params);
const model = loadModel(spec, bin);

const sizes = (b: Buffer) => ({
  raw: b.length,
  gzip: gzipSync(b, { level: 9 }).length,
  brotli: brotliCompressSync(b, { params: { [constants.BROTLI_PARAM_QUALITY]: 11 } }).length,
});
const manifest = readFileSync(new URL('models/mono.json', here));

function time(f: () => void, n: number) {
  for (let i = 0; i < Math.min(n, 20); i++) f(); // warm-up
  const t0 = performance.now();
  for (let i = 0; i < n; i++) f();
  return (performance.now() - t0) / n;
}

const randn = seededRandn(1);
let k = 0;
const ds = [6e-9, 12e-9, 25e-9, 50e-9, 75e-9];
const forwardMs = time(() => sim.simulate({ d: ds[k++ % 5], F: 0.15e4, Tg: 1800, p: 1e5 }), 200);
const r = sim.simulate({ d: 25e-9, F: 0.15e4, Tg: 1800, p: 1e5 });
const counts = sim.addNoise(r.gates, 30, randn);
const nnMs = time(() => model.predict(counts, 1800, 1e5), 5000);
const costs = {
  node: process.version,
  cpu: cpus()[0]?.model ?? 'unknown',
  forward_ms_per_call: forwardMs,
  forward_rk4_steps: sim.timeGrid.length - 1,
  nn_ms_per_call: nnMs,
  nn_params: spec.n_params,
  weights_dtype: spec.weights.dtype,
  bytes_model_manifest: sizes(manifest),
  bytes_model_weights: sizes(bin),
  bytes_forward_params: sizes(readFileSync(new URL('soot-params.json', here))),
};
writeFileSync(new URL('costs.json', here), JSON.stringify(costs, null, 1) + '\n');
console.log(costs);
