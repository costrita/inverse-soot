/**
 * Proves the plain TypeScript inference reproduces PyTorch, and that forward model + network work
 * end to end in TypeScript.
 * Run: node --test export/soot-model.test.ts   (Node >= 23.6 runs TypeScript directly)
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { loadForward, seededRandn, type ForwardParams } from './soot-forward.ts';
import { loadModel, type ModelSpec } from './soot-model.ts';

const here = new URL('.', import.meta.url);
const spec: ModelSpec = JSON.parse(readFileSync(new URL('models/mono.json', here), 'utf8'));
const params: ForwardParams = JSON.parse(readFileSync(new URL('soot-params.json', here), 'utf8'));
const v = JSON.parse(readFileSync(new URL('test_vectors.json', here), 'utf8')).model;
const model = loadModel(spec);

// float64 PyTorch with the same float32 weights: only summation order differs.
const TOL64 = 1e-9;
// float32 PyTorch, as trained.
const TOL32 = 1e-4;

test('features match Python', () => {
  let e = 0;
  v.counts.forEach((c: [number[], number[]], i: number) => {
    const x = model.features(c, v.Tg[i], v.p[i]);
    for (let j = 0; j < x.length; j++) e = Math.max(e, Math.abs(x[j] - v.features[i][j]) / (1 + Math.abs(v.features[i][j])));
  });
  assert.ok(e < 1e-12, `max diff ${e}`);
});

test('ensemble mean and variance match PyTorch', () => {
  let em64 = 0, ev64 = 0, em32 = 0, ev32 = 0;
  v.counts.forEach((c: [number[], number[]], i: number) => {
    const r = model.predict(c, v.Tg[i], v.p[i]);
    em64 = Math.max(em64, Math.abs(r.mean - v.mean_float64[i]));
    ev64 = Math.max(ev64, Math.abs(r.variance - v.var_float64[i]) / v.var_float64[i]);
    em32 = Math.max(em32, Math.abs(r.mean - v.mean_float32[i]));
    ev32 = Math.max(ev32, Math.abs(r.variance - v.var_float32[i]) / v.var_float32[i]);
  });
  assert.ok(em64 < TOL64 && ev64 < TOL64, `float64 diffs ${em64}, ${ev64}`);
  assert.ok(em32 < TOL32 && ev32 < 1e-3, `float32 diffs ${em32}, ${ev32}`);
});

test('parameter count is browser sized', () => {
  assert.equal(spec.weights.count, spec.n_params);
  assert.ok(spec.n_params < 200000);
});

test('end to end in TypeScript: simulate, add noise, estimate', () => {
  const sim = loadForward(params);
  const randn = seededRandn(42);
  for (const dTrue of [8e-9, 20e-9, 50e-9]) {
    const r = sim.simulate({ d: dTrue, F: 0.15e4, Tg: 1800, p: 1e5 });
    const counts = sim.addNoise(r.gates, 100, randn);
    const est = model.predict(counts, 1800, 1e5);
    const rel = Math.abs(est.d_nm / (dTrue * 1e9) - 1);
    assert.ok(rel < 0.15, `d = ${dTrue * 1e9} nm estimated ${est.d_nm.toFixed(2)} nm`);
    assert.ok(est.lo95_nm < est.d_nm && est.d_nm < est.hi95_nm);
  }
});
