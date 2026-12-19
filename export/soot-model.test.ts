/**
 * Proves the plain TypeScript inference reproduces PyTorch, that the exported weight precision
 * leaves the reported metrics unchanged, and that forward model + network work end to end.
 * Run: node --test export/soot-model.test.ts   (Node >= 23.6 runs TypeScript directly)
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { loadForward, seededRandn, type ForwardParams } from './soot-forward.ts';
import { loadModel, type ModelSpec } from './soot-model.ts';

const here = new URL('.', import.meta.url);
const spec: ModelSpec = JSON.parse(readFileSync(new URL('models/mono.json', here), 'utf8'));
const bin = readFileSync(new URL(`models/${spec.weights.file}`, here));
const precision = JSON.parse(readFileSync(new URL('models/precision.json', here), 'utf8'));
const params: ForwardParams = JSON.parse(readFileSync(new URL('soot-params.json', here), 'utf8'));
const v = JSON.parse(readFileSync(new URL('test_vectors.json', here), 'utf8')).model;
const model = loadModel(spec, bin);

// PyTorch in float64 with exactly the exported weights: only summation order differs.
const TOL_EXPORTED = 1e-9;

test('features match Python', () => {
  let e = 0;
  v.counts.forEach((c: [number[], number[]], i: number) => {
    const x = model.features(c, v.Tg[i], v.p[i]);
    for (let j = 0; j < x.length; j++) e = Math.max(e, Math.abs(x[j] - v.features[i][j]) / (1 + Math.abs(v.features[i][j])));
  });
  assert.ok(e < 1e-12, `max diff ${e}`);
});

test('ensemble mean and variance match PyTorch with the exported weights', () => {
  let em = 0, ev = 0;
  v.counts.forEach((c: [number[], number[]], i: number) => {
    const r = model.predict(c, v.Tg[i], v.p[i]);
    em = Math.max(em, Math.abs(r.mean - v.mean_exported[i]));
    ev = Math.max(ev, Math.abs(r.variance - v.var_exported[i]) / v.var_exported[i]);
  });
  assert.ok(em < TOL_EXPORTED && ev < TOL_EXPORTED, `diffs ${em}, ${ev}`);
});

test('the exported weight precision leaves every reported metric unchanged', () => {
  // precision.json re-runs the evaluation's network metrics (2000 test signals x 5 noise levels)
  // with the weights rounded to float16 and to float32, and compares them with results/metrics.json
  // at the precision the report prints. float16 is used only if nothing changes.
  const dtype = spec.weights.dtype;
  assert.equal(dtype, precision.chosen_dtype);
  assert.equal(precision.metrics_unchanged[dtype], true);
  // On the test vectors, the TypeScript output stays within the measured worst case against the
  // trained float32 model (float32 export: ~1.4e-6 in ln d, i.e. 0.00014 % in d).
  const bound = precision.max_abs_diff_mean_ln_d[dtype];
  assert.ok(bound < (dtype === 'float32' ? 1e-5 : 1e-3), `worst-case shift ${bound}`);
  let em = 0, ev = 0;
  v.counts.forEach((c: [number[], number[]], i: number) => {
    const r = model.predict(c, v.Tg[i], v.p[i]);
    em = Math.max(em, Math.abs(r.mean - v.mean_trained[i]));
    ev = Math.max(ev, Math.abs(r.variance - v.var_trained[i]) / v.var_trained[i]);
  });
  assert.ok(em <= bound + 1e-9, `mean shift ${em} > ${bound}`);
  assert.ok(ev <= precision.max_rel_diff_var[dtype] + 1e-9, `variance shift ${ev}`);
});

test('weights file is intact and browser sized', () => {
  assert.equal(spec.weights.count, spec.n_params);
  assert.equal(bin.length, spec.weights.bytes);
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
