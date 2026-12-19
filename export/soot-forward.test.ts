/**
 * Proves the TypeScript forward model reproduces the Python one (soot/physics.py).
 * Run: node --test export/soot-forward.test.ts   (Node >= 23.6 runs TypeScript directly)
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { loadForward, seededRandn, type ForwardParams } from './soot-forward.ts';

const here = new URL('.', import.meta.url);
const params: ForwardParams = JSON.parse(readFileSync(new URL('soot-params.json', here), 'utf8'));
const vectors = JSON.parse(readFileSync(new URL('test_vectors.json', here), 'utf8')).forward;
const sim = loadForward(params);

// Same float64 algorithm; only libm rounding (exp, pow) differs between NumPy and V8.
const TOL_T = 1e-7; // K
const TOL_REL = 1e-9; // relative to the largest gate of the channel

test('time grid matches', () => {
  assert.equal(sim.timeGrid.length, vectors.n_times);
});

test('temperature, diameter and gates match Python', () => {
  let eT = 0;
  let eD = 0;
  let eG = 0;
  vectors.cases.forEach((c: { d: number; F: number; Tg: number; p: number }, i: number) => {
    const r = sim.simulate(c);
    vectors.probe_index.forEach((j: number, k: number) => {
      eT = Math.max(eT, Math.abs(r.T[j] - vectors.T[i][k]));
      eD = Math.max(eD, Math.abs(r.diam[j] - vectors.d[i][k]) / c.d);
    });
    for (let ch = 0; ch < 2; ch++) {
      const ref: number[] = vectors.gates[i][ch];
      const scale = Math.max(...ref.map(Math.abs));
      for (let k = 0; k < ref.length; k++) eG = Math.max(eG, Math.abs(r.gates[ch][k] - ref[k]) / scale);
    }
  });
  assert.ok(eT < TOL_T, `T max diff ${eT} K`);
  assert.ok(eD < TOL_REL, `d max rel diff ${eD}`);
  assert.ok(eG < TOL_REL, `gates max rel diff ${eG}`);
});

test('scaling to counts matches Python', () => {
  let e = 0;
  vectors.cases.forEach((_: unknown, i: number) => {
    const { counts } = sim.scaleToCounts(vectors.gates[i], 30);
    for (let ch = 0; ch < 2; ch++) {
      const ref: number[] = vectors.counts_snr30[i][ch];
      const scale = Math.max(...ref.map(Math.abs));
      for (let k = 0; k < ref.length; k++) e = Math.max(e, Math.abs(counts[ch][k] - ref[k]) / scale);
    }
  });
  assert.ok(e < 1e-12, `max rel diff ${e}`);
});

test('noise has the requested peak SNR (statistical)', () => {
  const r = sim.simulate({ d: 30e-9, F: 0.15e4, Tg: 1800, p: 1e5 });
  const snr = 20;
  const { counts } = sim.scaleToCounts(r.gates, snr);
  let k = 0;
  for (let j = 1; j < counts[1].length; j++) if (counts[1][j] / sim.gateSamples[j] > counts[1][k] / sim.gateSamples[k]) k = j;
  const randn = seededRandn(1);
  const xs: number[] = [];
  for (let i = 0; i < 4000; i++) xs.push(sim.addNoise(r.gates, snr, randn)[1][k]);
  const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
  const sd = Math.sqrt(xs.reduce((a, b) => a + (b - mean) ** 2, 0) / xs.length);
  const perSample = counts[1][k] / sd / Math.sqrt(sim.gateSamples[k]);
  assert.ok(Math.abs(perSample / snr - 1) < 0.05, `peak SNR ${perSample}`);
});

test('two-colour pyrometry recovers the temperature', () => {
  const r = sim.simulate({ d: 30e-9, F: 0.08e4, Tg: 1800, p: 1e5 });
  // at the end of the pulse the gate ratio gives the (nearly uniform) particle temperature
  const k = 13;
  const T = sim.ratioTemperature(r.gates[0][k] / r.gates[1][k]);
  assert.ok(T > 2900 && T < 3300, `T = ${T}`);
});
