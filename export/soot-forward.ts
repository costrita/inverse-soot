/**
 * Plain TypeScript port of the LII forward model of "Inverse soot" (soot/physics.py). No dependencies.
 *
 * Load the constants from export/soot-params.json and simulate one primary particle:
 *
 *   const sim = loadForward(params);
 *   const r = sim.simulate({ d: 30e-9, F: 0.15e4, Tg: 1800, p: 1e5 });   // SI units, F in J/m^2
 *   r.t, r.T, r.diam            // time grid (s), temperature (K), diameter (m)
 *   r.signal[0], r.signal[1]    // LII photon signal, blue and red, baseline subtracted
 *   r.gates[0], r.gates[1]      // the 64 detector gates per channel, as the network expects
 *
 * Same equations, same fixed-step RK4 schedule and same gate quadrature as the Python model, so the
 * results agree to rounding (see soot-forward.test.ts). One call is about 4300 RK4 steps.
 */

export interface ForwardParams {
  constants: { kB: number; h: number; c: number; R: number };
  soot: { rho: number; cs_coef: number[]; E_m: number };
  laser: { lambda: number; fwhm: number };
  conduction: { alpha_T: number; W_air: number; gamma_coef: number[]; kappa_300: number; kappa_exp: number };
  sublimation: { p_ref: number; T_ref: number; dH_v: number; W_v: number; alpha_M: number; d_min: number };
  derived: { sigma_t: number; rad_coef: number };
  detection: { lambdas: number[]; gate_edges: number[]; sample_dt: number };
  schedule: number[][];
  noise: { ENF: number; read_frac: number };
  ranges: Record<string, number[]>;
}

export interface Conditions {
  d: number; // initial primary-particle diameter (m)
  F: number; // laser fluence (J/m^2)
  Tg: number; // gas temperature (K)
  p: number; // gas pressure (Pa)
}

export interface Simulation {
  t: Float64Array;
  T: Float64Array;
  diam: Float64Array;
  signal: [Float64Array, Float64Array];
  gates: [Float64Array, Float64Array];
}

export interface Forward {
  params: ForwardParams;
  timeGrid: Float64Array;
  gateSamples: Float64Array;
  simulate(c: Conditions): Simulation;
  /** Clean gates scaled to photo-electron counts at a peak SNR (per 1 ns sample, red channel). */
  scaleToCounts(gates: [ArrayLike<number>, ArrayLike<number>], snr: number): { counts: [Float64Array, Float64Array]; readVar: number };
  /** Noisy counts: shot noise with excess noise factor plus read noise (Gaussian approximation). */
  addNoise(gates: [ArrayLike<number>, ArrayLike<number>], snr: number, randn: () => number): [Float64Array, Float64Array];
  /** Two-colour pyrometry: temperature from the blue / red photon ratio (grey E(m)). NaN if out of range. */
  ratioTemperature(ratio: number): number;
}

/** A small seeded normal generator (mulberry32 + Box-Muller), handy for the demo. */
export function seededRandn(seed: number): () => number {
  let a = seed >>> 0;
  const uni = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => {
    const u = 1 - uni();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * uni());
  };
}

export function loadForward(params: ForwardParams): Forward {
  const { kB, h: HP, c: CL, R } = params.constants;
  const { rho, cs_coef, E_m } = params.soot;
  const lamL = params.laser.lambda;
  const { alpha_T, W_air, gamma_coef: g, kappa_300, kappa_exp } = params.conduction;
  const { p_ref, T_ref, dH_v, W_v, alpha_M, d_min } = params.sublimation;
  const { sigma_t, rad_coef } = params.derived;
  const edges = params.detection.gate_edges;
  const lambdas = params.detection.lambdas;
  const nGates = edges.length - 1;
  const PI = Math.PI;

  // time grid
  const ts: number[] = [params.schedule[0][0]];
  for (const [a, b, h] of params.schedule) {
    const n = Math.round((b - a) / h);
    for (let i = 1; i <= n; i++) ts.push(a + h * i);
  }
  const timeGrid = Float64Array.from(ts);
  const nt = timeGrid.length;

  // gate-edge interpolation (searchsorted right - 1, clipped)
  const eIdx = new Int32Array(edges.length);
  const eW = new Float64Array(edges.length);
  for (let k = 0; k < edges.length; k++) {
    let lo = 0;
    let hi = nt; // first index with t > edge
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (timeGrid[mid] <= edges[k]) lo = mid + 1;
      else hi = mid;
    }
    const i = Math.min(Math.max(lo - 1, 0), nt - 2);
    eIdx[k] = i;
    eW[k] = (edges[k] - timeGrid[i]) / (timeGrid[i + 1] - timeGrid[i]);
  }
  const gateSamples = Float64Array.from({ length: nGates }, (_, k) => (edges[k + 1] - edges[k]) / params.detection.sample_dt);

  const laser = (t: number) => Math.exp(-0.5 * (t / sigma_t) ** 2) / (sigma_t * Math.sqrt(2 * PI));
  const cs = (T: number) => cs_coef[0] + cs_coef[1] * T + cs_coef[2] / T ** 2;
  const pv = (T: number) => p_ref * Math.exp(-(dH_v / R) * (1 / T - 1 / T_ref));
  const massFlux = (T: number) => alpha_M * pv(T) * Math.sqrt(W_v / (2 * PI * R * T));
  const planckPhotons = (lam: number, T: number) => (8 * PI ** 3 * CL * E_m) / (lam ** 5 * Math.expm1((HP * CL) / (lam * kB * T)));

  function simulate({ d: d0, F, Tg, p }: Conditions): Simulation {
    const gam = g[0] + Tg * (g[1] + Tg * (g[2] + Tg * (g[3] + Tg * g[4])));
    const hFm = ((((PI * alpha_T * p) / (2 * Tg)) * Math.sqrt((R * Tg) / (2 * PI * W_air)) * (gam + 1)) / (gam - 1));
    const hC = 2 * PI * kappa_300 * (Tg / 300) ** kappa_exp;
    const out = new Float64Array(2);
    const deriv = (t: number, T: number, d: number) => {
      const qAbs = (PI ** 2 * d ** 3 * E_m * F * laser(t)) / lamL;
      const qCond = (hFm * d ** 2 * (T - Tg)) / (1 + (hFm * d) / hC);
      const on = Math.min(Math.max(d / d_min - 1, 0), 1);
      const j = massFlux(T) * on;
      const qSub = (dH_v / W_v) * PI * d ** 2 * j;
      const qRad = rad_coef * E_m * d ** 3 * (T ** 5 - Tg ** 5);
      const heatCap = (rho * cs(T) * PI * d ** 3) / 6;
      out[0] = (qAbs - qCond - qSub - qRad) / heatCap;
      out[1] = (-2 * j) / rho;
      return out;
    };
    const Ts = new Float64Array(nt);
    const ds = new Float64Array(nt);
    let T = Tg;
    let d = d0;
    Ts[0] = T;
    ds[0] = d;
    let k = 1;
    for (const [a, b, h] of params.schedule) {
      const n = Math.round((b - a) / h);
      for (let i = 0; i < n; i++) {
        const t = a + i * h;
        let r = deriv(t, T, d);
        const k1T = r[0], k1d = r[1];
        r = deriv(t + 0.5 * h, T + 0.5 * h * k1T, d + 0.5 * h * k1d);
        const k2T = r[0], k2d = r[1];
        r = deriv(t + 0.5 * h, T + 0.5 * h * k2T, d + 0.5 * h * k2d);
        const k3T = r[0], k3d = r[1];
        r = deriv(t + h, T + h * k3T, d + h * k3d);
        const k4T = r[0], k4d = r[1];
        T = T + (h / 6) * (k1T + 2 * k2T + 2 * k3T + k4T);
        d = d + (h / 6) * (k1d + 2 * k2d + 2 * k3d + k4d);
        if (d < 0) d = 0;
        Ts[k] = T;
        ds[k] = d;
        k++;
      }
    }
    const signal: Float64Array[] = [];
    const gates: Float64Array[] = [];
    for (const lam of lambdas) {
      const s = new Float64Array(nt);
      const base = d0 ** 3 * planckPhotons(lam, Tg);
      for (let i = 0; i < nt; i++) s[i] = ds[i] ** 3 * planckPhotons(lam, Ts[i]) - base;
      const cum = new Float64Array(nt);
      let acc = 0;
      for (let i = 1; i < nt; i++) {
        acc += 0.5 * (s[i] + s[i - 1]) * (timeGrid[i] - timeGrid[i - 1]);
        cum[i] = acc;
      }
      const ce = new Float64Array(edges.length);
      for (let e = 0; e < edges.length; e++) ce[e] = cum[eIdx[e]] * (1 - eW[e]) + cum[eIdx[e] + 1] * eW[e];
      const gt = new Float64Array(nGates);
      for (let e = 0; e < nGates; e++) gt[e] = ce[e + 1] - ce[e];
      signal.push(s);
      gates.push(gt);
    }
    return { t: timeGrid, T: Ts, diam: ds, signal: signal as [Float64Array, Float64Array], gates: gates as [Float64Array, Float64Array] };
  }

  const { ENF, read_frac } = params.noise;
  function scaleToCounts(gates: [ArrayLike<number>, ArrayLike<number>], snr: number) {
    let peak = -Infinity;
    for (let k = 0; k < nGates; k++) peak = Math.max(peak, gates[1][k] / gateSamples[k]);
    const nPk = ENF * (1 + read_frac) * snr * snr;
    const a = nPk / peak;
    const counts = [Float64Array.from(gates[0], (v) => v * a), Float64Array.from(gates[1], (v) => v * a)] as [Float64Array, Float64Array];
    return { counts, readVar: read_frac * ENF * nPk };
  }
  function addNoise(gates: [ArrayLike<number>, ArrayLike<number>], snr: number, randn: () => number) {
    const { counts, readVar } = scaleToCounts(gates, snr);
    for (const ch of counts)
      for (let k = 0; k < nGates; k++) ch[k] += Math.sqrt(ENF * Math.max(ch[k], 0) + gateSamples[k] * readVar) * randn();
    return counts;
  }
  function ratioTemperature(ratio: number) {
    const f = (T: number) => planckPhotons(lambdas[0], T) / planckPhotons(lambdas[1], T);
    if (!Number.isFinite(ratio) || ratio <= f(500) || ratio >= f(8000)) return NaN;
    let a = 500;
    let b = 8000;
    for (let i = 0; i < 60; i++) {
      const m = 0.5 * (a + b);
      if (f(m) < ratio) a = m;
      else b = m;
    }
    return 0.5 * (a + b);
  }
  return { params, timeGrid, gateSamples, simulate, scaleToCounts, addNoise, ratioTemperature };
}
