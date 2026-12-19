/**
 * Plain TypeScript inference for the size network of "Inverse soot". No ML library.
 *
 *   const spec = await (await fetch('/models/mono.json')).json();                 // manifest
 *   const bin = await (await fetch('/models/' + spec.weights.file)).arrayBuffer(); // weights
 *   const model = loadModel(spec, bin);
 *   const r = model.predict(counts, Tg, p);   // counts: [blue[64], red[64]] noisy gate counts
 *   r.d_nm, r.lo95_nm, r.hi95_nm               // estimate and 95 % interval of the diameter
 *
 * The network is an ensemble of 5 heteroscedastic MLPs; each predicts a Gaussian over ln(d / 1 nm),
 * and the ensemble reports the mixture mean and variance (times a validation-fitted scale).
 * The weights are little-endian float32 (float16 is also understood); arithmetic is float64.
 * Works in the browser and in Node.
 */

export interface Layer {
  in: number;
  out: number;
  activation: 'silu' | 'linear';
}

export interface Norm {
  x_mean: number[];
  x_std: number[];
  y_mean: number[];
  y_std: number[];
}

export interface ModelSpec {
  model: string;
  n_members: number;
  n_params: number;
  layers: Layer[];
  var_scale: number;
  gate_samples: number[];
  normalisation: Norm[];
  weights: { file: string; dtype: 'float32' | 'float16'; count: number; bytes: number };
}

export interface Prediction {
  mean: number; // ln(d / 1 nm)
  variance: number;
  d_nm: number;
  lo95_nm: number;
  hi95_nm: number;
  members: { mean: number; variance: number }[];
}

/** IEEE 754 half precision to number. */
function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

function decode(buf: ArrayBuffer | ArrayBufferView, dtype: string, count: number, bytes: number): Float32Array {
  const view = ArrayBuffer.isView(buf) ? new DataView(buf.buffer, buf.byteOffset, buf.byteLength) : new DataView(buf);
  const size = dtype === 'float16' ? 2 : 4;
  if (view.byteLength !== bytes || bytes !== size * count)
    throw new Error(`weights: expected ${bytes} bytes (${count} x ${dtype}), got ${view.byteLength}`);
  const out = new Float32Array(count);
  if (dtype === 'float16') for (let i = 0; i < count; i++) out[i] = halfToFloat(view.getUint16(2 * i, true));
  else for (let i = 0; i < count; i++) out[i] = view.getFloat32(4 * i, true);
  return out;
}

interface Dense {
  W: Float32Array;
  b: Float32Array;
  nIn: number;
  nOut: number;
  silu: boolean;
}

const softplus = (x: number) => (x > 20 ? x : Math.log1p(Math.exp(x)));

export function loadModel(spec: ModelSpec, weights: ArrayBuffer | ArrayBufferView) {
  const w = decode(weights, spec.weights.dtype, spec.weights.count, spec.weights.bytes);
  // normalisation constants are float32 values written as short decimals: round them back exactly
  const norms: Norm[] = spec.normalisation.map((n) => ({
    x_mean: n.x_mean.map(Math.fround),
    x_std: n.x_std.map(Math.fround),
    y_mean: n.y_mean.map(Math.fround),
    y_std: n.y_std.map(Math.fround),
  }));
  let o = 0;
  const members: Dense[][] = [];
  for (let m = 0; m < spec.n_members; m++) {
    const layers: Dense[] = [];
    for (const l of spec.layers) {
      const W = w.subarray(o, o + l.in * l.out);
      o += l.in * l.out;
      const b = w.subarray(o, o + l.out);
      o += l.out;
      layers.push({ W, b, nIn: l.in, nOut: l.out, silu: l.activation === 'silu' });
    }
    members.push(layers);
  }
  if (o !== w.length) throw new Error(`weight count mismatch: used ${o} of ${w.length}`);
  const nIn = spec.layers[0].in;
  const gs = spec.gate_samples;
  const nG = gs.length;

  /** Raw network inputs from the counts and the known gas state (see the spec's `features`). */
  function features(counts: [ArrayLike<number>, ArrayLike<number>], Tg: number, p: number): Float64Array {
    const x = new Float64Array(nIn);
    let total = 0;
    for (let k = 0; k < nG; k++) total += counts[1][k];
    for (let c = 0; c < 2; c++) for (let k = 0; k < nG; k++) x[c * nG + k] = (1000 * (counts[c][k] / gs[k])) / total;
    x[2 * nG] = Tg / 1000;
    x[2 * nG + 1] = Math.log(p / 1e5);
    return x;
  }

  function member(layers: Dense[], norm: Norm, x: Float64Array) {
    let a: Float64Array = Float64Array.from(x, (v, i) => (v - norm.x_mean[i]) / norm.x_std[i]);
    for (const { W, b, nIn: ni, nOut, silu } of layers) {
      const y = new Float64Array(nOut);
      for (let i = 0; i < nOut; i++) {
        let s = b[i];
        const row = i * ni;
        for (let j = 0; j < ni; j++) s += W[row + j] * a[j];
        y[i] = silu ? s / (1 + Math.exp(-s)) : s;
      }
      a = y;
    }
    const ys = norm.y_std[0];
    return { mean: a[0] * ys + norm.y_mean[0], variance: (softplus(a[1]) + 1e-6) * ys * ys };
  }

  function predictFeatures(x: Float64Array): Prediction {
    const ms = members.map((layers, k) => member(layers, norms[k], x));
    const mean = ms.reduce((s, m) => s + m.mean, 0) / ms.length;
    const spread = ms.reduce((s, m) => s + m.variance + (m.mean - mean) ** 2, 0) / ms.length;
    const variance = spread * spec.var_scale;
    const sd = Math.sqrt(variance);
    return { mean, variance, d_nm: Math.exp(mean), lo95_nm: Math.exp(mean - 1.959964 * sd), hi95_nm: Math.exp(mean + 1.959964 * sd), members: ms };
  }

  return {
    spec,
    features,
    predictFeatures,
    predict: (counts: [ArrayLike<number>, ArrayLike<number>], Tg: number, p: number) => predictFeatures(features(counts, Tg, p)),
  };
}
