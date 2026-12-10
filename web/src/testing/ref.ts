/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * Straightforward CPU reference implementations (float64 accumulation) of
 * every kernel, used by the kernel tests and available to model tests.
 * Layout conventions match the kernels (row-major, see each kernel's docs).
 */

import type {Activation} from '../kernels/common.js';

export type Arr = ArrayLike<number>;

/** Seeded PRNG (mulberry32). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Uniform random Float32Array in [lo, hi). */
export function randArray(n: number, seed: number, lo = -1, hi = 1): Float32Array {
  const r = rng(seed);
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = lo + (hi - lo) * r();
  return a;
}

/** Random ints in [lo, hi). */
export function randInts(n: number, seed: number, lo: number, hi: number): Uint32Array {
  const r = rng(seed);
  const a = new Uint32Array(n);
  for (let i = 0; i < n; i++) a[i] = lo + Math.floor((hi - lo) * r());
  return a;
}

export function safeTanh(x: number): number {
  return Math.tanh(x);
}

export function act(a: Activation, x: number): number {
  switch (a) {
    case 'none':
      return x;
    case 'gelu':
      return 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
    case 'relu':
      return Math.max(x, 0);
    case 'elu':
      return x > 0 ? x : Math.exp(x) - 1;
    case 'silu':
      return x / (1 + Math.exp(-x));
    case 'tanh':
      return Math.tanh(x);
    case 'sigmoid':
      return 1 / (1 + Math.exp(-x));
  }
}

/** y[b][n] = act(sum_k W(n,k) x[b][k] + bias[n]); W 'oi' [N][K] or 'io' [K][N]. */
export function matvecRef(
  W: Arr,
  layout: 'oi' | 'io',
  N: number,
  K: number,
  x: Arr,
  batch = 1,
  bias?: Arr,
  activation: Activation = 'none',
): Float32Array {
  const y = new Float32Array(batch * N);
  for (let b = 0; b < batch; b++) {
    for (let n = 0; n < N; n++) {
      let s = 0;
      for (let k = 0; k < K; k++) s += (layout === 'oi' ? W[n * K + k] : W[k * N + n]) * x[b * K + k];
      if (bias) s += bias[n];
      y[b * N + n] = act(activation, s);
    }
  }
  return y;
}

export function rmsNormRef(x: Arr, D: number, scale?: Arr, eps = 1e-6): Float32Array {
  const rows = x.length / D;
  const y = new Float32Array(x.length);
  for (let r = 0; r < rows; r++) {
    let ss = 0;
    for (let j = 0; j < D; j++) ss += x[r * D + j] ** 2;
    const inv = 1 / Math.sqrt(ss / D + eps);
    for (let j = 0; j < D; j++) y[r * D + j] = x[r * D + j] * inv * (scale ? scale[j] : 1);
  }
  return y;
}

export function layerNormRef(x: Arr, D: number, scale?: Arr, bias?: Arr, eps = 1e-6): Float32Array {
  const rows = x.length / D;
  const y = new Float32Array(x.length);
  for (let r = 0; r < rows; r++) {
    let m = 0;
    for (let j = 0; j < D; j++) m += x[r * D + j];
    m /= D;
    let v = 0;
    for (let j = 0; j < D; j++) v += (x[r * D + j] - m) ** 2;
    const inv = 1 / Math.sqrt(v / D + eps);
    for (let j = 0; j < D; j++) {
      y[r * D + j] = (x[r * D + j] - m) * inv * (scale ? scale[j] : 1) + (bias ? bias[j] : 0);
    }
  }
  return y;
}

/** out[r] = scale * sum_c table[id'(r,c)]  (see kernels/embed.ts). */
export function embedRef(
  table: Arr,
  D: number,
  ids: Arr,
  C: number,
  opts: {offsets?: number[]; reservedBelow?: number; scale?: number} = {},
): Float32Array {
  const R = ids.length / C;
  const rows = table.length / D;
  const out = new Float32Array(R * D);
  for (let r = 0; r < R; r++) {
    for (let c = 0; c < C; c++) {
      let id = ids[r * C + c];
      if (id < 0) continue;
      if (id >= (opts.reservedBelow ?? 0)) id += opts.offsets?.[c] ?? 0;
      if (id >= rows) continue;
      for (let d = 0; d < D; d++) out[r * D + d] += table[id * D + d];
    }
    for (let d = 0; d < D; d++) out[r * D + d] *= opts.scale ?? 1;
  }
  return out;
}

/**
 * Single-query attention reference (one batch row).
 * keys/values: [n][Hkv*D] valid rows only.
 */
export function attentionRef(o: {
  q: Arr;
  keys: Arr[];
  values: Arr[];
  H: number;
  Hkv?: number;
  D: number;
  qScale?: Arr | number;
  sinkK?: Arr;
  sinkV?: Arr;
  softCap?: number;
}): Float32Array {
  const {H, D} = o;
  const Hkv = o.Hkv ?? H;
  const g = H / Hkv;
  const out = new Float32Array(H * D);
  const cap = (x: number) => (o.softCap ? o.softCap * Math.tanh(x / o.softCap) : x);
  for (let h = 0; h < H; h++) {
    const kvh = Math.floor(h / g);
    const logits: number[] = [];
    for (const k of o.keys) {
      let s = 0;
      for (let d = 0; d < D; d++) {
        const sc = typeof o.qScale === 'number' ? o.qScale : o.qScale ? o.qScale[d] : 1 / Math.sqrt(D);
        s += o.q[h * D + d] * sc * k[kvh * D + d];
      }
      logits.push(cap(s));
    }
    let sink: number | null = null;
    if (o.sinkK) {
      let s = 0;
      for (let d = 0; d < D; d++) s += o.q[h * D + d] * o.sinkK[kvh * D + d];
      sink = cap(s);
    }
    const all = sink === null ? logits : [...logits, sink];
    if (!all.length) continue;
    const m = Math.max(...all);
    const e = all.map((l) => Math.exp(l - m));
    const z = e.reduce((a, b) => a + b, 0);
    for (let d = 0; d < D; d++) {
      let acc = 0;
      for (let j = 0; j < logits.length; j++) acc += e[j] * o.values[j][kvh * D + d];
      if (sink !== null) acc += e[logits.length] * o.sinkV![kvh * D + d];
      out[h * D + d] = acc / z;
    }
  }
  return out;
}

// --- RNG / sampling (bit-compatible with WGSL_RNG) ---

export function pcgHash(v: number): number {
  const state = (Math.imul(v >>> 0, 747796405) + 2891336453) >>> 0;
  const word = Math.imul(((state >>> ((state >>> 28) + 4)) ^ state) >>> 0, 277803737) >>> 0;
  return ((word >>> 22) ^ word) >>> 0;
}

export function randUniformRef(seed: number, a: number, b: number, i: number): number {
  const h = pcgHash((i + pcgHash((b + pcgHash((a + pcgHash(seed)) >>> 0)) >>> 0)) >>> 0);
  return Math.fround((Math.fround(h >>> 8) + 0.5) * (1 / 16777216));
}

export interface SampleRefResult {
  index: number;
  /** Gap between best and second-best score (to tolerate f32 near-ties). */
  margin: number;
  scores: Float64Array;
}

/** Mirrors kernels/sample.ts. `logits` is the range [start, start+count). */
export function sampleRef(o: {
  logits: Arr;
  uncond?: Arr;
  cfgScale?: number;
  softCap?: number;
  temperature: number;
  topK: number;
  seed: number;
  step: number;
  salt: number;
}): SampleRefResult {
  const n = o.logits.length;
  const cap = (x: number) => (o.softCap ? o.softCap * Math.tanh(x / o.softCap) : x);
  const l = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let v = cap(o.logits[i]);
    if (o.uncond) v = v + (o.cfgScale ?? 0) * (v - cap(o.uncond[i]));
    l[i] = Math.fround(v);
  }
  let thresh = -Infinity;
  if (o.topK > 0 && o.topK < n) {
    const sorted = Array.from(l).sort((a, b) => b - a);
    thresh = sorted[o.topK - 1];
  }
  const scores = new Float64Array(n).fill(-Infinity);
  for (let i = 0; i < n; i++) {
    if (l[i] < thresh) continue;
    let s = l[i];
    if (o.temperature > 0) {
      const u = randUniformRef(o.seed, o.step, o.salt, i);
      s += o.temperature * -Math.log(-Math.log(u));
    }
    scores[i] = s;
  }
  let best = 0;
  for (let i = 1; i < n; i++) if (scores[i] > scores[best]) best = i;
  let second = -Infinity;
  for (let i = 0; i < n; i++) if (i !== best) second = Math.max(second, scores[i]);
  return {index: best, margin: scores[best] - second, scores};
}

/** conv_general_dilated (NHWC/HWIO, batch 1); see kernels/conv2d.ts. */
export function conv2dRef(o: {
  x: Arr;
  H: number;
  W: number;
  Cin: number;
  w: Arr;
  KH: number;
  KW: number;
  Cout: number;
  bias?: Arr;
  strides?: [number, number];
  padding?: [[number, number], [number, number]];
  lhsDilation?: [number, number];
  rhsDilation?: [number, number];
  inputActivation?: Activation;
  activation?: Activation;
}): {y: Float32Array; Ho: number; Wo: number} {
  const [sh, sw] = o.strides ?? [1, 1];
  const pad = o.padding ?? [
    [0, 0],
    [0, 0],
  ];
  const [dh, dw] = o.lhsDilation ?? [1, 1];
  const [rh, rw] = o.rhsDilation ?? [1, 1];
  const Hd = dh * (o.H - 1) + 1;
  const Wd = dw * (o.W - 1) + 1;
  const Ho = Math.floor((Hd + pad[0][0] + pad[0][1] - (rh * (o.KH - 1) + 1)) / sh) + 1;
  const Wo = Math.floor((Wd + pad[1][0] + pad[1][1] - (rw * (o.KW - 1) + 1)) / sw) + 1;
  const y = new Float32Array(Ho * Wo * o.Cout);
  const ia = o.inputActivation ?? 'none';
  for (let oh = 0; oh < Ho; oh++) {
    for (let ow = 0; ow < Wo; ow++) {
      for (let co = 0; co < o.Cout; co++) {
        let s = o.bias ? o.bias[co] : 0;
        for (let kh = 0; kh < o.KH; kh++) {
          const yd = oh * sh + kh * rh - pad[0][0];
          if (yd < 0 || yd >= Hd || yd % dh) continue;
          const iy = yd / dh;
          for (let kw = 0; kw < o.KW; kw++) {
            const xd = ow * sw + kw * rw - pad[1][0];
            if (xd < 0 || xd >= Wd || xd % dw) continue;
            const ix = xd / dw;
            for (let ci = 0; ci < o.Cin; ci++) {
              s += act(ia, o.x[(iy * o.W + ix) * o.Cin + ci]) * o.w[((kh * o.KW + kw) * o.Cin + ci) * o.Cout + co];
            }
          }
        }
        y[(oh * Wo + ow) * o.Cout + co] = act(o.activation ?? 'none', s);
      }
    }
  }
  return {y, Ho, Wo};
}

/** Non-streaming overlap-add of [frames][L] with window: length (F-1)*S+L. */
export function overlapAddRef(frames: Arr, F: number, L: number, S: number, window?: Arr): Float32Array {
  const out = new Float32Array((F - 1) * S + L);
  for (let f = 0; f < F; f++) {
    for (let j = 0; j < L; j++) out[f * S + j] += frames[f * L + j] * (window ? window[j] : 1);
  }
  return out;
}

/** Direct inverse real DFT (numpy irfft(n=N)) of nb = N/2+1 complex bins. */
export function irfftRef(re: Arr, im: Arr, N: number): Float64Array {
  const nb = Math.floor(N / 2) + 1;
  const out = new Float64Array(N);
  for (let t = 0; t < N; t++) {
    let s = re[0];
    for (let k = 1; k < nb; k++) {
      const ang = (2 * Math.PI * k * t) / N;
      const w = N % 2 === 0 && k === nb - 1 ? 1 : 2;
      s += w * (re[k] * Math.cos(ang) - (w === 1 ? 0 : im[k] * Math.sin(ang)));
    }
    out[t] = s / N;
  }
  return out;
}
