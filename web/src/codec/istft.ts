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
 * Codec output stage (codec_golden.py steps 11-14):
 *
 *  - `istftSynthesis`: frames[v, n] = mask(v) * sum_r spec[v, r] * basis[r, n]
 *    for the V = G*T spectra of a step (spec [G, T, bins, 2] read as
 *    [V, 2*bins], basis [bins, 2, L] read as [2*bins, L]). mask(v) = 0 for the
 *    first `lookahead` STFT frames of the stream (frame index s*T + t, s =
 *    step counter), 1 after: the decoder lookahead (step 11).
 *  - `overlapAddInterleaved`: hop H, frame L = 2H; per group
 *    out[m*H + j] = prev[j] + frames[m][j] with prev = the carried tail for
 *    m = 0 and the second half of frame m-1 after; the second half of the last
 *    frame becomes the new tail (updated in place: each thread owns one tail
 *    sample). Output interleaved [T*H, G] (L R L R ...).
 *  - `floatToInt16Packed`: round_half_even(scale * clip(gain * x, -1, 1) +
 *    offset), two int16 per u32 word (little-endian: sample 2i in the low
 *    half), i.e. the bytes of an Int16Array of the interleaved samples.
 */

import type {Gpu} from '../gpu/device.js';
import {bindView, numel, type Tensor} from '../gpu/buffers.js';
import {ParamStruct} from '../gpu/params.js';
import {grid1d, type Dispatch} from '../gpu/plan.js';
import {buildDispatch, check, checkDtype, checkNoAlias, wgslLoader, type Counter} from '../kernels/common.js';

const SynthParams = new ParamStruct('Params', {
  x_off: 'u32',
  b_off: 'u32',
  y_off: 'u32',
  ctr: 'u32',
});

/**
 * iSTFT synthesis matmul. Workgroups of 64 output columns x 4 bin slices
 * (256 threads), one per (column block, group): every thread accumulates
 * the T frames of its group for one column over a quarter of the bins, the
 * slices are summed in workgroup memory. The spectra are staged in chunks of
 * 64 bins; Re and Im are accumulated separately (E, O) and added at the end.
 *
 * `compensated` (default): every sum is a compensated dot product (Ogita,
 * Rump & Oishi "Dot2": Dekker's TwoProduct + TwoSum, error terms carried in
 * a second f32), about as accurate as f64 accumulation. The
 * synthesis is ill-conditioned (codec_short frame 1: sum |terms| ~ 600x the
 * largest output; large low-frequency bins cancel), so plain f32
 * accumulation costs up to ~3e-5 relative error here, the largest error in
 * the decoder; compensated it is ~3e-8. ~20 flops per MAC on ~0.2% of the
 * codec's MACs (+~3% of the codec's flops). Needs IEEE f32 add/mul without
 * reassociation (WGSL semantics); value-changing fast-math would at worst
 * drop the correction terms (back to plain f32 accuracy).
 *
 * `symmetric`: the basis of a real inverse DFT with a symmetric window
 * (codec bundles: periodic Hann, fft_length = frame_length) satisfies
 * basis[k, 0, L-n] = basis[k, 0, n] and basis[k, 1, L-n] = -basis[k, 1, n],
 * so only columns 0..L/2 are computed (and read):
 * frame[n] = E[n] + O[n], frame[L-n] = E[n] - O[n] for 0 < n < L/2.
 * Half the MACs and basis bytes; exact up to round-off for such a basis
 * (the stored f32 basis is symmetric to ~1e-18 absolute).
 */
export async function istftSynthesis(
  gpu: Gpu,
  a: {
    label?: string;
    /** [G, T, bins, 2] f32 */
    spec: Tensor;
    /** [bins, 2, L] f32 or f16 */
    basis: Tensor;
    /** [G, T, L] f32 */
    frames: Tensor;
    groups: number;
    framesPerStep: number;
    lookahead: number;
    counter: Counter;
    /** Use the basis symmetry (see above); the basis must have it. */
    symmetric?: boolean;
    /** Compensated (Dot2) accumulation, default true (see above). */
    compensated?: boolean;
  },
): Promise<Dispatch> {
  const op = `istftSynthesis(${a.label ?? ''})`;
  const [bins, two, L] = a.basis.shape;
  check(two === 2, op, 'basis must be [bins, 2, L]');
  const G = a.groups;
  const T = a.framesPerStep;
  check(T >= 1 && T <= 8, op, 'frames per step must be 1..8');
  const sym = !!a.symmetric;
  const comp = a.compensated !== false;
  check(!sym || L % 2 === 0, op, 'symmetric needs an even frame length');
  checkDtype(a.spec, ['f32'], op, 'spec');
  checkDtype(a.frames, ['f32'], op, 'frames');
  checkDtype(a.basis, ['f32', 'f16'], op, 'basis');
  check(numel(a.spec.shape) === G * T * 2 * bins, op, `spec must have ${G * T * 2 * bins} elements`);
  check(numel(a.frames.shape) === G * T * L, op, `frames must have ${G * T * L} elements`);
  checkNoAlias(op, [a.frames], [a.spec, a.basis]);
  const xb = bindView(gpu, a.spec);
  const bb = bindView(gpu, a.basis);
  const yb = bindView(gpu, a.frames);
  const cb = bindView(gpu, a.counter.state);
  const params = SynthParams.createBuffer(gpu, {
    x_off: xb.elemOffset, b_off: bb.elemOffset, y_off: yb.elemOffset, ctr: cb.elemOffset + a.counter.index,
  });
  const COLS = sym ? L / 2 + 1 : L;
  const NC = 64;
  // bin slices; 2 when compensated with T > 4 (vec2 partials, 16 KiB limit)
  const NS = comp && T > 4 ? 2 : 4;
  const KCH = 64;
  const code = `${SynthParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
${wgslLoader('B', 2, a.basis.dtype as 'f32', 1)}
@group(0) @binding(3) var<storage, read> Ctr: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
const T: u32 = ${T}u;
const K: u32 = ${bins}u;
const L: u32 = ${L}u;
const COLS: u32 = ${COLS}u;
const NC: u32 = ${NC}u;
const NS: u32 = ${NS}u;
const KCH: u32 = ${KCH}u;
const LOOKAHEAD: u32 = ${a.lookahead}u;
var<workgroup> xs: array<${comp ? 'vec4<f32>' : 'vec2<f32>'}, ${T * KCH}>;
var<workgroup> red: array<${comp ? 'vec2<f32>' : 'f32'}, ${(NS - 1) * NC * 2 * T}>;
${comp ? `// Error-free transformations (Dot2): s + e == a + b exactly.
fn two_sum(a: f32, b: f32) -> vec2<f32> {
  let s = a + b;
  let bb = s - a;
  return vec2<f32>(s, (a - (s - bb)) + (b - bb));
}
// Veltkamp split: a == hi + lo exactly, hi and lo with <= 12 significant bits
fn split(a: f32) -> vec2<f32> {
  let c = 4097.0 * a;
  let hi = c - (c - a);
  return vec2<f32>(hi, a - hi);
}
// acc (sum, correction) += x * b, with x = xs.x + xs.y and b = bs.x + bs.y
// split: Dekker's TwoProduct, exact without a fused fma (WGSL's fma is not
// fused everywhere, e.g. SwiftShader) and unaffected by fma contraction
// (all partial products are exact).
fn dot2(acc: vec2<f32>, xs: vec2<f32>, bs: vec2<f32>) -> vec2<f32> {
  let x = xs.x + xs.y;
  let b = bs.x + bs.y;
  let pr = x * b;
  let pe = xs.y * bs.y - (((pr - xs.x * bs.x) - xs.y * bs.x) - xs.x * bs.y);
  let t = two_sum(acc.x, pr);
  return vec2<f32>(t.x, acc.y + (t.y + pe));
}
fn add2(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let t = two_sum(a.x, b.x);
  return vec2<f32>(t.x, t.y + (a.y + b.y));
}
fn fin(a: vec2<f32>) -> f32 { return a.x + a.y; }` : `fn add2(a: f32, b: f32) -> f32 { return a + b; }
fn fin(a: f32) -> f32 { return a; }`}
alias A = ${comp ? 'vec2<f32>' : 'f32'};
@compute @workgroup_size(${NC * NS})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = lid % NC;
  let sl = lid / NC;
  let n = wid.x * NC + c;
  let g = wid.y;
  let nn = min(n, COLS - 1u);
  var e: array<A, ${T}>;
  var o: array<A, ${T}>;
  for (var v = 0u; v < T; v++) { e[v] = A(0.0); o[v] = A(0.0); }
  for (var k0 = 0u; k0 < K; k0 += KCH) {
    for (var i = lid; i < T * KCH; i += NC * NS) {
      let v = i / KCH;
      let k = k0 + i % KCH;
      let xi = p.x_off + ((g * T + v) * K + min(k, K - 1u)) * 2u;
      let xv = select(vec2<f32>(0.0), vec2<f32>(X[xi], X[xi + 1u]), k < K);
      xs[i] = ${comp ? 'vec4<f32>(split(xv.x), split(xv.y))' : 'xv'};
    }
    workgroupBarrier();
${comp ? `    for (var j = sl; j < KCH; j += NS) {
      let k = min(k0 + j, K - 1u);
      let b0 = split(ld_B(p.b_off + (k * 2u) * L + nn));
      let b1 = split(ld_B(p.b_off + (k * 2u + 1u) * L + nn));
      for (var v = 0u; v < T; v++) {
        let x = xs[v * KCH + j];
        e[v] = dot2(e[v], x.xy, b0);
        o[v] = dot2(o[v], x.zw, b1);
      }
    }` : `    var pe: array<f32, ${T}>;
    var po: array<f32, ${T}>;
    for (var v = 0u; v < T; v++) { pe[v] = 0.0; po[v] = 0.0; }
    for (var j = sl; j < KCH; j += NS) {
      let k = min(k0 + j, K - 1u);
      let b0 = ld_B(p.b_off + (k * 2u) * L + nn);
      let b1 = ld_B(p.b_off + (k * 2u + 1u) * L + nn);
      for (var v = 0u; v < T; v++) {
        let x = xs[v * KCH + j];
        pe[v] = fma(x.x, b0, pe[v]);
        po[v] = fma(x.y, b1, po[v]);
      }
    }
    for (var v = 0u; v < T; v++) { e[v] += pe[v]; o[v] += po[v]; }`}
    workgroupBarrier();
  }
  if (sl > 0u) {
    for (var v = 0u; v < T; v++) {
      red[((sl - 1u) * NC + c) * 2u * T + v] = e[v];
      red[((sl - 1u) * NC + c) * 2u * T + T + v] = o[v];
    }
  }
  workgroupBarrier();
  if (sl > 0u || n >= COLS) { return; }
  for (var r = 0u; r < NS - 1u; r++) {
    for (var v = 0u; v < T; v++) {
      e[v] = add2(e[v], red[(r * NC + c) * 2u * T + v]);
      o[v] = add2(o[v], red[(r * NC + c) * 2u * T + T + v]);
    }
  }
  let s = Ctr[p.ctr];
  for (var v = 0u; v < T; v++) {
    // Stream frame index s*T + v < lookahead (s < lookahead avoids overflow).
    let masked = s < LOOKAHEAD && s * T + v < LOOKAHEAD;
    let yo = p.y_off + (g * T + v) * L;
    Y[yo + n] = select(fin(add2(e[v], o[v])), 0.0, masked);
${sym ? `    if (n > 0u && n < L / 2u) { Y[yo + L - n] = select(fin(add2(e[v], -o[v])), 0.0, masked); }` : ''}
  }
}
`;
  return buildDispatch(gpu, {
    label: a.label ?? 'istft_synthesis',
    code,
    bindings: ['uniform', 'read', 'read', 'read', 'rw'],
    resources: [params, xb.resource, bb.resource, cb.resource, yb.resource],
    workgroups: [Math.ceil(COLS / NC), G, 1],
  });
}

/** MACs `istftSynthesis` executes per step. */
export function istftSynthesisMacs(groups: number, framesPerStep: number, bins: number, frameLength: number, symmetric: boolean): number {
  return groups * framesPerStep * 2 * bins * (symmetric ? frameLength / 2 + 1 : frameLength);
}

const OlaParams = new ParamStruct('Params', {
  groups: 'u32',
  frames: 'u32',
  hop: 'u32',
  f_off: 'u32',
  t_off: 'u32',
  o_off: 'u32',
});

export async function overlapAddInterleaved(
  gpu: Gpu,
  a: {
    label?: string;
    /** [G, T, 2*hop] */
    frames: Tensor;
    /** [G, hop], updated in place */
    tail: Tensor;
    /** [T*hop, G] */
    out: Tensor;
    groups: number;
    framesPerStep: number;
    hop: number;
  },
): Promise<Dispatch> {
  const op = `overlapAddInterleaved(${a.label ?? ''})`;
  const {groups: G, framesPerStep: T, hop: H} = a;
  for (const t of [a.frames, a.tail, a.out]) checkDtype(t, ['f32'], op, t.label ?? 'tensor');
  check(numel(a.frames.shape) === G * T * 2 * H, op, 'frames size');
  check(numel(a.tail.shape) === G * H, op, 'tail size');
  check(numel(a.out.shape) === G * T * H, op, 'out size');
  check(a.tail.buffer !== a.out.buffer, op, 'tail and out must be different buffers');
  checkNoAlias(op, [a.tail, a.out], [a.frames]);
  const fb = bindView(gpu, a.frames);
  const tb = bindView(gpu, a.tail);
  const ob = bindView(gpu, a.out);
  const params = OlaParams.createBuffer(gpu, {groups: G, frames: T, hop: H, f_off: fb.elemOffset, t_off: tb.elemOffset, o_off: ob.elemOffset});
  const code = `${OlaParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> Fr: array<f32>;
@group(0) @binding(2) var<storage, read_write> Tail: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.groups * p.hop) { return; }
  let g = i / p.hop;
  let j = i % p.hop;
  var carry = Tail[p.t_off + i];
  let L = 2u * p.hop;
  for (var m = 0u; m < p.frames; m++) {
    let fbase = p.f_off + (g * p.frames + m) * L;
    Out[p.o_off + (m * p.hop + j) * p.groups + g] = carry + Fr[fbase + j];
    carry = Fr[fbase + p.hop + j];
  }
  Tail[p.t_off + i] = carry;
}
`;
  return buildDispatch(gpu, {
    label: a.label ?? 'overlap_add',
    code,
    bindings: ['uniform', 'read', 'rw', 'rw'],
    resources: [params, fb.resource, tb.resource, ob.resource],
    workgroups: [Math.ceil((G * H) / 64), 1, 1],
  });
}

const I16Params = new ParamStruct('Params', {n: 'u32', x_off: 'u32', y_off: 'u32', gain: 'f32', scale: 'f32', offset: 'f32'});

export interface Int16Spec {
  gain: number;
  scale: number;
  offset: number;
}

export async function floatToInt16Packed(
  gpu: Gpu,
  a: {label?: string; x: Tensor; out: Tensor; spec: Int16Spec},
): Promise<Dispatch> {
  const op = `floatToInt16Packed(${a.label ?? ''})`;
  const n = numel(a.x.shape);
  check(n % 2 === 0, op, 'even sample count required');
  checkDtype(a.x, ['f32'], op, 'x');
  checkDtype(a.out, ['u32'], op, 'out');
  check(numel(a.out.shape) === n / 2, op, `out must have ${n / 2} u32 words`);
  checkNoAlias(op, [a.out], [a.x]);
  const xb = bindView(gpu, a.x);
  const ob = bindView(gpu, a.out);
  const params = I16Params.createBuffer(gpu, {n: n / 2, x_off: xb.elemOffset, y_off: ob.elemOffset, ...a.spec});
  const code = `${I16Params.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<u32>;
fn q(x: f32) -> u32 {
  let c = clamp(p.gain * x, -1.0, 1.0);
  // round() is round-half-to-even in WGSL.
  return u32(i32(round(p.scale * c + p.offset))) & 0xffffu;
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  Y[p.y_off + i] = q(X[p.x_off + 2u * i]) | (q(X[p.x_off + 2u * i + 1u]) << 16u);
}
`;
  return buildDispatch(gpu, {
    label: a.label ?? 'int16',
    code,
    bindings: ['uniform', 'read', 'rw'],
    resources: [params, xb.resource, ob.resource],
    workgroups: grid1d(gpu, Math.ceil(n / 2 / 256)),
  });
}

/**
 * CPU twin of the golden `float_to_int16` (system._float_samples_to_int16),
 * in float32 arithmetic: round_half_even(scale * clip(gain * x, -1, 1) + offset).
 */
export function floatToInt16(x: ArrayLike<number>, spec: Int16Spec, out = new Int16Array(x.length)): Int16Array {
  const f = Math.fround;
  const gain = f(spec.gain);
  const scale = f(spec.scale);
  const offset = f(spec.offset);
  for (let i = 0; i < x.length; i++) {
    const c = Math.min(1, Math.max(-1, f(gain * f(x[i]))));
    const v = f(f(scale * c) + offset);
    out[i] = roundHalfEven(v);
  }
  return out;
}

function roundHalfEven(v: number): number {
  const r = Math.round(v); // rounds .5 up
  if (Math.abs(v - Math.trunc(v)) === 0.5 && r % 2 !== 0) return r - 1;
  return r;
}
