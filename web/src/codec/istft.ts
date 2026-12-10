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
  k: 'u32',
  n: 'u32',
  frames_per_step: 'u32',
  lookahead: 'u32',
  x_off: 'u32',
  b_off: 'u32',
  y_off: 'u32',
  ctr: 'u32',
});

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
  },
): Promise<Dispatch> {
  const op = `istftSynthesis(${a.label ?? ''})`;
  const [bins, two, L] = a.basis.shape;
  check(two === 2, op, 'basis must be [bins, 2, L]');
  const V = a.groups * a.framesPerStep;
  check(V >= 1 && V <= 16, op, 'G*T must be 1..16');
  const K = 2 * bins;
  checkDtype(a.spec, ['f32'], op, 'spec');
  checkDtype(a.frames, ['f32'], op, 'frames');
  checkDtype(a.basis, ['f32', 'f16'], op, 'basis');
  check(numel(a.spec.shape) === V * K, op, `spec must have ${V * K} elements`);
  check(numel(a.frames.shape) === V * L, op, `frames must have ${V * L} elements`);
  checkNoAlias(op, [a.frames], [a.spec, a.basis]);
  const xb = bindView(gpu, a.spec);
  const bb = bindView(gpu, a.basis);
  const yb = bindView(gpu, a.frames);
  const cb = bindView(gpu, a.counter.state);
  const params = SynthParams.createBuffer(gpu, {
    k: K, n: L, frames_per_step: a.framesPerStep, lookahead: a.lookahead,
    x_off: xb.elemOffset, b_off: bb.elemOffset, y_off: yb.elemOffset, ctr: cb.elemOffset + a.counter.index,
  });
  const KCH = 64;
  const code = `${SynthParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
${wgslLoader('B', 2, a.basis.dtype as 'f32', 1)}
@group(0) @binding(3) var<storage, read> Ctr: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
const V: u32 = ${V}u;
const KCH: u32 = ${KCH}u;
var<workgroup> xs: array<f32, ${V * KCH}>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n = wid.x * 64u + lid;
  var acc: array<f32, ${V}>;
  for (var k0 = 0u; k0 < p.k; k0 += KCH) {
    for (var e = lid; e < V * KCH; e += 64u) {
      let v = e / KCH;
      let k = k0 + e % KCH;
      xs[e] = select(0.0, X[p.x_off + v * p.k + k], k < p.k);
    }
    workgroupBarrier();
    if (n < p.n) {
      let kn = min(KCH, p.k - k0);
      for (var k = 0u; k < kn; k++) {
        let b = ld_B(p.b_off + (k0 + k) * p.n + n);
        for (var v = 0u; v < V; v++) { acc[v] = fma(xs[v * KCH + k], b, acc[v]); }
      }
    }
    workgroupBarrier();
  }
  if (n >= p.n) { return; }
  let s = Ctr[p.ctr];
  for (var v = 0u; v < V; v++) {
    let t = v % p.frames_per_step;
    // Stream frame index s*T + t < lookahead (s < lookahead avoids overflow).
    let masked = s < p.lookahead && s * p.frames_per_step + t < p.lookahead;
    Y[p.y_off + v * p.n + n] = select(acc[v], 0.0, masked);
  }
}
`;
  return buildDispatch(gpu, {
    label: a.label ?? 'istft_synthesis',
    code,
    bindings: ['uniform', 'read', 'read', 'read', 'rw'],
    resources: [params, xb.resource, bb.resource, cb.resource, yb.resource],
    workgroups: [Math.ceil(L / 64), 1, 1],
  });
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
