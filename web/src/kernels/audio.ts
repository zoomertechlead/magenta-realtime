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
 * Codec-side helpers: streaming overlap-add (inverse STFT tail), nearest
 * 2-D upsampling (sequence_layers Upsample2D, used by the codec's residual
 * shortcuts), and CPU builders for the inverse-real-DFT basis and the
 * inverse-STFT window.
 *
 * Inverse STFT recipe (frame_length L, frame_step S, fft_length N, bins
 * N/2+1): put each frame's spectrum as a vector [re_0..re_{nb-1},
 * im_0..im_{nb-1}] (copy2d can de-interleave), multiply by `irfftBasis()`
 * with `matvec` (batch = frames x channels; 'oi' layout [L, 2*nb]), then
 * `overlapAdd()` with `inverseStftWindow()`.
 */

import type {Gpu} from '../gpu/device.js';
import {bindView, numel, type Tensor} from '../gpu/buffers.js';
import {ParamStruct} from '../gpu/params.js';
import {grid1d, type Dispatch} from '../gpu/plan.js';
import {buildDispatch, check, checkDtype, checkNoAlias, dummyTensor, type Counter} from './common.js';

const OlaParams = new ParamStruct('Params', {
  channels: 'u32',
  frames: 'u32',
  flen: 'u32',
  fstep: 'u32',
  f_off: 'u32',
  w_off: 'u32',
  o_off: 'u32',
  s_off: 'u32',
  s_idx: 'u32',
});

export interface OverlapAddArgs {
  label?: string;
  /** [channels, frames, frameLength] */
  frames: Tensor;
  /** [frameLength], multiplied into every frame (optional). */
  window?: Tensor;
  /** frames*frameStep samples per channel; planar [C, n] or interleaved [n, C]. */
  out: Tensor;
  /** Carried tail, 2 * channels * (frameLength - frameStep) floats
   * (double-buffered by the parity of `counter`). Zero it to reset. */
  state: Tensor;
  /** Parity source: the step counter (advanced once per step). */
  counter: Counter;
  channels: number;
  numFrames: number;
  frameLength: number;
  frameStep: number;
  interleave?: boolean;
}

/**
 * Streaming overlap-add. Per step, for each channel and i in
 * [0, frames*S + L - S):
 *   acc[i] = carried[i] (i < L-S) + sum_f window[i - f*S] * frame_f[i - f*S]
 * The first frames*S samples are output; the rest becomes the carry. The
 * carry is double-buffered (read half = counter & 1) so the update is a
 * single race-free dispatch; the plan must advance the counter each step.
 */
export async function overlapAdd(gpu: Gpu, a: OverlapAddArgs): Promise<Dispatch> {
  const op = `overlapAdd(${a.label ?? ''})`;
  const {channels: C, numFrames: F, frameLength: L, frameStep: S} = a;
  check(S > 0 && S <= L, op, 'need 0 < frameStep <= frameLength');
  check(F >= 1 && C >= 1, op, 'need numFrames >= 1 and channels >= 1');
  for (const t of [a.frames, a.out, a.state]) checkDtype(t, ['f32'], op, t.label ?? 'tensor');
  check(numel(a.frames.shape) >= C * F * L, op, 'frames too small');
  check(numel(a.out.shape) >= C * F * S, op, 'out too small');
  check(numel(a.state.shape) >= 2 * C * (L - S), op, `state must hold 2*C*(L-S) = ${2 * C * (L - S)} floats`);
  if (a.window) check(numel(a.window.shape) >= L, op, 'window too small');
  check(a.out.buffer !== a.state.buffer, op, 'out and state must be different buffers');
  checkNoAlias(op, [a.out, a.state], [a.frames, ...(a.window ? [a.window] : [])]);
  const fb = bindView(gpu, a.frames);
  const wb = bindView(gpu, a.window ?? dummyTensor(gpu));
  const ob = bindView(gpu, a.out);
  const sb = bindView(gpu, a.state);
  const cb = bindView(gpu, a.counter.state);
  const params = OlaParams.createBuffer(gpu, {
    channels: C,
    frames: F,
    flen: L,
    fstep: S,
    f_off: fb.elemOffset,
    w_off: wb.elemOffset,
    o_off: ob.elemOffset,
    s_off: sb.elemOffset,
    s_idx: cb.elemOffset + a.counter.index,
  });
  const span = F * S + L - S;
  const code = `${OlaParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> Fr: array<f32>;
@group(0) @binding(2) var<storage, read> Win: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;
@group(0) @binding(4) var<storage, read_write> St: array<f32>;
@group(0) @binding(5) var<storage, read> Ctr: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let g = gid.x + gid.y * nwg.x * 256u;
  let span = p.frames * p.fstep + p.flen - p.fstep;
  if (g >= span * p.channels) { return; }
  let c = g / span;
  let i = g % span;
  let tail = p.flen - p.fstep;
  let parity = Ctr[p.s_idx] & 1u;
  let s_in = p.s_off + parity * p.channels * tail + c * tail;
  let s_out = p.s_off + (1u - parity) * p.channels * tail + c * tail;
  var acc = 0.0;
  if (i < tail) { acc = St[s_in + i]; }
  // Frames f with 0 <= i - f*S < L.
  let f_hi = min(i / p.fstep, p.frames - 1u);
  var f_lo = 0u;
  if (i + 1u > p.flen) { f_lo = (i + 1u - p.flen + p.fstep - 1u) / p.fstep; }
  for (var f = f_lo; f <= f_hi; f++) {
    let j = i - f * p.fstep;
    let x = Fr[p.f_off + (c * p.frames + f) * p.flen + j];
    acc += ${a.window ? 'x * Win[p.w_off + j]' : 'x'};
  }
  let n = p.frames * p.fstep;
  if (i < n) {
    ${a.interleave ? 'Out[p.o_off + i * p.channels + c] = acc;' : 'Out[p.o_off + c * n + i] = acc;'}
  } else {
    St[s_out + (i - n)] = acc;
  }
}
`;
  return buildDispatch(gpu, {
    label: a.label ?? 'overlap_add',
    code,
    bindings: ['uniform', 'read', 'read', 'rw', 'rw', 'read'],
    resources: [params, fb.resource, wb.resource, ob.resource, sb.resource, cb.resource],
    workgroups: grid1d(gpu, Math.ceil((span * C) / 256)),
  });
}

const UpParams = new ParamStruct('Params', {
  h: 'u32',
  w: 'u32',
  c: 'u32',
  rh: 'u32',
  rw: 'u32',
  x_off: 'u32',
  y_off: 'u32',
});

/**
 * Nearest-neighbour upsampling of [H, W, C] by (rh, rw) -> [H*rh, W*rw, C]
 * (sequence_layers Upsample2D). `accumulate` adds into `out` (fusing the
 * residual-shortcut add).
 */
export async function upsample2d(
  gpu: Gpu,
  a: {label?: string; x: Tensor; out: Tensor; shape: [number, number, number]; rate: [number, number]; accumulate?: boolean},
): Promise<Dispatch> {
  const op = `upsample2d(${a.label ?? ''})`;
  const [H, W, C] = a.shape;
  const [rh, rw] = a.rate;
  check(numel(a.x.shape) >= H * W * C, op, 'x too small');
  check(numel(a.out.shape) >= H * rh * W * rw * C, op, 'out too small');
  checkNoAlias(op, [a.out], [a.x]);
  const xb = bindView(gpu, a.x);
  const yb = bindView(gpu, a.out);
  const params = UpParams.createBuffer(gpu, {h: H, w: W, c: C, rh, rw, x_off: xb.elemOffset, y_off: yb.elemOffset});
  const n = H * rh * W * rw * C;
  const code = `${UpParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let g = gid.x + gid.y * nwg.x * 256u;
  let wo = p.w * p.rw;
  if (g >= p.h * p.rh * wo * p.c) { return; }
  let ch = g % p.c;
  let pix = g / p.c;
  let ox = pix % wo;
  let oy = pix / wo;
  let v = X[p.x_off + ((oy / p.rh) * p.w + ox / p.rw) * p.c + ch];
  ${a.accumulate ? 'Y[p.y_off + g] = Y[p.y_off + g] + v;' : 'Y[p.y_off + g] = v;'}
}
`;
  return buildDispatch(gpu, {
    label: a.label ?? 'upsample2d',
    code,
    bindings: ['uniform', 'read', 'rw'],
    resources: [params, xb.resource, yb.resource],
    workgroups: grid1d(gpu, Math.ceil(n / 256)),
  });
}

/** Periodic Hann window (sequence_layers / tf.signal hann_window default). */
export function hannWindow(length: number, periodic = true): Float32Array {
  const w = new Float32Array(length);
  const denom = periodic ? length : length - 1;
  for (let i = 0; i < length; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / denom);
  return w;
}

/** sequence_layers `inverse_stft_window_fn(frame_step, hann_window)(L)`. */
export function inverseStftWindow(frameLength: number, frameStep: number): Float32Array {
  const fw = hannWindow(frameLength);
  // denom[j] = sum over overlapping frames of window^2 (Griffin-Lim eq. 7).
  const denom = new Float64Array(frameStep);
  for (let i = 0; i < frameLength; i++) denom[i % frameStep] += fw[i] * fw[i];
  const out = new Float32Array(frameLength);
  for (let i = 0; i < frameLength; i++) {
    const d = denom[i % frameStep];
    out[i] = d === 0 ? 0 : fw[i] / d;
  }
  return out;
}

/**
 * Real inverse DFT as a matrix, 'oi' layout [frameLength, 2*nb] for input
 * vectors [re_0..re_{nb-1}, im_0..im_{nb-1}] (nb = fftLength/2 + 1), matching
 * numpy/jnp.fft.irfft(n=fftLength) truncated (or zero-padded) to frameLength
 * (sequence_layers fft_padding='right'). Imaginary parts of DC and Nyquist
 * are ignored, as irfft does.
 */
export function irfftBasis(fftLength: number, frameLength = fftLength): Float32Array {
  const nb = Math.floor(fftLength / 2) + 1;
  const m = new Float32Array(frameLength * 2 * nb);
  for (let t = 0; t < Math.min(frameLength, fftLength); t++) {
    for (let k = 0; k < nb; k++) {
      const isEdge = k === 0 || (fftLength % 2 === 0 && k === nb - 1);
      const wgt = (isEdge ? 1 : 2) / fftLength;
      const ang = (2 * Math.PI * k * t) / fftLength;
      m[t * 2 * nb + k] = wgt * Math.cos(ang);
      m[t * 2 * nb + nb + k] = isEdge ? 0 : -wgt * Math.sin(ang);
    }
  }
  return m;
}
