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
 * General 2-D convolution with XLA `conv_general_dilated` semantics for
 * batch 1, NHWC input / HWIO kernel / NHWC output — i.e. [T, F, C] tensors
 * (time, frequency, channels) and kernels [KT, KF, Cin, Cout] exactly as
 * stored in the checkpoint.
 *
 *   xd = x dilated by lhsDilation (zeros between samples)
 *   y[t, f, co] = bias[co] + sum_{kt, kf, ci}
 *        act_in(xd[t*sT + kt*rT - padT0, f*sF + kf*rF - padF0, ci]) * w[kt, kf, ci, co]
 *   out-of-range xd positions are zero (padding), act_in(0) is never applied
 *   (only real samples are activated, which equals activating before padding
 *   for every activation with act(0) = 0: elu, relu, gelu, silu, tanh).
 *   Then y = act_out(y), and y += out if accumulate.
 *   T_out = floor((lhsT*(T-1) + 1 + padT0 + padT1 - (rT*(KT-1) + 1)) / sT) + 1
 *
 * This single kernel covers sequence_layers' streaming layers:
 *  - Conv2D (step mode): time is 'valid' over [history ++ new frames]
 *    (keep the last (KT-1)*rT input frames in a state buffer, e.g. with
 *    copy2d), frequency padding explicit as computed by spectrostream.py
 *    `conv2d()`: pad = max((KF-1)*rF + 1 - sF, 0), split (pad//2, pad-pad//2).
 *  - Conv2DTranspose: sequence_layers implements it as conv_general_dilated
 *    with lhs_dilation = strides and the *unflipped* kernel, so use
 *    lhsDilation = strides and explicit paddings from
 *    `transposeConvPadding()` (a port of `transpose_conv_explicit_padding`).
 *    In step mode the time padding is 'valid'; the first sT*T output rows
 *    are final after adding the carried overlap from the previous step, the
 *    remaining rows are carried to the next step, and the bias is added
 *    *after* the overlap-add (see Conv2DTranspose.step). Typical wiring:
 *    conv (no bias) into a scratch [rows, F, C] buffer, then elementwise /
 *    copy2d to add the carry + bias and to save the new tail.
 *  - pre-activated convs (ELU then conv): `inputActivation: 'elu'`.
 *  - 1x1 convs (`conv1x1_*`) are also just this kernel (or matvec at T=1).
 *
 * Kernel weights may be f32 or f16. Each thread computes 4 consecutive output
 * channels of one output pixel when Cout % 4 == 0 (vec4 weight loads),
 * otherwise 1. Correctness-first implementation; tiling/shared-memory
 * variants can replace it behind the same wrapper.
 */

import type {Gpu} from '../gpu/device.js';
import {bindView, numel, type Tensor} from '../gpu/buffers.js';
import {ParamStruct} from '../gpu/params.js';
import {grid1d, type Dispatch} from '../gpu/plan.js';
import {
  WGSL_COMMON,
  actExpr,
  buildDispatch,
  check,
  checkDtype,
  checkNoAlias,
  dummyTensor,
  wgslLoader,
  type Activation,
} from './common.js';

const ConvParams = new ParamStruct('Params', {
  h: 'u32',
  w: 'u32',
  cin: 'u32',
  ho: 'u32',
  wo: 'u32',
  cout: 'u32',
  kh: 'u32',
  kw: 'u32',
  sh: 'u32',
  sw: 'u32',
  pt: 'i32',
  pl: 'i32',
  dh: 'u32',
  dw: 'u32',
  rh: 'u32',
  rw: 'u32',
  x_off: 'u32',
  w_off: 'u32',
  b_off: 'u32',
  y_off: 'u32',
});

export interface Conv2dArgs {
  label?: string;
  /** [T, F, Cin] */
  x: Tensor;
  /** [KT, KF, Cin, Cout] */
  weight: Tensor;
  bias?: Tensor;
  /** [T_out, F_out, Cout] */
  out: Tensor;
  /** Input dims (default from x.shape). */
  inputShape?: [number, number, number];
  strides?: [number, number];
  /** [[padT0, padT1], [padF0, padF1]] */
  padding?: [[number, number], [number, number]];
  lhsDilation?: [number, number];
  rhsDilation?: [number, number];
  inputActivation?: Activation;
  activation?: Activation;
  accumulate?: boolean;
}

export function convOutputSize(
  inSize: number,
  k: number,
  stride: number,
  pad: [number, number],
  lhsDil = 1,
  rhsDil = 1,
): number {
  const xd = lhsDil * (inSize - 1) + 1;
  const kd = rhsDil * (k - 1) + 1;
  return Math.floor((xd + pad[0] + pad[1] - kd) / stride) + 1;
}

/** sequence_layers `transpose_conv_explicit_padding` (valid/causal/same). */
export function transposeConvPadding(
  kernel: number,
  stride: number,
  dilation: number,
  mode: 'valid' | 'causal' | 'same',
): [number, number] {
  const ek = (kernel - 1) * dilation + 1;
  let amount: number;
  let left: number;
  switch (mode) {
    case 'valid':
      amount = ek + stride - 2 + Math.max(ek - stride, 0);
      left = ek - 1;
      break;
    case 'causal':
      amount = ek + stride - 2;
      left = ek - 1;
      break;
    case 'same':
      amount = ek + stride - 2;
      left = stride > ek - 1 ? ek - 1 : Math.ceil(amount / 2);
      break;
  }
  return [left, amount - left];
}

export function convShapes(a: Conv2dArgs) {
  const [H, W, Cin] = a.inputShape ?? (a.x.shape as [number, number, number]);
  const [KH, KW, KCin, Cout] = a.weight.shape;
  const [sh, sw] = a.strides ?? [1, 1];
  const pad = a.padding ?? [
    [0, 0],
    [0, 0],
  ];
  const [dh, dw] = a.lhsDilation ?? [1, 1];
  const [rh, rw] = a.rhsDilation ?? [1, 1];
  const Ho = convOutputSize(H, KH, sh, pad[0], dh, rh);
  const Wo = convOutputSize(W, KW, sw, pad[1], dw, rw);
  return {H, W, Cin, KH, KW, KCin, Cout, sh, sw, pad, dh, dw, rh, rw, Ho, Wo};
}

export async function conv2d(gpu: Gpu, a: Conv2dArgs): Promise<Dispatch> {
  const op = `conv2d(${a.label ?? a.weight.label ?? ''})`;
  checkDtype(a.x, ['f32'], op, 'x');
  checkDtype(a.out, ['f32'], op, 'out');
  checkDtype(a.weight, ['f32', 'f16'], op, 'weight');
  check(a.weight.shape.length === 4, op, 'weight must be [KT, KF, Cin, Cout]');
  const s = convShapes(a);
  check(s.KCin === s.Cin, op, `Cin mismatch: x has ${s.Cin}, weight ${s.KCin}`);
  check(s.Ho > 0 && s.Wo > 0, op, `empty output (${s.Ho}x${s.Wo})`);
  check(numel(a.x.shape) >= s.H * s.W * s.Cin, op, 'x too small');
  check(numel(a.out.shape) >= s.Ho * s.Wo * s.Cout, op, `out too small: need [${s.Ho}, ${s.Wo}, ${s.Cout}]`);
  if (a.bias) check(numel(a.bias.shape) >= s.Cout, op, 'bias too small');
  checkNoAlias(op, [a.out], [a.x, a.weight, ...(a.bias ? [a.bias] : [])]);
  const xb = bindView(gpu, a.x);
  const wb = bindView(gpu, a.weight);
  const bb = bindView(gpu, a.bias ?? dummyTensor(gpu));
  const yb = bindView(gpu, a.out);
  const V: 1 | 4 = s.Cout % 4 === 0 && wb.elemOffset % 4 === 0 ? 4 : 1;
  const params = ConvParams.createBuffer(gpu, {
    h: s.H,
    w: s.W,
    cin: s.Cin,
    ho: s.Ho,
    wo: s.Wo,
    cout: s.Cout,
    kh: s.KH,
    kw: s.KW,
    sh: s.sh,
    sw: s.sw,
    pt: s.pad[0][0],
    pl: s.pad[1][0],
    dh: s.dh,
    dw: s.dw,
    rh: s.rh,
    rw: s.rw,
    x_off: xb.elemOffset,
    w_off: wb.elemOffset,
    b_off: bb.elemOffset,
    y_off: yb.elemOffset,
  });
  const inAct = a.inputActivation ?? 'none';
  const outAct = a.activation ?? 'none';
  const T = V === 4 ? 'vec4<f32>' : 'f32';
  const ldw = V === 4 ? 'ld4_Wt' : 'ld_Wt';
  const groups = s.Cout / V;
  const total = s.Ho * s.Wo * groups;
  const code = `${ConvParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
${wgslLoader('X', 1, 'f32', 1)}
${wgslLoader('Wt', 2, a.weight.dtype, V)}
@group(0) @binding(3) var<storage, read> Bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
${WGSL_COMMON}
const V: u32 = ${V}u;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let g = gid.x + gid.y * nwg.x * 64u;
  let groups = p.cout / V;
  if (g >= p.ho * p.wo * groups) { return; }
  let cg = g % groups;
  let pix = g / groups;
  let ow = pix % p.wo;
  let oh = pix / p.wo;
  let co = cg * V;
  var acc: ${T} = ${T}(0.0);
  for (var kh = 0u; kh < p.kh; kh++) {
    // Position in the lhs-dilated, padded input.
    let yd = i32(oh * p.sh + kh * p.rh) - p.pt;
    if (yd < 0 || (u32(yd) % p.dh) != 0u) { continue; }
    let iy = u32(yd) / p.dh;
    if (iy >= p.h) { continue; }
    for (var kw = 0u; kw < p.kw; kw++) {
      let xd = i32(ow * p.sw + kw * p.rw) - p.pl;
      if (xd < 0 || (u32(xd) % p.dw) != 0u) { continue; }
      let ix = u32(xd) / p.dw;
      if (ix >= p.w) { continue; }
      let xbase = p.x_off + (iy * p.w + ix) * p.cin;
      let wbase = p.w_off + (kh * p.kw + kw) * p.cin * p.cout + co;
      for (var ci = 0u; ci < p.cin; ci++) {
        let xv = X[xbase + ci];
        let xa = ${actExpr(inAct, 'xv')};
        acc += xa * ${ldw}(wbase + ci * p.cout);
      }
    }
  }
  let ybase = p.y_off + pix * p.cout + co;
  ${
    V === 4
      ? `for (var j = 0u; j < 4u; j++) {
    var v = acc[j]${a.bias ? ' + Bias[p.b_off + co + j]' : ''};
    v = ${actExpr(outAct, 'v')};
    ${a.accumulate ? 'Y[ybase + j] = Y[ybase + j] + v;' : 'Y[ybase + j] = v;'}
  }`
      : `var v = acc${a.bias ? ' + Bias[p.b_off + co]' : ''};
  v = ${actExpr(outAct, 'v')};
  ${a.accumulate ? 'Y[ybase] = Y[ybase] + v;' : 'Y[ybase] = v;'}`
  }
}
`;
  return buildDispatch(gpu, {
    label: a.label ?? 'conv2d',
    code,
    bindings: ['uniform', 'read', 'read', 'read', 'rw'],
    resources: [params, xb.resource, wb.resource, bb.resource, yb.resource],
    workgroups: grid1d(gpu, Math.ceil(total / 64)),
  });
}
