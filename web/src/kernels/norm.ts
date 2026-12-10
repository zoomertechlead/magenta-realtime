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
 * Normalization, optionally fused with a residual add and a second norm.
 *
 * Semantics (sequence_layers, as used by the model):
 *   rms:   y = x * rsqrt(mean(x^2) + eps) * scale                  (RMSNormalization)
 *   layer: y = (x - mean) * rsqrt(mean((x - mean)^2) + eps) * scale + bias
 *                                                                  (LayerNormalization)
 *   none:  y = x
 * eps defaults to 1e-6 (the sequence_layers default, and what the model's
 * explicit LayerNorms use). `scale` multiplies directly (no 1+scale).
 *
 * The transformer blocks use the "primer_hybrid" policy:
 *   h = h + post_norm(sublayer(pre_norm(h)))
 * `normResidual()` fuses the tail of one sublayer with the head of the next:
 *   residual += norm1(x)            (residual updated in place)
 *   out       = norm2(residual)     (optional; e.g. next sublayer's pre_norm)
 * so a sublayer boundary is one dispatch.
 *
 * One workgroup (256 threads) per row; any D; rows = batch.
 */

import type {Gpu} from '../gpu/device.js';
import {bindView, numel, type Tensor} from '../gpu/buffers.js';
import {ParamStruct} from '../gpu/params.js';
import {grid1d, type Dispatch} from '../gpu/plan.js';
import {buildDispatch, check, checkDtype, checkNoAlias, dummyRwTensor, dummyTensor, wgslLoader} from './common.js';

export type NormKind = 'rms' | 'layer' | 'none';

export interface NormSpec {
  kind: NormKind;
  scale?: Tensor;
  bias?: Tensor;
  eps?: number;
}

const NormParams = new ParamStruct('Params', {
  rows: 'u32',
  dim: 'u32',
  x_off: 'u32',
  x_stride: 'u32',
  r_off: 'u32',
  r_stride: 'u32',
  y_off: 'u32',
  y_stride: 'u32',
  s1_off: 'u32',
  b1_off: 'u32',
  s2_off: 'u32',
  b2_off: 'u32',
  eps1: 'f32',
  eps2: 'f32',
});

export interface NormArgs {
  label?: string;
  x: Tensor;
  /** Output of norm (or of norm2 when `residual` is given). */
  out?: Tensor;
  norm: NormSpec;
  /** If set: residual += norm(x), then out = norm2(residual). */
  residual?: Tensor;
  norm2?: NormSpec;
  dim: number;
  rows?: number;
  /** Row strides (elements). Default dim. */
  xStride?: number;
  outStride?: number;
  residualStride?: number;
}

/** y = norm(x). */
export function norm(gpu: Gpu, a: {label?: string; x: Tensor; out: Tensor; norm: NormSpec; dim: number; rows?: number}) {
  return normResidual(gpu, a);
}

export async function normResidual(gpu: Gpu, a: NormArgs): Promise<Dispatch> {
  const op = `norm(${a.label ?? ''})`;
  const rows = a.rows ?? 1;
  const D = a.dim;
  checkDtype(a.x, ['f32'], op, 'x');
  const hasRes = !!a.residual;
  const hasOut = !!a.out;
  check(hasRes || hasOut, op, 'need out and/or residual');
  check(!hasRes || hasOut === !!a.norm2 || !hasOut, op, 'with residual, out requires norm2');
  if (hasRes && hasOut) check(!!a.norm2, op, 'with residual and out, norm2 is required');
  const xStride = a.xStride ?? D;
  check(numel(a.x.shape) >= (rows - 1) * xStride + D, op, 'x too small');
  const n1 = a.norm;
  const n2 = a.norm2 ?? {kind: 'none' as NormKind};
  for (const [s, what] of [
    [n1.scale, 'scale'],
    [n1.bias, 'bias'],
    [n2.scale, 'scale2'],
    [n2.bias, 'bias2'],
  ] as const) {
    if (s) {
      checkDtype(s, ['f32'], op, what);
      check(numel(s.shape) >= D, op, `${what} smaller than dim`);
    }
  }
  check(n1.kind !== 'none' || (!n1.scale && !n1.bias), op, "kind 'none' takes no scale/bias");
  if (n1.bias) check(n1.kind === 'layer', op, 'bias only for layer norm');
  if (n2.bias) check(n2.kind === 'layer', op, 'bias2 only for layer norm');
  const written = [a.out, a.residual].filter((t): t is Tensor => !!t);
  checkNoAlias(op, written, [a.x, n1.scale, n1.bias, n2.scale, n2.bias].filter((t): t is Tensor => !!t));
  if (a.out && a.residual) check(a.out.buffer !== a.residual.buffer, op, 'out and residual must be different buffers');

  const d = dummyTensor(gpu);
  const xb = bindView(gpu, a.x);
  const rb = bindView(gpu, a.residual ?? dummyRwTensor(gpu, 0));
  const yb = bindView(gpu, a.out ?? dummyRwTensor(gpu, 1));
  const s1 = bindView(gpu, n1.scale ?? d);
  const b1 = bindView(gpu, n1.bias ?? d);
  const s2 = bindView(gpu, n2.scale ?? d);
  const b2 = bindView(gpu, n2.bias ?? d);
  const params = NormParams.createBuffer(gpu, {
    rows,
    dim: D,
    x_off: xb.elemOffset,
    x_stride: xStride,
    r_off: rb.elemOffset,
    r_stride: a.residualStride ?? D,
    y_off: yb.elemOffset,
    y_stride: a.outStride ?? D,
    s1_off: s1.elemOffset,
    b1_off: b1.elemOffset,
    s2_off: s2.elemOffset,
    b2_off: b2.elemOffset,
    eps1: n1.eps ?? 1e-6,
    eps2: n2.eps ?? 1e-6,
  });
  const code = normCode({
    k1: n1.kind,
    sc1: !!n1.scale,
    bi1: !!n1.bias,
    k2: n2.kind,
    sc2: !!n2.scale,
    bi2: !!n2.bias,
    hasRes,
    hasOut,
  });
  return buildDispatch(gpu, {
    label: a.label ?? `norm_${n1.kind}${hasRes ? '_res' : ''}${a.norm2 ? '_' + n2.kind : ''}`,
    code,
    bindings: ['uniform', 'read', 'rw', 'rw', 'read', 'read', 'read', 'read'],
    resources: [params, xb.resource, rb.resource, yb.resource, s1.resource, b1.resource, s2.resource, b2.resource],
    workgroups: grid1d(gpu, rows),
  });
}

interface NormCodeOpts {
  k1: NormKind;
  sc1: boolean;
  bi1: boolean;
  k2: NormKind;
  sc2: boolean;
  bi2: boolean;
  hasRes: boolean;
  hasOut: boolean;
}

function normCode(o: NormCodeOpts): string {
  // Statistics helper: returns (mean, inv_std) for the given kind over values
  // produced by `src(j)` for j in [0, dim).
  const stats = (kind: NormKind, src: (j: string) => string, eps: string) => {
    if (kind === 'none') return 'var mu = 0.0; var inv = 1.0;';
    if (kind === 'rms') {
      return `var acc = 0.0;
    for (var j = lid; j < p.dim; j += 256u) { let v = ${src('j')}; acc += v * v; }
    let ss = wg_sum(acc);
    var mu = 0.0;
    var inv = inverseSqrt(ss / f32(p.dim) + ${eps});`;
    }
    return `var acc = 0.0;
    for (var j = lid; j < p.dim; j += 256u) { acc += ${src('j')}; }
    var mu = wg_sum(acc) / f32(p.dim);
    var acc2 = 0.0;
    for (var j = lid; j < p.dim; j += 256u) { let v = ${src('j')} - mu; acc2 += v * v; }
    var inv = inverseSqrt(wg_sum(acc2) / f32(p.dim) + ${eps});`;
  };
  const apply = (sc: boolean, bi: boolean, v: string, sOff: string, bOff: string, S: string, Bn: string) =>
    `(${v} - mu) * inv${sc ? ` * ${S}[${sOff} + j]` : ''}${bi ? ` + ${Bn}[${bOff} + j]` : ''}`;
  let body: string;
  if (o.hasRes) {
    body = `
    { ${stats(o.k1, (j) => `X[xb + ${j}]`, 'p.eps1')}
      for (var j = lid; j < p.dim; j += 256u) {
        R[rbase + j] = R[rbase + j] + ${apply(o.sc1, o.bi1, `X[xb + j]`, 'p.s1_off', 'p.b1_off', 'S1', 'B1')};
      }
    }
    ${
      o.hasOut
        ? `{ ${stats(o.k2, (j) => `R[rbase + ${j}]`, 'p.eps2')}
      for (var j = lid; j < p.dim; j += 256u) {
        Y[yb + j] = ${apply(o.sc2, o.bi2, `R[rbase + j]`, 'p.s2_off', 'p.b2_off', 'S2', 'B2')};
      }
    }`
        : ''
    }`;
  } else {
    body = `
    { ${stats(o.k1, (j) => `X[xb + ${j}]`, 'p.eps1')}
      for (var j = lid; j < p.dim; j += 256u) {
        Y[yb + j] = ${apply(o.sc1, o.bi1, `X[xb + j]`, 'p.s1_off', 'p.b1_off', 'S1', 'B1')};
      }
    }`;
  }
  return `${NormParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
${wgslLoader('X', 1, 'f32', 1)}
@group(0) @binding(2) var<storage, read_write> R: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<storage, read> S1: array<f32>;
@group(0) @binding(5) var<storage, read> B1: array<f32>;
@group(0) @binding(6) var<storage, read> S2: array<f32>;
@group(0) @binding(7) var<storage, read> B2: array<f32>;
var<workgroup> red: array<f32, 256>;
var<private> lid: u32;
fn wg_sum(v: f32) -> f32 {
  workgroupBarrier();
  red[lid] = v;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { red[lid] += red[lid + s]; }
    workgroupBarrier();
  }
  return red[0];
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
  lid = li;
  let row = wid.x + wid.y * nwg.x;
  // Uniform control flow: no early return before barriers.
  let in_range = row < p.rows;
  let rr = select(0u, row, in_range);
  let xb = p.x_off + rr * p.x_stride;
  let rbase = p.r_off + rr * p.r_stride;
  let yb = p.y_off + rr * p.y_stride;
  if (in_range) {${body}
  }
}
`;
}
