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
 * Dense layer for a small batch of vectors: the hot kernel.
 *
 *   y[b, n] = act( sum_k W(n, k) * x[b, k] + bias[n] )   (+ y[b, n] if accumulate)
 *
 * Two weight layouts:
 *  - 'oi' : W stored [N][K] (row n = output n). Expected best on GPUs. A workgroup of 256
 *    threads computes 256/TPR output rows; the TPR threads of a row read
 *    consecutive vec4s of that row (coalesced, each weight read exactly once),
 *    and reduce through workgroup memory. For [4096 x 1024] this is 512
 *    workgroups (TPR=32): enough parallelism for large GPUs and pure streaming
 *    reads, which is what a bandwidth-bound GEMV wants.
 *  - 'io' : W stored [K][N] (JAX `Dense` kernel / einsum 'd,dnh' layout, as
 *    exported). A workgroup covers 64 outputs (16 x vec4 columns) with the K
 *    reduction split over 16 thread rows. Works without a transpose at load
 *    time but has 4-16x fewer workgroups.
 *  Which is faster is hardware-dependent and NOT yet measured on a real GPU:
 *  on the SwiftShader software adapter 'io' is 2-3x faster (its workgroup
 *  barriers are expensive). Run `npm run bench` on the target hardware and
 *  pick per shape; the bundle loader's `transpose` option produces 'oi'.
 *  Note `output_projection` kernels in the checkpoint ([d, n, h], contracted
 *  over n,h) are already 'oi'; q/k/v projections ([d, n, h], contracted over
 *  d) and Dense kernels ([in, out]) are 'io'.
 *
 * Weights may be f32 or f16 (packed pairs, decoded with unpack2x16float).
 * Vectorized (vec4) loads are used when K (oi) / N (io), the row stride and
 * all offsets are multiples of 4; otherwise a scalar variant is generated.
 *
 * Batch: up to 8 vectors share each weight read (x/y rows at xStride/yStride).
 *
 * `outRange` selects a contiguous range of outputs (e.g. the 1024 logits of
 * the current RVQ level out of 12294) without copying weights.
 *
 * `yRing` writes the output into slot ((counter + staticPos) % capacity) of a
 * ring buffer (each slot `slotStride` elements), read from GPU state at run
 * time: lets K/V projections append to a KV cache with no extra dispatch.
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
  type Counter,
} from './common.js';

export const MatvecParams = new ParamStruct('Params', {
  rows: 'u32', // N (outputs)
  cols: 'u32', // K (inputs)
  ldw: 'u32', // weight row stride (elements)
  w_off: 'u32',
  x_off: 'u32',
  x_stride: 'u32',
  y_off: 'u32',
  y_stride: 'u32',
  b_off: 'u32',
  ring_cap: 'u32',
  ring_stride: 'u32',
  ring_pos: 'u32',
  ring_idx: 'u32',
});

export interface MatvecArgs {
  label?: string;
  weight: Tensor;
  layout: 'oi' | 'io';
  x: Tensor;
  y: Tensor;
  bias?: Tensor;
  activation?: Activation;
  accumulate?: boolean;
  /** Number of input vectors (1..8). Default 1. */
  batch?: number;
  /** Element stride between batch rows of x (default K) and y (default N). */
  xStride?: number;
  yStride?: number;
  /** Inputs K and total outputs. Default: from weight shape (oi: [N, ...K],
   * io: [K, ...N]; trailing dims flattened). */
  cols?: number;
  /** Use only outputs [start, start+count). Bias is indexed the same way. */
  outRange?: {start: number; count: number};
  /** Write into a ring slot chosen on the GPU (see file comment). */
  yRing?: {counter: Counter; capacity: number; slotStride: number; staticPos?: number};
  /** Threads per output row for 'oi' (power of 2, 4..256). Default auto. */
  threadsPerRow?: number;
}

const MAX_BATCH = 8;

export async function matvec(gpu: Gpu, a: MatvecArgs): Promise<Dispatch> {
  const op = `matvec(${a.label ?? a.weight.label ?? ''})`;
  const W = a.weight;
  checkDtype(W, ['f32', 'f16'], op, 'weight');
  checkDtype(a.x, ['f32'], op, 'x');
  checkDtype(a.y, ['f32'], op, 'y');
  const B = a.batch ?? 1;
  check(B >= 1 && B <= MAX_BATCH, op, `batch must be 1..${MAX_BATCH}`);
  const total = numel(W.shape);
  let K: number;
  let Nfull: number;
  if (a.cols !== undefined) {
    K = a.cols;
    Nfull = total / K;
  } else if (a.layout === 'oi') {
    Nfull = W.shape[0];
    K = total / Nfull;
  } else {
    K = W.shape[0];
    Nfull = total / K;
  }
  check(Number.isInteger(Nfull) && Number.isInteger(K) && K > 0, op, `cannot split weight ${W.shape} into K=${K}`);
  const start = a.outRange?.start ?? 0;
  const N = a.outRange?.count ?? Nfull;
  check(start >= 0 && start + N <= Nfull && N > 0, op, `outRange out of bounds (N=${Nfull})`);
  const ldw = a.layout === 'oi' ? K : Nfull;
  const xStride = a.xStride ?? K;
  const yStride = a.yStride ?? N;
  check(numel(a.x.shape) >= (B - 1) * xStride + K, op, `x too small for batch ${B} x K=${K}`);
  if (!a.yRing) check(numel(a.y.shape) >= (B - 1) * yStride + N, op, `y ${a.y.shape} too small for batch ${B} x N=${N}`);
  if (a.bias) {
    checkDtype(a.bias, ['f32'], op, 'bias');
    check(numel(a.bias.shape) >= start + N, op, 'bias too small');
  }
  checkNoAlias(op, [a.y], [W, a.x, ...(a.bias ? [a.bias] : [])]);

  const wb = bindView(gpu, W);
  const xb = bindView(gpu, a.x);
  const yb = bindView(gpu, a.y);
  const bias = a.bias ?? dummyTensor(gpu);
  const bb = bindView(gpu, bias);
  const ring = a.yRing;
  const stateT = ring ? ring.counter.state : dummyTensor(gpu);
  const sb = bindView(gpu, stateT);
  if (ring) {
    check(ring.counter.state.dtype === 'u32', op, 'counter state must be u32');
    check(numel(a.y.shape) >= ring.capacity * ring.slotStride, op, 'y smaller than ring capacity * slotStride');
  }

  const wOff = wb.elemOffset + (a.layout === 'oi' ? start * ldw : start);
  // Vectorize when everything the inner loop strides over is 4-aligned.
  const vecDimOk = a.layout === 'oi' ? K % 4 === 0 : N % 4 === 0;
  const vec: 1 | 4 =
    vecDimOk && ldw % 4 === 0 && wOff % 4 === 0 && (a.layout === 'io' || (xb.elemOffset % 4 === 0 && xStride % 4 === 0))
      ? 4
      : 1;
  const act = a.activation ?? 'none';
  const params = MatvecParams.createBuffer(gpu, {
    rows: N,
    cols: K,
    ldw,
    w_off: wOff,
    x_off: xb.elemOffset,
    x_stride: xStride,
    y_off: yb.elemOffset,
    y_stride: yStride,
    b_off: bb.elemOffset + start,
    ring_cap: ring?.capacity ?? 1,
    ring_stride: ring?.slotStride ?? 0,
    ring_pos: ring?.staticPos ?? 0,
    ring_idx: ring ? sb.elemOffset + ring.counter.index : 0,
  }, `${op}.params`);

  const common = {
    B,
    vec,
    wdtype: W.dtype,
    act,
    hasBias: !!a.bias,
    accumulate: !!a.accumulate,
    ring: !!ring,
  };
  let code: string;
  let workgroups: [number, number, number];
  if (a.layout === 'oi') {
    let tpr = a.threadsPerRow ?? defaultTpr(K / vec);
    check((tpr & (tpr - 1)) === 0 && tpr >= 1 && tpr <= 256, op, 'threadsPerRow must be a power of 2 <= 256');
    code = matvecOiCode({...common, tpr});
    workgroups = grid1d(gpu, Math.ceil(N / (256 / tpr)));
  } else {
    code = matvecIoCode(common);
    workgroups = grid1d(gpu, Math.ceil(N / (16 * vec)));
  }
  return buildDispatch(gpu, {
    label: a.label ?? `matvec_${a.layout}`,
    code,
    bindings: ['uniform', 'read', 'read', 'read', 'rw', 'read'],
    resources: [params, wb.resource, xb.resource, bb.resource, yb.resource, sb.resource],
    workgroups,
  });
}

function defaultTpr(k4: number): number {
  if (k4 >= 128) return 32;
  if (k4 >= 32) return 16;
  if (k4 >= 8) return 8;
  return 4;
}

interface CodeOpts {
  B: number;
  vec: 1 | 4;
  wdtype: 'f32' | 'f16' | 'i32' | 'u32';
  act: Activation;
  hasBias: boolean;
  accumulate: boolean;
  ring: boolean;
}

function header(o: CodeOpts, xVec: 1 | 4): string {
  return `${MatvecParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
${wgslLoader('W', 1, o.wdtype as 'f32', o.vec)}
${wgslLoader('X', 2, 'f32', xVec)}
@group(0) @binding(3) var<storage, read> Bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<storage, read> State: array<u32>;
${WGSL_COMMON}
const B: u32 = ${o.B}u;
fn y_base() -> u32 {
  ${o.ring ? 'return p.y_off + ((State[p.ring_idx] + p.ring_pos) % p.ring_cap) * p.ring_stride;' : 'return p.y_off;'}
}
fn finish(b: u32, n: u32, s: f32, ybase: u32) {
  var v = s${o.hasBias ? ' + Bias[p.b_off + n]' : ''};
  v = ${actExpr(o.act, 'v')};
  let yi = ybase + b * p.y_stride + n;
  ${o.accumulate ? 'Y[yi] = Y[yi] + v;' : 'Y[yi] = v;'}
}
`;
}

function matvecOiCode(o: CodeOpts & {tpr: number}): string {
  const V = o.vec;
  const rpw = 256 / o.tpr;
  const ld = V === 4 ? 'ld4_' : 'ld_';
  const dot = V === 4 ? (w: string, x: string) => `dot(${w}, ${x})` : (w: string, x: string) => `${w} * ${x}`;
  return `${header(o, V)}
const TPR: u32 = ${o.tpr}u;
const RPW: u32 = ${rpw}u;
var<workgroup> red: array<f32, ${256 * o.B}>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
  let wg = wid.x + wid.y * nwg.x;
  let r = lid / TPR;
  let t = lid % TPR;
  let row = wg * RPW + r;
  var acc: array<f32, ${o.B}>;
  if (row < p.rows) {
    let wbase = p.w_off + row * p.ldw;
    for (var k = t * ${V}u; k < p.cols; k += TPR * ${V}u) {
      let w = ${ld}W(wbase + k);
      for (var b = 0u; b < B; b++) {
        acc[b] += ${dot('w', `${ld}X(p.x_off + b * p.x_stride + k)`)};
      }
    }
  }
  for (var b = 0u; b < B; b++) { red[b * 256u + lid] = acc[b]; }
  workgroupBarrier();
  for (var s = TPR / 2u; s > 0u; s >>= 1u) {
    if (t < s) {
      for (var b = 0u; b < B; b++) { red[b * 256u + lid] += red[b * 256u + lid + s]; }
    }
    workgroupBarrier();
  }
  if (t == 0u && row < p.rows) {
    let yb = y_base();
    for (var b = 0u; b < B; b++) { finish(b, row, red[b * 256u + lid], yb); }
  }
}
`;
}

function matvecIoCode(o: CodeOpts): string {
  const V = o.vec;
  // 16 column groups (each V outputs) x 16 K-slices.
  const ld = V === 4 ? 'ld4_' : 'ld_';
  const T = V === 4 ? 'vec4<f32>' : 'f32';
  const zero = V === 4 ? 'vec4<f32>(0.0)' : '0.0';
  return `${header(o, 1)}
const CG: u32 = 16u;
const KS: u32 = 16u;
var<workgroup> red: array<${T}, ${256 * o.B}>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
  let wg = wid.x + wid.y * nwg.x;
  let cg = lid % CG;
  let ks = lid / CG;
  let n0 = (wg * CG + cg) * ${V}u;
  var acc: array<${T}, ${o.B}>;
  for (var b = 0u; b < B; b++) { acc[b] = ${zero}; }
  if (n0 < p.rows) {
    for (var k = ks; k < p.cols; k += KS) {
      let w = ${ld}W(p.w_off + k * p.ldw + n0);
      for (var b = 0u; b < B; b++) {
        acc[b] += w * ld_X(p.x_off + b * p.x_stride + k);
      }
    }
  }
  for (var b = 0u; b < B; b++) { red[b * 256u + lid] = acc[b]; }
  workgroupBarrier();
  for (var s = KS / 2u; s > 0u; s >>= 1u) {
    if (ks < s) {
      for (var b = 0u; b < B; b++) { red[b * 256u + lid] += red[b * 256u + lid + s * CG]; }
    }
    workgroupBarrier();
  }
  if (ks == 0u && n0 < p.rows) {
    let yb = y_base();
    for (var b = 0u; b < B; b++) {
      let v = red[b * 256u + lid];
      ${V === 4 ? `for (var j = 0u; j < 4u; j++) { if (n0 + j < p.rows) { finish(b, n0 + j, v[j], yb); } }` : 'finish(b, n0, v, yb);'}
    }
  }
}
`;
}
