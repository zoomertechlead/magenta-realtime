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
 * Single-query multi-head attention over a KV ring cache.
 *
 * K and V caches are rings of `capacity` slots, each slot one row of
 * numKvHeads * headDim floats (row-major [capacity, numKvHeads, headDim]).
 * Slots [0, n) are valid, n = min(counter + validAdd, capacity) read from
 * GPU state (or a static n). The model uses no positional encoding in
 * attention (mrt2: use_rope=False, "NoPE"), and softmax is permutation
 * invariant, so the order of slots in the ring does not matter: write the
 * new K/V at slot (step % capacity) and attend over the valid slots.
 *
 * Semantics follow sequence_layers `dot_product_attention` (step mode):
 *   logit_j  = sum_d q[d] * qScale[d] * k_j[d]
 *       qScale = per-dim: 1.442695041 / sqrt(headDim) * softplus(per_dim_scale)
 *                (compute with `perDimScale()` once at load time), or the
 *                scalar 1/sqrt(headDim) when per_dim_scale is off.
 *   sink logit = sum_d q[d] * sinkK[d]  -- NOTE: the *unscaled* query, as in
 *                sequence_layers (sink logits are computed before query
 *                scaling); sink value = sinkV. One sink per head.
 *   soft cap   = c * tanh(logit / c) on all logits incl. sink (if softCap).
 *   p = softmax over {sink} U valid slots; out = sum p_j v_j (+ p_sink sinkV).
 *   zeroFullyMasked: if n == 0 and there is no sink, out = 0. (With n == 0
 *   and no sink this kernel always outputs 0; the reference would average
 *   masked values, a case the model never hits.)
 *
 * For mrt2_small:
 *  - encoder/temporal self-attention: capacity = max_past_horizon + 1 = 42
 *    (41 past + current), sink embeddings (1 per head), per-dim scale, write
 *    the current K/V first, then attend with validAdd = 1 over the
 *    pre-advance counter.
 *  - temporal cross-attention (StreamingLocalDotProductAttention, past 41,
 *    future 0): identical over a ring of projected encoder outputs.
 *  - depth decoder: capacity 13 (>= 12 levels), reset every frame, n is
 *    static per level (validAdd = level + 1, no counter), no sink,
 *    zero_fully_masked = True.
 *
 * Batch (e.g. CFG): wid.y indexes batch rows with separate q/out rows and
 * separate rings (kvBatchStride elements apart).
 *
 * One workgroup (64 threads) per (head, batch).
 */

import type {Gpu} from '../gpu/device.js';
import {bindView, numel, type Tensor} from '../gpu/buffers.js';
import {ParamStruct} from '../gpu/params.js';
import type {Dispatch} from '../gpu/plan.js';
import {
  WGSL_COMMON,
  buildDispatch,
  check,
  checkDtype,
  checkNoAlias,
  dummyTensor,
  type Counter,
} from './common.js';

const AttnParams = new ParamStruct('Params', {
  q_off: 'u32',
  q_stride: 'u32',
  k_off: 'u32',
  v_off: 'u32',
  kv_stride: 'u32',
  row: 'u32',
  o_off: 'u32',
  o_stride: 'u32',
  s_idx: 'u32',
  valid_add: 'u32',
  qs_off: 'u32',
  sk_off: 'u32',
  sv_off: 'u32',
  scalar_scale: 'f32',
  soft_cap: 'f32',
  group: 'u32',
});

export interface AttentionArgs {
  label?: string;
  q: Tensor;
  k: Tensor;
  v: Tensor;
  out: Tensor;
  numHeads: number;
  /** Default numHeads. numHeads must be a multiple (GQA/MQA). */
  numKvHeads?: number;
  headDim: number;
  capacity: number;
  /** n = min(counter + validAdd, capacity); without counter n = min(validAdd, capacity). */
  counter?: Counter;
  validAdd?: number;
  /** Per-dim query scale [headDim] (see perDimScale()) or a scalar.
   * Default scalar 1/sqrt(headDim). */
  qScale?: Tensor | number;
  sink?: {k: Tensor; v: Tensor};
  softCap?: number;
  zeroFullyMasked?: boolean;
  batch?: number;
  /** Elements between batch rows of q / out (default numHeads*headDim) and
   * between the batch rings of k / v (default capacity*row). */
  qStride?: number;
  outStride?: number;
  kvBatchStride?: number;
}

const WG = 64;

export async function attention(gpu: Gpu, a: AttentionArgs): Promise<Dispatch> {
  const op = `attention(${a.label ?? ''})`;
  const H = a.numHeads;
  const Hkv = a.numKvHeads ?? H;
  const D = a.headDim;
  const cap = a.capacity;
  const B = a.batch ?? 1;
  check(H % Hkv === 0, op, 'numHeads must be a multiple of numKvHeads');
  for (const [t, n] of [
    [a.q, 'q'],
    [a.k, 'k'],
    [a.v, 'v'],
    [a.out, 'out'],
  ] as const) {
    checkDtype(t, ['f32'], op, n);
  }
  const row = Hkv * D;
  const qStride = a.qStride ?? H * D;
  const outStride = a.outStride ?? H * D;
  const kvStride = a.kvBatchStride ?? cap * row;
  check(numel(a.q.shape) >= (B - 1) * qStride + H * D, op, 'q too small');
  check(numel(a.out.shape) >= (B - 1) * outStride + H * D, op, 'out too small');
  check(numel(a.k.shape) >= (B - 1) * kvStride + cap * row, op, `k ring too small (need ${cap}x${row})`);
  check(numel(a.v.shape) >= (B - 1) * kvStride + cap * row, op, 'v ring too small');
  check(cap <= 1024, op, 'capacity > 1024 not supported');
  check(D <= 512, op, 'headDim > 512 not supported');
  const reads = [a.q, a.k, a.v];
  const qsT = typeof a.qScale === 'object' ? a.qScale : null;
  if (qsT) {
    checkDtype(qsT, ['f32'], op, 'qScale');
    check(numel(qsT.shape) >= D, op, 'qScale must have headDim elements');
    reads.push(qsT);
  }
  if (a.sink) {
    check(numel(a.sink.k.shape) >= row && numel(a.sink.v.shape) >= row, op, 'sink k/v must have numKvHeads*headDim elements');
    reads.push(a.sink.k, a.sink.v);
  }
  checkNoAlias(op, [a.out], reads);

  const d = dummyTensor(gpu);
  const st = a.counter?.state ?? d;
  const qb = bindView(gpu, a.q);
  const kb = bindView(gpu, a.k);
  const vb = bindView(gpu, a.v);
  const ob = bindView(gpu, a.out);
  const sb = bindView(gpu, st);
  const qsb = bindView(gpu, qsT ?? d);
  const skb = bindView(gpu, a.sink?.k ?? d);
  const svb = bindView(gpu, a.sink?.v ?? d);
  const params = AttnParams.createBuffer(gpu, {
    q_off: qb.elemOffset,
    q_stride: qStride,
    k_off: kb.elemOffset,
    v_off: vb.elemOffset,
    kv_stride: kvStride,
    row,
    o_off: ob.elemOffset,
    o_stride: outStride,
    s_idx: a.counter ? sb.elemOffset + a.counter.index : 0,
    valid_add: a.validAdd ?? 0,
    qs_off: qsb.elemOffset,
    sk_off: skb.elemOffset,
    sv_off: svb.elemOffset,
    scalar_scale: typeof a.qScale === 'number' ? a.qScale : 1 / Math.sqrt(D),
    soft_cap: a.softCap ?? 0,
    group: H / Hkv,
  });
  const code = attentionCode({
    D,
    cap,
    perDim: !!qsT,
    sink: !!a.sink,
    softCap: !!a.softCap,
    zeroFullyMasked: a.zeroFullyMasked ?? false,
    counter: !!a.counter,
  });
  return buildDispatch(gpu, {
    label: a.label ?? 'attention',
    code,
    bindings: ['uniform', 'read', 'read', 'read', 'rw', 'read', 'read', 'read', 'read'],
    resources: [
      params,
      qb.resource,
      kb.resource,
      vb.resource,
      ob.resource,
      sb.resource,
      qsb.resource,
      skb.resource,
      svb.resource,
    ],
    workgroups: [H, B, 1],
  });
}

function attentionCode(o: {
  D: number;
  cap: number;
  perDim: boolean;
  sink: boolean;
  softCap: boolean;
  zeroFullyMasked: boolean;
  counter: boolean;
}): string {
  const cap = (x: string) => (o.softCap ? `(p.soft_cap * safe_tanh(${x} / p.soft_cap))` : x);
  return `${AttnParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
@group(0) @binding(5) var<storage, read> State: array<u32>;
@group(0) @binding(6) var<storage, read> QS: array<f32>;
@group(0) @binding(7) var<storage, read> SK: array<f32>;
@group(0) @binding(8) var<storage, read> SV: array<f32>;
${WGSL_COMMON}
const D: u32 = ${o.D}u;
const CAP: u32 = ${o.cap}u;
var<workgroup> qs: array<f32, ${o.D}>;
var<workgroup> qr: array<f32, ${o.D}>;
var<workgroup> sc: array<f32, ${o.cap + 1}>;
var<workgroup> red: array<f32, ${WG}>;
var<private> lid: u32;
fn wg_max(v: f32) -> f32 {
  workgroupBarrier();
  red[lid] = v;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s >>= 1u) {
    if (lid < s) { red[lid] = max(red[lid], red[lid + s]); }
    workgroupBarrier();
  }
  return red[0];
}
fn wg_sum(v: f32) -> f32 {
  workgroupBarrier();
  red[lid] = v;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s >>= 1u) {
    if (lid < s) { red[lid] += red[lid + s]; }
    workgroupBarrier();
  }
  return red[0];
}
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  lid = li;
  let h = wid.x;
  let b = wid.y;
  let kvh = h / p.group;
  let qbase = p.q_off + b * p.q_stride + h * D;
  for (var d = lid; d < D; d += ${WG}u) {
    let q = Q[qbase + d];
    qr[d] = q;
    qs[d] = q * ${o.perDim ? 'QS[p.qs_off + d]' : 'p.scalar_scale'};
  }
  let n = min(${o.counter ? 'State[p.s_idx] + ' : ''}p.valid_add, CAP);
  workgroupBarrier();
  let kbase = p.k_off + b * p.kv_stride + kvh * D;
  let vbase = p.v_off + b * p.kv_stride + kvh * D;
  var m = -3.0e38;
  for (var j = lid; j < n; j += ${WG}u) {
    var s = 0.0;
    let kr = kbase + j * p.row;
    for (var d = 0u; d < D; d++) { s += qs[d] * K[kr + d]; }
    s = ${cap('s')};
    sc[j] = s;
    m = max(m, s);
  }
  ${
    o.sink
      ? `if (lid == 0u) {
    var s = 0.0;
    for (var d = 0u; d < D; d++) { s += qr[d] * SK[p.sk_off + kvh * D + d]; }
    s = ${cap('s')};
    sc[CAP] = s;
    m = max(m, s);
  }`
      : ''
  }
  m = wg_max(m);
  var l = 0.0;
  for (var j = lid; j < n; j += ${WG}u) {
    let e = exp(sc[j] - m);
    sc[j] = e;
    l += e;
  }
  ${o.sink ? `if (lid == 0u) { let e = exp(sc[CAP] - m); sc[CAP] = e; l += e; }` : ''}
  l = wg_sum(l);
  workgroupBarrier();
  let inv = select(0.0, 1.0 / l, l > 0.0);
  let obase = p.o_off + b * p.o_stride + h * D;
  for (var d = lid; d < D; d += ${WG}u) {
    var acc = 0.0;
    for (var j = 0u; j < n; j++) { acc += sc[j] * V[vbase + j * p.row + d]; }
    ${o.sink ? 'acc += sc[CAP] * SV[p.sv_off + kvh * D + d];' : ''}
    O[obase + d] = acc * inv;
  }
}
`;
}

/** CPU: 1.442695041 / sqrt(headDim) * softplus(per_dim_scale), per dim. */
export function perDimScale(perDimScaleParam: Float32Array): Float32Array {
  const D = perDimScaleParam.length;
  const out = new Float32Array(D);
  const base = 1.442695041 / Math.sqrt(D);
  for (let i = 0; i < D; i++) {
    const x = perDimScaleParam[i];
    out[i] = base * (Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x))));
  }
  return out;
}
