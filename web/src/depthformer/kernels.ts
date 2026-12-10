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
 * Fused kernels of the optimized Depthformer plan (see depthformer.ts).
 *
 * `fusedMatvec` — the hot kernel. y = act(W xin + b) for one input vector,
 * where `xin` is produced in-workgroup by a *prologue* from the previous
 * sublayer's raw output, so the residual add and the RMS/Layer norms of the
 * pre+post-norm ("primer_hybrid") blocks need no dispatch of their own:
 *
 *   'x'     xin = X                                    (read from global)
 *   'norm'  xin = norm2(X)                             (staged in workgroup memory)
 *   'res'   r = R + norm1(X); xin = norm2(r) or r      (workgroup 0 writes r to Rout)
 *
 * Every workgroup recomputes the prologue for the full vector (K <= 1024
 * floats; the redundant reads hit L1/L2, the weights are the DRAM traffic).
 * The residual stream is double-buffered (R and Rout are different buffers).
 *
 * Weights ('oi' layout, row n = output n, contiguous in k), read in 16-byte
 * chunks: f32 (4 weights / chunk), f16 (8, packed pairs, unpack2x16float),
 * q8 (16 int8, symmetric, one f32 or f16 scale per group of G weights of a
 * row, G | K, 16 | G; G = K is per-row). `TPR` threads per row read
 * consecutive chunks (coalesced) and are reduced through workgroup memory
 * with a single barrier (the row's first thread sums TPR partials).
 *
 * Outputs go to up to 3 *segments* of the output rows inside one buffer
 * (e.g. Q -> scratch, K -> KV-ring slot, V -> KV-ring slot), each optionally
 * offset by a ring slot (counter + pos) % cap read on the GPU. `M` stacked
 * matrices (weights, scales, bias and outputs at fixed strides, grid y) share
 * one input. An optional *gate* (a u32 flag in GPU state) switches the
 * dispatch to "copy the previous ring slot to the current one" (used for the
 * cross-attention K/V when the conditioning did not change).
 *
 * Other kernels: `encoderStep` (conditioning change detection + encoder),
 * `inputStep` (temporal input embedding + the frame's Gumbel noise for all
 * levels), `sampleLevel` (top-k Gumbel-max sampling of one level, gather of
 * the next level's input, optional frame-counter advance), `adaptTable`
 * (init-time: dep.adapter @ dec.embed for every token).
 */

import type {Gpu} from '../gpu/device.js';
import {DTYPE_BYTES, byteSize, numel, type Tensor} from '../gpu/buffers.js';
import type {Dispatch} from '../gpu/plan.js';
import {ParamStruct} from '../gpu/params.js';
import {WGSL_COMMON, actExpr, buildDispatch, check, dummyRwTensor, dummyTensor, type Activation, type Counter} from '../kernels/common.js';
import {WGSL_GUMBEL, WGSL_TOPK, type SamplingParams, SamplingStruct} from '../kernels/sample.js';

// ---------------------------------------------------------------------------
// Weights and tuning

export type WeightKind = 'f32' | 'f16' | 'q8';

/** A weight matrix [M x] [N, K] in 'oi' layout, in one of the three storage formats. */
export interface MatWeight {
  kind: WeightKind;
  /** f32 / f16 elements, or u32 words of 4 int8 (q8, little-endian, k = 4 * word + byte). */
  data: Tensor;
  /** q8: per-group scales [.., N, K / group] (f32 or packed f16). */
  scales?: Tensor;
  /** q8 group size (divides K, multiple of 16). */
  group?: number;
  N: number;
  K: number;
  /** Stacked matrices (default 1). */
  M?: number;
  label: string;
}

/** Bytes per weight. */
export function weightBpw(kind: WeightKind): number {
  return kind === 'f32' ? 4 : kind === 'f16' ? 2 : 1;
}

/** Bytes read from memory for `rows` rows of a weight (incl. q8 scales). */
export function weightRowBytes(w: MatWeight, rows: number): number {
  let b = rows * w.K * weightBpw(w.kind);
  if (w.kind === 'q8') b += rows * (w.K / w.group!) * DTYPE_BYTES[w.scales!.dtype];
  return b;
}

/** Launch shape of one fused matvec (the tunable part). */
export interface MatvecTune {
  /** Threads per output row (power of 2, 1..WG). */
  tpr: number;
  /** Workgroup size (64, 128 or 256). */
  wg: number;
}

/**
 * Default launch shape. Reasoning (bandwidth-bound GEMV, batch 1): each row
 * is CH 16-byte chunks; TPR consecutive threads read consecutive chunks
 * (TPR * 16 B contiguous per row and load instruction: whole 64/128-B
 * segments), each thread loops over CH / TPR chunks (enough independent
 * loads in flight per thread), and rows per workgroup = WG / TPR is large
 * enough that the per-workgroup prologue (re-reading the D-float input
 * vectors) stays small next to the weight bytes of the workgroup.
 */
export function defaultMatvecTune(w: {kind: WeightKind; K: number}, staged: boolean): MatvecTune {
  const ch = (w.K * weightBpw(w.kind)) / 16;
  let tpr = 32;
  if (ch <= 64) tpr = staged ? 8 : 16;
  else if (ch <= 128) tpr = 16;
  else if (ch >= 512) tpr = 64;
  return {tpr: Math.min(tpr, ch), wg: 256};
}

export function matvecShapeKey(w: {kind: WeightKind; N: number; K: number}, mode: string): string {
  return `${w.N}x${w.K}:${w.kind}:${mode}`;
}

// ---------------------------------------------------------------------------
// Binding helpers

interface ByteBinding {
  resource: GPUBufferBinding;
  /** Byte offset of the view inside the bound window. */
  byteOff: number;
}

function bindBytes(gpu: Gpu, t: Tensor, minBytes = 0): ByteBinding {
  const alignment = gpu.limits.minStorageBufferOffsetAlignment;
  const base = Math.floor(t.byteOffset / alignment) * alignment;
  let size = Math.ceil((t.byteOffset + Math.max(byteSize(t), minBytes) - base) / 4) * 4;
  if (base + size > t.buffer.size) size = t.buffer.size - base;
  check(size <= gpu.limits.maxStorageBufferBindingSize, 'bind', `${t.label ?? 'tensor'} (${size} B) exceeds maxStorageBufferBindingSize`);
  return {resource: {buffer: t.buffer, offset: base, size: Math.max(16, size)}, byteOff: t.byteOffset - base};
}

function words(bb: ByteBinding, what: string, align = 4): number {
  check(bb.byteOff % align === 0, 'bind', `${what}: byte offset ${bb.byteOff} not ${align}-byte aligned`);
  return bb.byteOff / 4;
}

/** WGSL: 4 int8 of a word -> vec4<f32> (exact). */
const WGSL_I8 = /* wgsl */ `
fn i8x4(u: u32) -> vec4<f32> {
  return vec4<f32>((vec4<i32>(bitcast<i32>(u)) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u));
}`;

/** WGSL workgroup sum (every thread gets the total; deterministic order). */
function wgSumWgsl(WG: number): string {
  const s1 = WG >= 256 ? 16 : 8;
  const s2 = WG / s1;
  return `
var<workgroup> red: array<f32, ${WG}>;
var<workgroup> red2: array<f32, ${s1}>;
fn wg_sum(v: f32, lid: u32) -> f32 {
  workgroupBarrier();
  red[lid] = v;
  workgroupBarrier();
  if (lid < ${s1}u) {
    var s = 0.0;
    for (var i = 0u; i < ${s2}u; i++) { s += red[lid * ${s2}u + i]; }
    red2[lid] = s;
  }
  workgroupBarrier();
  var t = 0.0;
  for (var i = 0u; i < ${s1}u; i++) { t += red2[i]; }
  return t;
}`;
}

/** Barriers executed by one wg_sum call. */
const WG_SUM_BARRIERS = 3;

// ---------------------------------------------------------------------------
// Fused matvec

export type NormKind = 'rms' | 'layer' | 'none';

/** Offsets (elements) into the packed f32 vector buffer. */
export interface NormRef {
  kind: NormKind;
  scale?: number;
  bias?: number;
  eps?: number;
}

export interface OutSegment {
  /** First output row of the segment (segment 0 starts at 0). */
  start: number;
  /** Output tensor view (all segments must share one buffer). */
  y: Tensor;
  /** Write into ring slot (counter + pos) % cap of `y` (slotStride elements per slot). */
  ring?: boolean;
}

export interface FusedMatvecArgs {
  label: string;
  w: MatWeight;
  /** Use rows [rowStart, rowStart + rows) of each matrix (default all). */
  rowStart?: number;
  rows?: number;
  mode: 'x' | 'norm' | 'res';
  x: Tensor;
  /** Packed f32 vectors (norm scales / biases / bias): required for norms or bias. */
  vec?: Tensor;
  /** 'res': residual input and output (different buffers). */
  r?: Tensor;
  rOut?: Tensor;
  /** 'res': norm of X before the residual add; 'norm' / 'res': norm of the result. */
  norm1?: NormRef;
  norm2?: NormRef;
  /** Bias (element offset in `vec`, indexed by output row incl. rowStart). */
  bias?: number;
  biasMatStride?: number;
  activation?: Activation;
  segments: OutSegment[];
  /** Output element stride between stacked matrices. */
  outMatStride?: number;
  ring?: {counter?: Counter; capacity: number; slotStride: number; pos?: number};
  /** Gate: if state[gate.index] == 0, copy ring slot (slot - 1) to slot instead of computing. */
  gate?: Counter;
  /** Counter state tensor (required with ring counter or gate; they must share it). */
  tune?: MatvecTune;
}

const FmvParams = new ParamStruct('Params', {
  w_off: 'u32',
  w_mstride: 'u32',
  s_off: 'u32',
  s_mstride: 'u32',
  x_off: 'u32',
  r_off: 'u32',
  ro_off: 'u32',
  s1_off: 'u32',
  s2_off: 'u32',
  b2_off: 'u32',
  eps1: 'f32',
  eps2: 'f32',
  b_off: 'u32',
  b_mstride: 'u32',
  seg1: 'u32',
  seg2: 'u32',
  base0: 'u32',
  base1: 'u32',
  base2: 'u32',
  o_mstride: 'u32',
  slot_stride: 'u32',
  cap: 'u32',
  pos: 'u32',
  c_idx: 'u32',
  g_idx: 'u32',
});

export interface FusedMatvecInfo {
  dispatch: Dispatch;
  /** Weight bytes this dispatch reads (incl. scales). */
  weightBytes: number;
  macs: number;
  /** Workgroup barriers executed per workgroup. */
  barriers: number;
  workgroups: number;
  /** The launch shape used. */
  tune: MatvecTune;
}

export async function fusedMatvec(gpu: Gpu, a: FusedMatvecArgs): Promise<FusedMatvecInfo> {
  const op = `fusedMatvec(${a.label})`;
  const w = a.w;
  const M = w.M ?? 1;
  const K = w.K;
  const rowStart = a.rowStart ?? 0;
  const N = a.rows ?? w.N;
  check(rowStart >= 0 && rowStart + N <= w.N, op, 'row range out of bounds');
  const bpw = weightBpw(w.kind);
  check((K * bpw) % 16 === 0 && K % 4 === 0, op, `K=${K} must be a multiple of 16 bytes of weights`);
  const CH = (K * bpw) / 16;
  const staged = a.mode !== 'x';
  if (staged) check(K <= 1024, op, 'staged prologue needs K <= 1024');
  const tune = a.tune ?? defaultMatvecTune(w, staged);
  const WG = tune.wg;
  const TPR = Math.min(tune.tpr, WG);
  check([64, 128, 256].includes(WG), op, 'wg must be 64, 128 or 256');
  check((TPR & (TPR - 1)) === 0 && TPR >= 1, op, 'tpr must be a power of 2');
  const RPW = WG / TPR;
  const G = w.group ?? K;
  if (w.kind === 'q8') {
    check(!!w.scales && G % 16 === 0 && K % G === 0, op, 'q8 needs scales and a group size dividing K, multiple of 16');
  }
  const perGroupScale = w.kind === 'q8' && G < K;
  const NG = K / G;

  // ---- bindings ----
  const wb = bindBytes(gpu, w.data);
  check(wb.byteOff % 16 === 0, op, 'weight view must be 16-byte aligned');
  const rowBytes = K * bpw;
  const wOff = wb.byteOff / 16 + (rowStart * rowBytes) / 16;
  check((rowStart * rowBytes) % 16 === 0, op, 'row start not 16-byte aligned');
  const wMstride = (w.N * rowBytes) / 16;
  let scaleBind: ByteBinding | null = null;
  let sOff = 0;
  let sMstride = 0;
  const sDtype = w.scales?.dtype ?? 'f32';
  if (w.kind === 'q8') {
    scaleBind = bindBytes(gpu, w.scales!);
    const unit = DTYPE_BYTES[sDtype];
    check(scaleBind.byteOff % unit === 0, op, 'scale alignment');
    sOff = scaleBind.byteOff / unit + rowStart * NG;
    sMstride = w.N * NG;
  }
  const xb = bindBytes(gpu, a.x);
  const xOff = words(xb, 'x', 16) / 4;
  check(numel(a.x.shape) >= K, op, 'x too small');
  const dT = dummyTensor(gpu);
  const vecB = bindBytes(gpu, a.vec ?? dT);
  check(vecB.byteOff === 0, op, 'vec buffer must be bound at offset 0');
  const rb = bindBytes(gpu, a.r ?? dT);
  const rob = bindBytes(gpu, a.rOut ?? dummyRwTensor(gpu, 0));
  if (a.mode === 'res') {
    check(!!a.r && !!a.rOut && a.r.buffer !== a.rOut.buffer, op, "'res' needs r and rOut in different buffers");
    check(!!a.norm1 && a.norm1.kind !== 'layer', op, "'res' norm1 must be rms or none");
  }
  const n1 = a.norm1 ?? {kind: 'none' as NormKind};
  const n2 = a.norm2 ?? {kind: 'none' as NormKind};
  if (a.mode === 'norm') check(n2.kind !== 'none', op, "'norm' needs norm2");
  for (const n of [n1, n2]) {
    if (n.kind !== 'none') check(n.scale !== undefined && n.scale % 4 === 0 && (n.bias === undefined || n.bias % 4 === 0), op, 'norm offsets must be multiples of 4');
    if (n.kind === 'layer') check(n.bias !== undefined, op, 'layer norm needs bias');
  }
  const segs = a.segments;
  check(segs.length >= 1 && segs.length <= 3 && segs[0].start === 0, op, '1..3 segments, first at row 0');
  const yBuf = segs[0].y.buffer;
  for (const s of segs) check(s.y.buffer === yBuf, op, 'segments must share one buffer');
  // One window over every segment of every stacked matrix.
  const yStart = Math.min(...segs.map((s) => s.y.byteOffset));
  const yEnd = Math.max(...segs.map((s) => s.y.byteOffset + byteSize(s.y))) + (M - 1) * (a.outMatStride ?? 0) * 4;
  check(yEnd <= yBuf.size, op, 'stacked outputs overflow the output buffer');
  const yb = bindBytes(gpu, {...segs[0].y, byteOffset: yStart, shape: [Math.ceil((yEnd - yStart) / 4)], dtype: 'f32'});
  const anyRing = segs.some((s) => s.ring);
  if (anyRing || a.gate) check(!!a.ring, op, 'ring segments / gate need `ring`');
  const st = a.ring?.counter?.state ?? a.gate?.state ?? dT;
  if (a.ring?.counter && a.gate) check(a.ring.counter.state.buffer === a.gate.state.buffer && a.ring.counter.state.byteOffset === a.gate.state.byteOffset, op, 'counter and gate must share a state tensor');
  const sb = bindBytes(gpu, st);
  const stOff = sb.byteOff / 4;
  const bases = segs.map((s) => (s.y.byteOffset - yb.resource.offset!) / 4);
  for (const [i, s] of segs.entries()) {
    const need = s.ring ? a.ring!.capacity * a.ring!.slotStride : (segs[i + 1]?.start ?? N) - s.start;
    check(numel(s.y.shape) >= need, op, `segment ${i} output too small`);
  }
  const reads = [w.data, a.x, ...(w.scales ? [w.scales] : []), ...(a.vec ? [a.vec] : []), ...(a.r ? [a.r] : []), st];
  for (const t of reads) {
    check(t.buffer !== yBuf, op, `output buffer is also bound read-only (${t.label})`);
    if (a.rOut) check(t.buffer !== a.rOut.buffer, op, `rOut buffer is also bound read-only (${t.label})`);
  }

  const params = FmvParams.createBuffer(gpu, {
    w_off: wOff,
    w_mstride: wMstride,
    s_off: sOff,
    s_mstride: sMstride,
    x_off: xOff,
    r_off: rb.byteOff / 4,
    ro_off: rob.byteOff / 4,
    s1_off: n1.scale ?? 0,
    s2_off: n2.scale ?? 0,
    b2_off: n2.bias ?? 0,
    eps1: n1.eps ?? 1e-6,
    eps2: n2.eps ?? 1e-6,
    b_off: (a.bias ?? 0) + rowStart,
    b_mstride: a.biasMatStride ?? 0,
    seg1: segs[1]?.start ?? 0xffffffff,
    seg2: segs[2]?.start ?? 0xffffffff,
    base0: bases[0],
    base1: bases[1] ?? 0,
    base2: bases[2] ?? 0,
    o_mstride: a.outMatStride ?? 0,
    slot_stride: a.ring?.slotStride ?? 0,
    cap: a.ring?.capacity ?? 1,
    pos: a.ring?.pos ?? 0,
    c_idx: a.ring?.counter ? stOff + a.ring.counter.index : 0,
    g_idx: a.gate ? stOff + a.gate.index : 0,
  }, `${op}.params`);

  const code = fusedMatvecCode({
    kind: w.kind,
    sDtype,
    K,
    N,
    CH,
    TPR,
    WG,
    G,
    perGroupScale,
    NG,
    mode: a.mode,
    n1: n1.kind,
    n2: n2.kind,
    hasBias: a.bias !== undefined,
    act: a.activation ?? 'none',
    nseg: segs.length,
    ringMask: segs.reduce((m, s, i) => m | (s.ring ? 1 << i : 0), 0),
    counter: !!a.ring?.counter,
    gate: !!a.gate,
  });
  const wgx = Math.ceil(N / RPW);
  check(wgx <= gpu.limits.maxComputeWorkgroupsPerDimension, op, 'too many workgroups');
  const dispatch = await buildDispatch(gpu, {
    label: a.label,
    code,
    bindings: ['uniform', 'read', 'read', 'read', 'read', 'rw', 'read', 'rw', 'read'],
    resources: [params, wb.resource, (scaleBind ?? bindBytes(gpu, dT)).resource, xb.resource, rb.resource, rob.resource, vecB.resource, yb.resource, sb.resource],
    workgroups: [wgx, M, 1],
  });
  let barriers = TPR > 1 ? 1 : 0;
  if (a.mode !== 'x') {
    barriers += 1; // staged xs visible
    const sums = (k: NormKind) => (k === 'rms' ? 1 : k === 'layer' ? 2 : 0);
    barriers += WG_SUM_BARRIERS * (sums(n2.kind) + (a.mode === 'res' ? sums(n1.kind) : 0));
  }
  if (a.gate) barriers += 1;
  return {
    dispatch,
    weightBytes: M * weightRowBytes(w, N),
    macs: M * N * K,
    barriers,
    workgroups: wgx * M,
    tune: {tpr: TPR, wg: WG},
  };
}

interface FmvCodeOpts {
  kind: WeightKind;
  sDtype: string;
  K: number;
  N: number;
  CH: number;
  TPR: number;
  WG: number;
  G: number;
  perGroupScale: boolean;
  NG: number;
  mode: 'x' | 'norm' | 'res';
  n1: NormKind;
  n2: NormKind;
  hasBias: boolean;
  act: Activation;
  nseg: number;
  ringMask: number;
  counter: boolean;
  gate: boolean;
}

function fusedMatvecCode(o: FmvCodeOpts): string {
  const {K, WG, TPR} = o;
  const K4 = K / 4;
  const RPW = WG / TPR;
  const staged = o.mode !== 'x';
  const wType = o.kind === 'f32' ? 'vec4<f32>' : 'vec4<u32>';
  // x as vec4 number i (elements 4i..4i+3).
  const xv = (i: string) => (staged ? `xs[${i}]` : `X[p.x_off + ${i}]`);
  let chunk: string;
  if (o.kind === 'f32') {
    chunk = `let w = W[wb + c];
      acc += dot(w, ${xv('c')});`;
  } else if (o.kind === 'f16') {
    chunk = `let w = W[wb + c];
      let i = 2u * c;
      acc += dot(vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)), ${xv('i')})
           + dot(vec4<f32>(unpack2x16float(w.z), unpack2x16float(w.w)), ${xv('i + 1u')});`;
  } else {
    chunk = `let w = W[wb + c];
      let i = 4u * c;
      let d = dot(i8x4(w.x), ${xv('i')}) + dot(i8x4(w.y), ${xv('i + 1u')})
            + dot(i8x4(w.z), ${xv('i + 2u')}) + dot(i8x4(w.w), ${xv('i + 3u')});
      ${o.perGroupScale ? `acc += d * scale_at(sbase + (c * 16u) / ${o.G}u);` : 'acc += d;'}`;
  }
  const scaleFn =
    o.kind !== 'q8'
      ? ''
      : o.sDtype === 'f16'
        ? `@group(0) @binding(2) var<storage, read> Sc: array<u32>;
fn scale_at(i: u32) -> f32 { return unpack2x16float(Sc[i >> 1u])[i & 1u]; }`
        : `@group(0) @binding(2) var<storage, read> Sc: array<f32>;
fn scale_at(i: u32) -> f32 { return Sc[i]; }`;
  // Prologue: stage xin in xs.
  const vec4At = (off: string, i: string) => `vec4<f32>(V[${off} + 4u * ${i}], V[${off} + 4u * ${i} + 1u], V[${off} + 4u * ${i} + 2u], V[${off} + 4u * ${i} + 3u])`;
  const applyNorm = (kind: NormKind, s: string, b: string, eps: string, tag: string) => {
    if (kind === 'none') return '';
    const stats =
      kind === 'rms'
        ? `var a${tag} = 0.0;
  for (var i = lid; i < K4; i += WG) { let v = xs[i]; a${tag} += dot(v, v); }
  let inv${tag} = inverseSqrt(wg_sum(a${tag}, lid) / f32(K) + ${eps});
  let mu${tag} = 0.0;`
        : `var a${tag} = 0.0;
  for (var i = lid; i < K4; i += WG) { let v = xs[i]; a${tag} += v.x + v.y + v.z + v.w; }
  let mu${tag} = wg_sum(a${tag}, lid) / f32(K);
  var q${tag} = 0.0;
  for (var i = lid; i < K4; i += WG) { let v = xs[i] - vec4<f32>(mu${tag}); q${tag} += dot(v, v); }
  let inv${tag} = inverseSqrt(wg_sum(q${tag}, lid) / f32(K) + ${eps});`;
    return `${stats}
  for (var i = lid; i < K4; i += WG) {
    xs[i] = (xs[i] - vec4<f32>(mu${tag})) * inv${tag} * ${vec4At(s, 'i')}${kind === 'layer' ? ` + ${vec4At(b, 'i')}` : ''};
  }`;
  };
  let prologue = '';
  if (o.mode === 'norm') {
    prologue = `
  for (var i = lid; i < K4; i += WG) { xs[i] = X[p.x_off + i]; }
  ${applyNorm(o.n2, 'p.s2_off', 'p.b2_off', 'p.eps2', '2')}
  workgroupBarrier();`;
  } else if (o.mode === 'res') {
    // r = R + norm1(X); Rout = r (workgroup 0); xs = norm2(r)
    const n1 =
      o.n1 === 'rms'
        ? `var a1 = 0.0;
  for (var i = lid; i < K4; i += WG) { let v = X[p.x_off + i]; xs[i] = v; a1 += dot(v, v); }
  let inv1 = inverseSqrt(wg_sum(a1, lid) / f32(K) + p.eps1);
  for (var i = lid; i < K4; i += WG) { xs[i] = xs[i] * inv1 * ${vec4At('p.s1_off', 'i')}; }`
        : `for (var i = lid; i < K4; i += WG) { xs[i] = X[p.x_off + i]; }`;
    prologue = `
  ${n1}
  let wg0 = wid.x == 0u && wid.y == 0u;
  for (var i = lid; i < K4; i += WG) {
    let r = Rin[p.r_off / 4u + i] + xs[i];
    xs[i] = r;
    if (wg0) { Rout[p.ro_off / 4u + i] = r; }
  }
  ${applyNorm(o.n2, 'p.s2_off', 'p.b2_off', 'p.eps2', '2')}
  workgroupBarrier();`;
  }
  const outIndex =
    o.nseg === 1
      ? `var s = 0u; let local = n;`
      : `var s = 0u; if (n >= p.seg1) { s = 1u; } if (n >= p.seg2) { s = 2u; }
  var start = 0u; if (s == 1u) { start = p.seg1; } if (s == 2u) { start = p.seg2; }
  let local = n - start;`;
  const finish = `
fn out_index(n: u32, m: u32, slot: u32) -> u32 {
  ${outIndex}
  var base = p.base0; if (s == 1u) { base = p.base1; } if (s == 2u) { base = p.base2; }
  var sl = 0u; if (((${o.ringMask}u >> s) & 1u) != 0u) { sl = slot; }
  return base + m * p.o_mstride + sl * p.slot_stride + local;
}`;
  const slotExpr = o.ringMask ? `(${o.counter ? 'State[p.c_idx] + ' : ''}p.pos) % p.cap` : '0u';
  const gate = o.gate
    ? `
  if (lid == 0u) { gate_v = State[p.g_idx]; }
  let g = workgroupUniformLoad(&gate_v);
  if (g == 0u) {
    // Unchanged input: copy the previous slot to the current one.
    let cur = ${slotExpr};
    let prev = (cur + p.cap - 1u) % p.cap;
    for (var r = lid; r < RPW; r += WG) {
      let n = wid.x * RPW + r;
      if (n < ROWS) { Y[out_index(n, m, cur)] = Y[out_index(n, m, prev)]; }
    }
    return;
  }`
    : '';
  return `${FmvParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> W: array<${wType}>;
${scaleFn || '@group(0) @binding(2) var<storage, read> Sc: array<f32>;'}
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> Rin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Rout: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> V: array<f32>;
@group(0) @binding(7) var<storage, read_write> Y: array<f32>;
@group(0) @binding(8) var<storage, read> State: array<u32>;
${WGSL_COMMON}
${WGSL_I8}
const K: u32 = ${K}u;
const K4: u32 = ${K4}u;
const CH: u32 = ${o.CH}u;
const ROWS: u32 = ${o.N}u;
const WG: u32 = ${WG}u;
const TPR: u32 = ${TPR}u;
const RPW: u32 = ${RPW}u;
const NG: u32 = ${o.NG}u;
${staged ? `var<workgroup> xs: array<vec4<f32>, ${K4}>;` : ''}
${staged ? wgSumWgsl(WG) : ''}
${TPR > 1 ? `var<workgroup> mred: array<f32, ${WG}>;` : ''}
${o.gate ? 'var<workgroup> gate_v: u32;' : ''}
${finish}
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let m = wid.y;
  ${gate}
  ${prologue}
  let t = lid % TPR;
  let r = lid / TPR;
  let n = wid.x * RPW + r;
  var acc = 0.0;
  if (n < ROWS) {
    let wb = p.w_off + m * p.w_mstride + n * CH;
    ${o.kind === 'q8' ? 'let sbase = p.s_off + m * p.s_mstride + n * NG;' : ''}
    for (var c = t; c < CH; c += TPR) {
      ${chunk}
    }
  }
  ${TPR > 1 ? `mred[t * RPW + r] = acc;
  workgroupBarrier();` : ''}
  if (t == 0u && n < ROWS) {
    var sum = ${TPR > 1 ? '0.0' : 'acc'};
    ${TPR > 1 ? 'for (var i = 0u; i < TPR; i++) { sum += mred[i * RPW + r]; }' : ''}
    ${o.kind === 'q8' && !o.perGroupScale ? 'sum = sum * scale_at(p.s_off + m * p.s_mstride + n);' : ''}
    var v = sum${o.hasBias ? ' + V[p.b_off + m * p.b_mstride + n]' : ''};
    v = ${actExpr(o.act, 'v')};
    Y[out_index(n, m, ${slotExpr})] = v;
  }
}
`;
}

// ---------------------------------------------------------------------------
// Encoder step: conditioning change detection + encoder (section 3)

const EncParams = new ParamStruct('Params', {
  cond_off: 'u32',
  n_style: 'u32',
  n_cond: 'u32',
  style_rows: 'u32',
  st_off: 'u32',
  ct_off: 'u32',
  ln_s: 'u32',
  ln_b: 'u32',
  eps: 'f32',
  enc_off: 'u32',
  f_idx: 'u32',
  g_idx: 'u32',
  flag_off: 'u32',
  rb_off: 'u32',
});

export interface EncoderStepArgs {
  label: string;
  cond: Tensor; // i32 [144]
  /** u32 scratch [nCond]: the previous frame's cond ids. */
  flags: Tensor;
  /** Output: 1 if the encoder output changed this frame (same CounterSet as `frame`). */
  changed: Counter;
  styleTable: Tensor;
  condTable: Tensor;
  /** u32 [nCond - nStyle] row bases into condTable (a constant tensor). */
  rowBase: Tensor;
  vec: Tensor;
  lnScale: number;
  lnBias: number;
  eps: number;
  enc: Tensor;
  frame: Counter;
  nStyle: number;
  styleRowsPerChannel: number;
  /** Always recompute (no change detection). */
  always?: boolean;
}

/**
 * One workgroup (D = 256 threads, thread d = dimension d). changed = (cond
 * != previous cond) || frame == 0 (|| always); previous cond := cond. If changed:
 * e = 0.5 * (sum_c style[c * rows + id_c] + mean_c cond[base_c + id_c]),
 * enc = LayerNorm(e). Otherwise enc keeps last frame's value (identical).
 */
export async function encoderStep(gpu: Gpu, a: EncoderStepArgs): Promise<Dispatch> {
  const D = a.enc.shape[a.enc.shape.length - 1];
  const nCond = numel(a.cond.shape);
  check(D === 256, a.label, 'encoder width must be 256 (one thread per dim)');
  check(numel(a.flags.shape) >= nCond, a.label, 'flags too small');
  check(a.changed.state.buffer === a.frame.state.buffer && a.changed.state.byteOffset === a.frame.state.byteOffset, a.label, 'frame and changed must share a CounterSet');
  check(a.styleTable.dtype === a.condTable.dtype, a.label, 'tables must share dtype');
  const cb = bindBytes(gpu, a.cond);
  const fb = bindBytes(gpu, a.flags);
  const tb1 = bindBytes(gpu, a.styleTable);
  const tb2 = bindBytes(gpu, a.condTable);
  const rbb = bindBytes(gpu, a.rowBase);
  const vb = bindBytes(gpu, a.vec);
  const eb = bindBytes(gpu, a.enc);
  const sb = bindBytes(gpu, a.frame.state);
  const unit = DTYPE_BYTES[a.styleTable.dtype];
  const params = EncParams.createBuffer(gpu, {
    cond_off: cb.byteOff / 4,
    n_style: a.nStyle,
    n_cond: nCond - a.nStyle,
    style_rows: a.styleRowsPerChannel,
    st_off: tb1.byteOff / unit,
    ct_off: tb2.byteOff / unit,
    ln_s: a.lnScale,
    ln_b: a.lnBias,
    eps: a.eps,
    enc_off: eb.byteOff / 4,
    f_idx: sb.byteOff / 4 + a.frame.index,
    g_idx: sb.byteOff / 4 + a.changed.index,
    flag_off: fb.byteOff / 4,
    rb_off: rbb.byteOff / 4,
  }, `${a.label}.params`);
  const f16 = a.styleTable.dtype === 'f16';
  const ld = (T: string, off: string) => (f16 ? `unpack2x16float(${T}[(${off}) >> 1u])[(${off}) & 1u]` : `${T}[${off}]`);
  const code = `${EncParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> Cond: array<i32>;
@group(0) @binding(2) var<storage, read_write> Flags: array<u32>;
@group(0) @binding(3) var<storage, read> ST: array<${f16 ? 'u32' : 'f32'}>;
@group(0) @binding(4) var<storage, read> CT: array<${f16 ? 'u32' : 'f32'}>;
@group(0) @binding(5) var<storage, read> RB: array<u32>;
@group(0) @binding(6) var<storage, read> V: array<f32>;
@group(0) @binding(7) var<storage, read_write> Enc: array<f32>;
@group(0) @binding(8) var<storage, read_write> State: array<u32>;
${wgSumWgsl(256)}
var<workgroup> changed: atomic<u32>;
var<workgroup> flag_v: u32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  let nc = p.n_style + p.n_cond;
  if (lid == 0u) { atomicStore(&changed, select(0u, 1u, State[p.f_idx] == 0u${a.always ? ' || true' : ''})); }
  workgroupBarrier();
  for (var i = lid; i < nc; i += 256u) {
    let c = u32(Cond[p.cond_off + i]);
    if (Flags[p.flag_off + i] != c) { atomicStore(&changed, 1u); }
  }
  workgroupBarrier();
  if (lid == 0u) { flag_v = atomicLoad(&changed); }
  let ch = workgroupUniformLoad(&flag_v);
  for (var i = lid; i < nc; i += 256u) { Flags[p.flag_off + i] = u32(Cond[p.cond_off + i]); }
  if (lid == 0u) { State[p.g_idx] = ch; }
  if (ch == 0u) { return; }
  let d = lid;
  var style = 0.0;
  for (var c = 0u; c < p.n_style; c++) {
    let row = c * p.style_rows + u32(Cond[p.cond_off + c]);
    style += ${ld('ST', 'p.st_off + row * 256u + d')};
  }
  var other = 0.0;
  for (var c = 0u; c < p.n_cond; c++) {
    let row = RB[p.rb_off + c] + u32(Cond[p.cond_off + p.n_style + c]);
    other += ${ld('CT', 'p.ct_off + row * 256u + d')};
  }
  let e = 0.5 * (style + other / f32(p.n_cond));
  let mu = wg_sum(e, lid) / 256.0;
  let q = e - mu;
  let inv = inverseSqrt(wg_sum(q * q, lid) / 256.0 + p.eps);
  Enc[p.enc_off + d] = q * inv * V[p.ln_s + d] + V[p.ln_b + d];
}
`;
  return buildDispatch(gpu, {
    label: a.label,
    code,
    bindings: ['uniform', 'read', 'rw', 'read', 'read', 'read', 'read', 'rw', 'rw'],
    resources: [params, cb.resource, fb.resource, tb1.resource, tb2.resource, rbb.resource, vb.resource, eb.resource, sb.resource],
    workgroups: [1],
  });
}

// ---------------------------------------------------------------------------
// Input step: temporal input embedding + Gumbel noise for every level

const InParams = new ParamStruct('Params', {
  t_off: 'u32',
  tok_off: 'u32',
  h_off: 'u32',
  f_idx: 'u32',
  n_off: 'u32',
  levels: 'u32',
  count: 'u32',
  dim: 'u32',
  rows: 'u32',
});

export interface InputStepArgs {
  label: string;
  table: Tensor; // dec.embed [V, D] f32 | f16
  tokens: Tensor; // u32 [L]
  h: Tensor; // f32 [D]
  frame: Counter;
  /** f32 [levels, count] Gumbel noise of this frame (omit to skip). */
  noise?: Tensor;
  sampling: SamplingParams;
  levels: number;
  count: number;
}

/**
 * Workgroup 0: h = mean_k table[tokens[k]] (golden temporal_input).
 * Workgroups 1..levels: noise[l, i] = gumbel(seed, frame, l, i), exactly the
 * function the sampler would evaluate (moved off the serial level chain).
 */
export async function inputStep(gpu: Gpu, a: InputStepArgs): Promise<Dispatch> {
  const [rows, D] = a.table.shape;
  const L = numel(a.tokens.shape);
  const tb = bindBytes(gpu, a.table);
  const kb = bindBytes(gpu, a.tokens);
  const hb = bindBytes(gpu, a.h);
  const sb = bindBytes(gpu, a.frame.state);
  const nb = bindBytes(gpu, a.noise ?? dummyRwTensor(gpu, 1));
  const unit = DTYPE_BYTES[a.table.dtype];
  const params = InParams.createBuffer(gpu, {
    t_off: tb.byteOff / unit,
    tok_off: kb.byteOff / 4,
    h_off: hb.byteOff / 4,
    f_idx: sb.byteOff / 4 + a.frame.index,
    n_off: nb.byteOff / 4,
    levels: a.noise ? a.levels : 0,
    count: a.count,
    dim: D,
    rows,
  }, `${a.label}.params`);
  const f16 = a.table.dtype === 'f16';
  const code = `${InParams.wgsl}
${SamplingStruct.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<uniform> sp: Sampling;
@group(0) @binding(2) var<storage, read> T: array<${f16 ? 'u32' : 'f32'}>;
@group(0) @binding(3) var<storage, read> Tok: array<u32>;
@group(0) @binding(4) var<storage, read_write> H: array<f32>;
@group(0) @binding(5) var<storage, read> State: array<u32>;
@group(0) @binding(6) var<storage, read_write> Noise: array<f32>;
${WGSL_GUMBEL}
const L: u32 = ${L}u;
fn ld(e: u32) -> f32 { return ${f16 ? 'unpack2x16float(T[e >> 1u])[e & 1u]' : 'T[e]'}; }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  if (wid.x == 0u) {
    for (var d = lid; d < p.dim; d += 256u) {
      var s = 0.0;
      for (var k = 0u; k < L; k++) {
        let id = Tok[p.tok_off + k];
        if (id < p.rows) { s += ld(p.t_off + id * p.dim + d); }
      }
      H[p.h_off + d] = s / f32(L);
    }
    return;
  }
  let level = wid.x - 1u;
  if (level >= p.levels) { return; }
  let frame = State[p.f_idx];
  for (var i = lid; i < p.count; i += 256u) {
    Noise[p.n_off + level * p.count + i] = gumbel(sp.seed, frame, level, i);
  }
}
`;
  return buildDispatch(gpu, {
    label: a.label,
    code,
    bindings: ['uniform', 'uniform', 'read', 'read', 'rw', 'read', 'rw'],
    resources: [params, a.sampling.buffer, tb.resource, kb.resource, hb.resource, sb.resource, nb.resource],
    workgroups: [1 + (a.noise ? a.levels : 0)],
  });
}

// ---------------------------------------------------------------------------
// Fused sampler for one depth level

const SlParams = new ParamStruct('Params', {
  l_off: 'u32',
  start: 'u32',
  soft_cap: 'f32',
  t_off: 'u32',
  f_off: 'u32',
  x_off: 'u32',
  n_off: 'u32',
  tab_off: 'u32',
  tab_rows: 'u32',
  y_off: 'u32',
  c_idx: 'u32',
});

export interface SampleLevelArgs {
  label: string;
  /** f32 [count] raw logits of the level (soft-capped in place). */
  logits: Tensor;
  /** Unique id of index 0 (num_reserved + level * codebook). */
  start: number;
  softCap: number;
  params: SamplingParams;
  /** f32 [count] precomputed Gumbel noise of this level and frame. */
  noise: Tensor;
  tokens: Tensor;
  outIndex: number;
  forced: Tensor;
  indexOut: Tensor;
  /** Next level input: y = table[token] (f32 [rows, dim]). */
  next?: {table: Tensor; y: Tensor};
  /** Increment this counter at the end (last level). */
  advance?: Counter;
}

/**
 * Same result as `sample()` with soft cap, writeBack, forced and indexOut,
 * with the noise read from `noise` (bit-identical values), then gathers the
 * next level's input row and optionally advances the frame counter.
 */
export async function sampleLevel(gpu: Gpu, a: SampleLevelArgs): Promise<{dispatch: Dispatch; barriers: number}> {
  const count = numel(a.logits.shape);
  check(count % 256 === 0 || count <= 8192, a.label, 'count');
  const PER = Math.ceil(count / 256);
  const lb = bindBytes(gpu, a.logits);
  const tb = bindBytes(gpu, a.tokens);
  const fb = bindBytes(gpu, a.forced);
  const xb = bindBytes(gpu, a.indexOut);
  const nb = bindBytes(gpu, a.noise);
  const d = dummyTensor(gpu);
  const tab = bindBytes(gpu, a.next?.table ?? d);
  const yb = bindBytes(gpu, a.next?.y ?? dummyRwTensor(gpu, 1));
  const sb = bindBytes(gpu, a.advance?.state ?? dummyRwTensor(gpu, 2));
  const dim = a.next ? a.next.table.shape[1] : 0;
  const params = SlParams.createBuffer(gpu, {
    l_off: lb.byteOff / 4,
    start: a.start,
    soft_cap: a.softCap,
    t_off: tb.byteOff / 4 + a.outIndex,
    f_off: fb.byteOff / 4 + a.outIndex,
    x_off: xb.byteOff / 4 + a.outIndex,
    n_off: nb.byteOff / 4,
    tab_off: tab.byteOff / 4,
    tab_rows: a.next ? a.next.table.shape[0] : 0,
    y_off: yb.byteOff / 4,
    c_idx: a.advance ? sb.byteOff / 4 + a.advance.index : 0,
  }, `${a.label}.params`);
  const code = `${SlParams.wgsl}
${SamplingStruct.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<uniform> sp: Sampling;
@group(0) @binding(2) var<storage, read_write> L: array<f32>;
@group(0) @binding(3) var<storage, read_write> Tok: array<u32>;
@group(0) @binding(4) var<storage, read> Forced: array<i32>;
@group(0) @binding(5) var<storage, read_write> IdxOut: array<u32>;
@group(0) @binding(6) var<storage, read> Noise: array<f32>;
@group(0) @binding(7) var<storage, read> Tab: array<f32>;
@group(0) @binding(8) var<storage, read_write> Y: array<f32>;
@group(0) @binding(9) var<storage, read_write> State: array<u32>;
${WGSL_COMMON}
const WG: u32 = 256u;
const PER: u32 = ${PER}u;
const COUNT: u32 = ${count}u;
const DIM: u32 = ${dim}u;
${WGSL_TOPK}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var v: array<f32, ${PER}>;
  var valid: array<bool, ${PER}>;
  for (var j = 0u; j < PER; j++) {
    let i = lid + j * WG;
    valid[j] = i < COUNT;
    var l = -3.0e38;
    if (valid[j]) {
      l = L[p.l_off + i];
      l = p.soft_cap * safe_tanh(l / p.soft_cap);
      L[p.l_off + i] = l;
    }
    v[j] = l;
  }
  let greedy = sp.temperature <= 0.0 || sp.top_k == 1;
  let k = u32(clamp(sp.top_k, 1, i32(COUNT)));
  var thresh = 0u;
  if (!greedy && k < COUNT) { thresh = topk_threshold(&v, &valid, k, lid); }
  var best = -3.4e38;
  var besti = 0xffffffffu;
  for (var j = 0u; j < PER; j++) {
    let i = lid + j * WG;
    if (valid[j] && fkey(v[j]) >= thresh) {
      var s = v[j];
      if (!greedy) { s = s + sp.temperature * Noise[p.n_off + i]; }
      if (s > best) { best = s; besti = i; }
    }
  }
  let ri = argmax_wg(best, besti, lid);
  let idx = select(ri, 0u, ri == 0xffffffffu);
  var tok = i32(p.start + idx);
  let f = Forced[p.f_off];
  if (f >= 0) { tok = f; }
  if (lid == 0u) {
    Tok[p.t_off] = u32(tok);
    IdxOut[p.x_off] = u32(tok - i32(p.start));
    ${a.advance ? 'State[p.c_idx] = State[p.c_idx] + 1u;' : ''}
  }
  ${a.next ? `let row = u32(tok);
  for (var j = lid; j < DIM; j += WG) {
    Y[p.y_off + j] = select(0.0, Tab[p.tab_off + row * DIM + j], row < p.tab_rows);
  }` : ''}
}
`;
  const dispatch = await buildDispatch(gpu, {
    label: a.label,
    code,
    bindings: ['uniform', 'uniform', 'rw', 'rw', 'read', 'rw', 'read', 'read', 'rw', 'rw'],
    resources: [params, a.params.buffer, lb.resource, tb.resource, fb.resource, xb.resource, nb.resource, tab.resource, yb.resource, sb.resource],
    workgroups: [1],
  });
  return {dispatch, barriers: TOPK_BARRIERS};
}

/** Barriers of the top-k threshold search + argmax (sampled case). */
export const TOPK_BARRIERS = 1 + 8 + 2;

// ---------------------------------------------------------------------------
// Init-time: adapted embedding table T[v] = A @ E[v]

const AtParams = new ParamStruct('Params', {
  a_off: 'u32',
  s_off: 'u32',
  e_off: 'u32',
  o_off: 'u32',
  rows: 'u32',
  row0: 'u32',
});

/**
 * out[v, n] = sum_k A[n, k] * E[v, k] for v in [row0, row0 + 8 * workgroups).
 * A: MatWeight [N <= 1024, K]; E: f32 | f16 [V, K]; out f32 [V, N].
 */
export async function adaptTable(gpu: Gpu, a: {label: string; w: MatWeight; table: Tensor; out: Tensor; row0: number; rows: number}): Promise<Dispatch> {
  const w = a.w;
  const {N, K} = w;
  const [V, KE] = a.table.shape;
  check(KE === K && N % 4 === 0 && K % 256 === 0 && N <= 1024, a.label, 'shapes');
  const bpw = weightBpw(w.kind);
  const CH = (K * bpw) / 16;
  const wb = bindBytes(gpu, w.data);
  check(wb.byteOff % 16 === 0, a.label, 'weight alignment');
  const sc = w.kind === 'q8' ? bindBytes(gpu, w.scales!) : bindBytes(gpu, dummyTensor(gpu));
  const sUnit = w.kind === 'q8' ? DTYPE_BYTES[w.scales!.dtype] : 4;
  const eb = bindBytes(gpu, a.table);
  const ob = bindBytes(gpu, a.out);
  const eUnit = DTYPE_BYTES[a.table.dtype];
  const params = AtParams.createBuffer(gpu, {
    a_off: wb.byteOff / 16,
    s_off: sc.byteOff / sUnit,
    e_off: eb.byteOff / eUnit,
    o_off: ob.byteOff / 4,
    rows: V,
    row0: a.row0,
  }, `${a.label}.params`);
  const G = w.group ?? K;
  const wType = w.kind === 'f32' ? 'vec4<f32>' : 'vec4<u32>';
  const per = (16 / bpw) / 4; // vec4s per chunk
  const decode =
    w.kind === 'f32'
      ? 'dec[0] = c4;'
      : w.kind === 'f16'
        ? 'dec[0] = vec4<f32>(unpack2x16float(c4.x), unpack2x16float(c4.y)); dec[1] = vec4<f32>(unpack2x16float(c4.z), unpack2x16float(c4.w));'
        : `let sc = scale_at(p.s_off + n * ${K / G}u + (c * 16u) / ${G}u);
        dec[0] = i8x4(c4.x) * sc; dec[1] = i8x4(c4.y) * sc; dec[2] = i8x4(c4.z) * sc; dec[3] = i8x4(c4.w) * sc;`;
  const scaleFn =
    w.kind === 'q8' && w.scales!.dtype === 'f16'
      ? `@group(0) @binding(2) var<storage, read> Sc: array<u32>;
fn scale_at(i: u32) -> f32 { return unpack2x16float(Sc[i >> 1u])[i & 1u]; }`
      : `@group(0) @binding(2) var<storage, read> Sc: array<f32>;
fn scale_at(i: u32) -> f32 { return Sc[i]; }`;
  const f16 = a.table.dtype === 'f16';
  const RT = 8; // table rows per workgroup
  const KC = 256; // K chunk staged in workgroup memory
  const NPT = Math.ceil(N / 256);
  const code = `${AtParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> W: array<${wType}>;
${scaleFn}
@group(0) @binding(3) var<storage, read> E: array<${f16 ? 'u32' : 'f32'}>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
${WGSL_I8}
var<workgroup> es: array<vec4<f32>, ${(RT * KC) / 4}>;
fn lde(e: u32) -> f32 { return ${f16 ? 'unpack2x16float(E[e >> 1u])[e & 1u]' : 'E[e]'}; }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let v0 = p.row0 + wid.x * ${RT}u;
  var acc: array<array<f32, ${RT}>, ${NPT}>;
  for (var a = 0u; a < ${NPT}u; a++) { for (var r = 0u; r < ${RT}u; r++) { acc[a][r] = 0.0; } }
  for (var k0 = 0u; k0 < ${K}u; k0 += ${KC}u) {
    workgroupBarrier();
    for (var i = lid; i < ${RT * KC}u; i += 256u) {
      let r = i / ${KC}u;
      let v = v0 + r;
      var e = 0.0;
      if (v < p.rows) { e = lde(p.e_off + v * ${K}u + k0 + i % ${KC}u); }
      es[i / 4u][i % 4u] = e;
    }
    workgroupBarrier();
    for (var a = 0u; a < ${NPT}u; a++) {
      let n = lid + a * 256u;
      if (n < ${N}u) {
        for (var c = (k0 * ${bpw}u) / 16u; c < ((k0 + ${KC}u) * ${bpw}u) / 16u; c++) {
          let c4 = W[p.a_off + n * ${CH}u + c];
          var dec: array<vec4<f32>, ${per}>;
          ${decode}
          for (var q = 0u; q < ${per}u; q++) {
            let kk = (c * ${16 / bpw}u - k0) / 4u + q;
            for (var r = 0u; r < ${RT}u; r++) { acc[a][r] += dot(dec[q], es[r * ${KC / 4}u + kk]); }
          }
        }
      }
    }
  }
  for (var a = 0u; a < ${NPT}u; a++) {
    let n = lid + a * 256u;
    if (n < ${N}u) {
      for (var r = 0u; r < ${RT}u; r++) {
        let v = v0 + r;
        if (v < p.rows && v < p.row0 + ${a.rows}u) { O[p.o_off + v * ${N}u + n] = acc[a][r]; }
      }
    }
  }
}
`;
  return buildDispatch(gpu, {
    label: a.label,
    code,
    bindings: ['uniform', 'read', 'read', 'read', 'rw'],
    resources: [params, wb.resource, sc.resource, eb.resource, ob.resource],
    workgroups: [Math.ceil(a.rows / RT)],
  });
}
