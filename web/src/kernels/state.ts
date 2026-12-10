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
 * On-GPU step state: counters, ring-buffer writes and strided copies.
 *
 * All streaming state lives on the GPU. Dynamic positions (KV ring write
 * slot, valid length, RNG step, overlap-add parity) are derived from u32
 * counters in a `CounterSet` buffer, which the plan itself advances at the
 * end of every step with `advanceCounters()`. The CPU never has to write a
 * position; resetting the stream is `counters.reset()` + clearing state
 * buffers.
 */

import type {Gpu} from '../gpu/device.js';
import {bindView, createTensor, numel, type Tensor} from '../gpu/buffers.js';
import {ParamStruct} from '../gpu/params.js';
import {grid1d, type Dispatch} from '../gpu/plan.js';
import {buildDispatch, check, checkDtype, checkNoAlias, dummyTensor, type Counter} from './common.js';

/** Named u32 counters in one small GPU buffer. */
export class CounterSet {
  readonly state: Tensor;
  private readonly index = new Map<string, number>();

  constructor(private readonly gpu: Gpu, readonly names: string[], label = 'counters') {
    names.forEach((n, i) => this.index.set(n, i));
    this.state = createTensor(gpu, [Math.max(4, names.length)], 'u32', {label});
  }

  counter(name: string): Counter {
    const i = this.index.get(name);
    if (i === undefined) throw new Error(`CounterSet: no counter "${name}"`);
    return {state: this.state, index: i};
  }

  /** Sets counters (default all 0) via queue.writeBuffer. */
  reset(values: Record<string, number> = {}): void {
    const data = new Uint32Array(numel(this.state.shape));
    for (const [k, v] of Object.entries(values)) data[this.counter(k).index] = v;
    this.gpu.queue.writeBuffer(this.state.buffer, this.state.byteOffset, data);
  }
}

const AdvanceParams = new ParamStruct('Params', {off: 'u32', count: 'u32', by: 'u32'});

/**
 * state[i] += by, for each counter (they must be in the same CounterSet).
 * Put it at the end of the step plan.
 */
export async function advanceCounters(gpu: Gpu, counters: Counter[], by = 1, label = 'advance_counters'): Promise<Dispatch> {
  check(counters.length > 0, label, 'no counters');
  const st = counters[0].state;
  for (const c of counters) check(c.state.buffer === st.buffer && c.state.byteOffset === st.byteOffset, label, 'counters must share a CounterSet');
  const sb = bindView(gpu, st);
  const idx = createTensor(gpu, [Math.max(4, counters.length)], 'u32', {
    label: `${label}.idx`,
    init: new Uint32Array([...counters.map((c) => c.index), 0, 0, 0, 0].slice(0, Math.max(4, counters.length))),
  });
  const params = AdvanceParams.createBuffer(gpu, {off: sb.elemOffset, count: counters.length, by});
  const code = `${AdvanceParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> S: array<u32>;
@group(0) @binding(2) var<storage, read> Idx: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < p.count) { let k = p.off + Idx[gid.x]; S[k] = S[k] + p.by; }
}
`;
  return buildDispatch(gpu, {
    label,
    code,
    bindings: ['uniform', 'rw', 'read'],
    resources: [params, sb.resource, idx.buffer],
    workgroups: [Math.ceil(counters.length / 64)],
  });
}

const RingParams = new ParamStruct('Params', {
  width: 'u32',
  cap: 'u32',
  pos: 'u32',
  idx: 'u32',
  s0: 'u32',
  r0: 'u32',
  s1: 'u32',
  r1: 'u32',
  pairs: 'u32',
});

export interface RingWriteArgs {
  label?: string;
  /** One or two (src -> ring) pairs written in the same dispatch (K and V). */
  pairs: Array<{src: Tensor; ring: Tensor}>;
  /** Elements per slot. */
  width: number;
  capacity: number;
  /** Slot = (counter + staticPos) % capacity; counter omitted => staticPos. */
  counter?: Counter;
  staticPos?: number;
}

/** ring[slot * width + j] = src[j] for j < width. */
export async function ringWrite(gpu: Gpu, a: RingWriteArgs): Promise<Dispatch> {
  const op = `ringWrite(${a.label ?? ''})`;
  check(a.pairs.length === 1 || a.pairs.length === 2, op, '1 or 2 pairs');
  for (const pr of a.pairs) {
    checkDtype(pr.src, ['f32'], op, 'src');
    checkDtype(pr.ring, ['f32'], op, 'ring');
    check(numel(pr.src.shape) >= a.width, op, 'src smaller than width');
    check(numel(pr.ring.shape) >= a.width * a.capacity, op, 'ring smaller than capacity*width');
  }
  const pairs = a.pairs.length === 2 ? a.pairs : [a.pairs[0], a.pairs[0]];
  if (a.pairs.length === 2) check(pairs[0].ring.buffer !== pairs[1].ring.buffer, op, 'rings must be distinct buffers');
  checkNoAlias(op, pairs.map((x) => x.ring), pairs.map((x) => x.src));
  const st = a.counter?.state ?? dummyTensor(gpu);
  const sb = bindView(gpu, st);
  const b = pairs.map((pr) => ({s: bindView(gpu, pr.src), r: bindView(gpu, pr.ring)}));
  const params = RingParams.createBuffer(gpu, {
    width: a.width,
    cap: a.capacity,
    pos: a.staticPos ?? 0,
    idx: a.counter ? sb.elemOffset + a.counter.index : 0,
    s0: b[0].s.elemOffset,
    r0: b[0].r.elemOffset,
    s1: b[1].s.elemOffset,
    r1: b[1].r.elemOffset,
    pairs: a.pairs.length,
  });
  const code = `${RingParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> State: array<u32>;
@group(0) @binding(2) var<storage, read> S0: array<f32>;
@group(0) @binding(3) var<storage, read_write> R0: array<f32>;
@group(0) @binding(4) var<storage, read> S1: array<f32>;
@group(0) @binding(5) var<storage, read_write> R1: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j >= p.width) { return; }
  let slot = (${a.counter ? 'State[p.idx]' : '0u'} + p.pos) % p.cap;
  R0[p.r0 + slot * p.width + j] = S0[p.s0 + j];
  if (p.pairs > 1u) { R1[p.r1 + slot * p.width + j] = S1[p.s1 + j]; }
}
`;
  // With one pair, the second pair's bindings must still be valid: reuse the
  // first source (read-only aliasing is fine) and a scratch rw buffer.
  const single = a.pairs.length === 1;
  const d = single ? bindView(gpu, createTensor(gpu, [4], 'f32', {label: `${op}.unused`})) : null;
  return buildDispatch(gpu, {
    label: a.label ?? 'ring_write',
    code,
    bindings: ['uniform', 'read', 'read', 'rw', 'read', 'rw'],
    resources: [
      params,
      sb.resource,
      b[0].s.resource,
      b[0].r.resource,
      single ? b[0].s.resource : b[1].s.resource,
      single ? d!.resource : b[1].r.resource,
    ],
    workgroups: [Math.ceil(a.width / 256)],
  });
}

const Copy2dParams = new ParamStruct('Params', {
  rows: 'u32',
  cols: 'u32',
  s_off: 'u32',
  s_stride: 'u32',
  d_off: 'u32',
  d_stride: 'u32',
});

export interface Copy2dArgs {
  label?: string;
  src: Tensor;
  dst: Tensor;
  rows: number;
  cols: number;
  /** Element strides between rows. Default cols. */
  srcStride?: number;
  dstStride?: number;
  accumulate?: boolean;
}

/**
 * dst[r * dstStride + c] (+)= src[r * srcStride + c]. Slices, concats,
 * shifting a time-history window, interleaving: any strided 2-D copy.
 * src and dst must be different buffers (use two buffers to shift in place).
 */
export async function copy2d(gpu: Gpu, a: Copy2dArgs): Promise<Dispatch> {
  const op = `copy2d(${a.label ?? ''})`;
  check(a.src.dtype === a.dst.dtype, op, 'dtype mismatch');
  check(a.src.dtype !== 'f16', op, 'f16 not supported');
  const ss = a.srcStride ?? a.cols;
  const ds = a.dstStride ?? a.cols;
  check(numel(a.src.shape) >= (a.rows - 1) * ss + a.cols, op, 'src too small');
  check(numel(a.dst.shape) >= (a.rows - 1) * ds + a.cols, op, 'dst too small');
  checkNoAlias(op, [a.dst], [a.src]);
  const sb = bindView(gpu, a.src);
  const db = bindView(gpu, a.dst);
  const params = Copy2dParams.createBuffer(gpu, {
    rows: a.rows,
    cols: a.cols,
    s_off: sb.elemOffset,
    s_stride: ss,
    d_off: db.elemOffset,
    d_stride: ds,
  });
  const T = a.src.dtype;
  const code = `${Copy2dParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> S: array<${T}>;
@group(0) @binding(2) var<storage, read_write> D: array<${T}>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.x + gid.y * nwg.x * 256u;
  if (i >= p.rows * p.cols) { return; }
  let r = i / p.cols;
  let c = i % p.cols;
  let di = p.d_off + r * p.d_stride + c;
  let v = S[p.s_off + r * p.s_stride + c];
  ${a.accumulate ? 'D[di] = D[di] + v;' : 'D[di] = v;'}
}
`;
  return buildDispatch(gpu, {
    label: a.label ?? 'copy2d',
    code,
    bindings: ['uniform', 'read', 'rw'],
    resources: [params, sb.resource, db.resource],
    workgroups: grid1d(gpu, Math.ceil((a.rows * a.cols) / 256)),
  });
}
