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
 * Embedding gather / gather-sum with per-channel id offsets.
 *
 *   out[r, :] = scale * sum_{c < C} table[id'(r, c), :]   (+ out[r, :] if accumulate)
 *   id(r, c)  = ids[r * C + c]  (u32 or i32, read on the GPU: may be tokens
 *               written by the sampler in the same plan)
 *   id'       = id + channelOffsets[c]   unless id < reservedBelow
 *
 * This covers, for mrt2_small:
 *  - decoder `decoder_embedding` of a frame: C=12 full-vocab ids, mean over
 *    levels and * sqrt(1024): scale = sqrt(1024) / 12 (no offsets);
 *  - depth step input: C=1, scale = sqrt(1024);
 *  - encoder `MultiChannelEmbedding` (regular_embedder): per-channel offsets
 *    = cumulative vocab sizes, reservedBelow = num_reserved_embeddings,
 *    mean reduction (scale = 1/C);
 *  - musiccoca `mulan_dequantizer` (+ offset i * per_rvq_vocab, sum);
 *  - codec RVQ de-quantization: table [64*1024, 256], offsets q*1024.
 * Ids outside [0, numRows) contribute zero (no out-of-bounds reads).
 * `table` may be f32 or f16.
 */

import type {Gpu} from '../gpu/device.js';
import {bindView, createTensor, numel, type Tensor} from '../gpu/buffers.js';
import {ParamStruct} from '../gpu/params.js';
import {grid1d, type Dispatch} from '../gpu/plan.js';
import {buildDispatch, check, checkDtype, checkNoAlias, wgslLoader} from './common.js';

const EmbedParams = new ParamStruct('Params', {
  rows: 'u32',
  channels: 'u32',
  dim: 'u32',
  num_rows: 'u32',
  t_off: 'u32',
  ids_off: 'u32',
  ids_stride: 'u32',
  o_off: 'u32',
  o_stride: 'u32',
  reserved: 'u32',
  scale: 'f32',
});

export interface EmbedArgs {
  label?: string;
  table: Tensor; // [numRows, dim]
  ids: Tensor; // u32 | i32
  out: Tensor;
  /** Ids per output row (C). Default 1. */
  channels?: number;
  rows?: number;
  /** Element stride between rows of ids (default C) / out (default dim). */
  idsStride?: number;
  outStride?: number;
  /** Static per-channel offsets added to ids (length C). */
  channelOffsets?: number[];
  /** Ids below this value are not offset (MultiChannelEmbedding reserved). */
  reservedBelow?: number;
  scale?: number;
  accumulate?: boolean;
}

export async function embed(gpu: Gpu, a: EmbedArgs): Promise<Dispatch> {
  const op = `embed(${a.label ?? a.table.label ?? ''})`;
  checkDtype(a.table, ['f32', 'f16'], op, 'table');
  checkDtype(a.ids, ['u32', 'i32'], op, 'ids');
  checkDtype(a.out, ['f32'], op, 'out');
  check(a.table.shape.length === 2, op, 'table must be 2-D [rows, dim]');
  const [numRows, D] = a.table.shape;
  const C = a.channels ?? 1;
  const R = a.rows ?? 1;
  const idsStride = a.idsStride ?? C;
  const outStride = a.outStride ?? D;
  check(numel(a.ids.shape) >= (R - 1) * idsStride + C, op, 'ids too small');
  check(numel(a.out.shape) >= (R - 1) * outStride + D, op, 'out too small');
  checkNoAlias(op, [a.out], [a.table, a.ids]);
  const offs = a.channelOffsets ?? new Array(C).fill(0);
  check(offs.length === C, op, 'channelOffsets length must equal channels');
  const offT = createTensor(gpu, [Math.max(C, 4)], 'u32', {
    label: `${op}.offsets`,
    init: new Uint32Array([...offs, 0, 0, 0, 0].slice(0, Math.max(C, 4))),
  });
  const tb = bindView(gpu, a.table);
  const ib = bindView(gpu, a.ids);
  const ob = bindView(gpu, a.out);
  const params = EmbedParams.createBuffer(gpu, {
    rows: R,
    channels: C,
    dim: D,
    num_rows: numRows,
    t_off: tb.elemOffset,
    ids_off: ib.elemOffset,
    ids_stride: idsStride,
    o_off: ob.elemOffset,
    o_stride: outStride,
    reserved: a.reservedBelow ?? 0,
    scale: a.scale ?? 1,
  });
  const code = `${EmbedParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
${wgslLoader('T', 1, a.table.dtype, 1)}
@group(0) @binding(2) var<storage, read> Ids: array<${a.ids.dtype}>;
@group(0) @binding(3) var<storage, read> Offs: array<u32>;
@group(0) @binding(4) var<storage, read_write> Out: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.x + gid.y * nwg.x * 256u;
  if (i >= p.rows * p.dim) { return; }
  let r = i / p.dim;
  let d = i % p.dim;
  var acc = 0.0;
  for (var c = 0u; c < p.channels; c++) {
    let raw = i32(Ids[p.ids_off + r * p.ids_stride + c]);
    if (raw < 0) { continue; }
    var id = u32(raw);
    if (id >= p.reserved) { id += Offs[c]; }
    if (id < p.num_rows) { acc += ld_T(p.t_off + id * p.dim + d); }
  }
  let oi = p.o_off + r * p.o_stride + d;
  ${a.accumulate ? 'Out[oi] = Out[oi] + acc * p.scale;' : 'Out[oi] = acc * p.scale;'}
}
`;
  return buildDispatch(gpu, {
    label: a.label ?? 'embed',
    code,
    bindings: ['uniform', 'read', 'read', 'read', 'rw'],
    resources: [params, tb.resource, ib.resource, offT.buffer, ob.resource],
    workgroups: grid1d(gpu, Math.ceil((R * D) / 256)),
  });
}
