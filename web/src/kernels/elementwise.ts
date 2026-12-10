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
 * Generic fused elementwise kernel from a WGSL expression.
 *
 *   await elementwise(gpu, {
 *     n: 1024, out: h,
 *     inputs: {a: x, b: {t: bias, mod: 256}},   // b broadcast along rows
 *     consts: {s: 0.5},
 *     expr: 'o + s * act_gelu(a + b)',          // o = current output value
 *   });
 *
 * For each i < n:  out[i] = expr, where each input `name` is
 *   name = in[(i / div) % mod]   (div default 1, mod default "no wrap")
 * converted to f32; `o` is the current value of out[i] (so `o + a` is an
 * in-place residual add), `i` is the u32 index, and every key of `consts` is
 * an f32 uniform. All functions in WGSL_COMMON (act_gelu, act_elu, safe_tanh,
 * softplus, ...) are available. If `out` is u32/i32 the result is converted.
 *
 * An input may be the same view as `out` (same buffer, offset and shape): it
 * is then read through the output binding. Any other aliasing of the output
 * buffer is rejected (WebGPU forbids read + read_write bindings of a buffer).
 */

import type {Gpu} from '../gpu/device.js';
import {bindView, numel, type Tensor} from '../gpu/buffers.js';
import {ParamStruct, type ScalarType} from '../gpu/params.js';
import {grid1d, type Dispatch} from '../gpu/plan.js';
import {WGSL_COMMON, buildDispatch, check, wgslLoader} from './common.js';

export type ElementwiseInput = Tensor | {t: Tensor; div?: number; mod?: number};

export interface ElementwiseArgs {
  label?: string;
  n?: number;
  out: Tensor;
  expr: string;
  inputs?: Record<string, ElementwiseInput>;
  consts?: Record<string, number>;
}

const WG = 256;
const RESERVED = new Set(['i', 'o', 'p', 'n', 'wg', 'wid', 'nwg', 'lid']);

export async function elementwise(gpu: Gpu, a: ElementwiseArgs): Promise<Dispatch> {
  const op = `elementwise(${a.label ?? a.expr})`;
  const n = a.n ?? numel(a.out.shape);
  check(n <= numel(a.out.shape), op, `n=${n} exceeds output size ${numel(a.out.shape)}`);
  const inputs = Object.entries(a.inputs ?? {}).map(([name, v]) => {
    const spec = 'buffer' in v ? {t: v} : v;
    check(/^[a-z_][a-z0-9_]*$/i.test(name) && !RESERVED.has(name), op, `bad input name "${name}"`);
    return {name, t: spec.t, div: spec.div ?? 1, mod: spec.mod ?? 0xffffffff};
  });
  const consts = Object.entries(a.consts ?? {});
  for (const [c] of consts) check(/^[a-z_][a-z0-9_]*$/i.test(c) && !RESERVED.has(c), op, `bad const name "${c}"`);

  const fields: Record<string, ScalarType> = {n: 'u32', o_off: 'u32'};
  for (const inp of inputs) {
    fields[`${inp.name}_off`] = 'u32';
    fields[`${inp.name}_div`] = 'u32';
    fields[`${inp.name}_mod`] = 'u32';
  }
  for (const [c] of consts) fields[`c_${c}`] = 'f32';
  const P = new ParamStruct('Params', fields);

  const ob = bindView(gpu, a.out);
  const values: Record<string, number> = {n, o_off: ob.elemOffset};
  const bindings: Array<'uniform' | 'read' | 'rw'> = ['uniform', 'rw'];
  const resources: Array<GPUBufferBinding | GPUBuffer> = [];
  const decls: string[] = [];
  const loads: string[] = [];
  let binding = 2;
  for (const inp of inputs) {
    const sameAsOut =
      inp.t.buffer === a.out.buffer && inp.t.byteOffset === a.out.byteOffset && inp.t.dtype === a.out.dtype;
    if (inp.t.buffer === a.out.buffer && !sameAsOut) {
      throw new Error(`${op}: input "${inp.name}" aliases the output buffer at a different offset`);
    }
    if (sameAsOut) {
      values[`${inp.name}_off`] = 0;
      loads.push(`let ${inp.name} = o;`);
    } else {
      const b = bindView(gpu, inp.t);
      values[`${inp.name}_off`] = b.elemOffset;
      decls.push(wgslLoader(`in_${inp.name}`, binding++, inp.t.dtype, 1));
      bindings.push('read');
      resources.push(b.resource);
      loads.push(
        `let ${inp.name} = ld_in_${inp.name}(p.${inp.name}_off + ((i / p.${inp.name}_div) % p.${inp.name}_mod));`,
      );
    }
    values[`${inp.name}_div`] = inp.div;
    values[`${inp.name}_mod`] = inp.mod;
  }
  for (const [c, v] of consts) {
    values[`c_${c}`] = v;
    loads.push(`let ${c} = p.c_${c};`);
  }
  const outType = a.out.dtype === 'f32' ? 'f32' : a.out.dtype === 'u32' ? 'u32' : a.out.dtype === 'i32' ? 'i32' : null;
  check(outType, op, `unsupported output dtype ${a.out.dtype}`);
  const oLoad = outType === 'f32' ? 'Out[p.o_off + i]' : `f32(Out[p.o_off + i])`;
  const code = `${P.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> Out: array<${outType}>;
${decls.join('\n')}
${WGSL_COMMON}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.x + gid.y * nwg.x * ${WG}u;
  if (i >= p.n) { return; }
  let o = ${oLoad};
  ${loads.join('\n  ')}
  Out[p.o_off + i] = ${outType === 'f32' ? `(${a.expr})` : `${outType}(${a.expr})`};
}
`;
  const params = P.createBuffer(gpu, values, `${op}.params`);
  return buildDispatch(gpu, {
    label: a.label ?? 'elementwise',
    code,
    bindings,
    resources: [params, ob.resource, ...resources],
    workgroups: grid1d(gpu, Math.ceil(n / WG)),
  });
}

/** out = a + b (n elements). */
export function add(gpu: Gpu, out: Tensor, x: Tensor, y: Tensor, label = 'add') {
  return elementwise(gpu, {label, out, inputs: {a: x, b: y}, expr: 'a + b'});
}

/** out = out + x (in-place residual add). */
export function addInPlace(gpu: Gpu, out: Tensor, x: Tensor, label = 'add_inplace') {
  return elementwise(gpu, {label, out, inputs: {a: x}, expr: 'o + a'});
}

/** out = x * s. */
export function scale(gpu: Gpu, out: Tensor, x: Tensor, s: number, label = 'scale') {
  return elementwise(gpu, {label, out, inputs: {a: x}, consts: {s}, expr: 'a * s'});
}

/** out = value for every element. */
export function fill(gpu: Gpu, out: Tensor, value: number, label = 'fill') {
  return elementwise(gpu, {label, out, consts: {v: value}, expr: 'v'});
}
