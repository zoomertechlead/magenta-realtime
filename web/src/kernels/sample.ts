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
 * On-GPU logits post-processing and sampling, so the 12 depth levels chain
 * without a CPU round trip. One workgroup (256 threads), result written to a
 * u32 token buffer that the next level's `embed()` reads.
 *
 * Mirrors magenta_rt/jax/depthformer.py `_sample_categorical_with_temperature`:
 *   l = logits[start : start + count]           (the valid range of this level:
 *        start = num_reserved + level * codebook_size, count = codebook_size;
 *        everything outside the valid range is masked in the reference, so
 *        computing only these logits is equivalent)
 *   l = softCap * tanh(l / softCap)             (MultivariateDecoder soft_cap_logits=30)
 *   l = l + cfg * (l - uncond)                  (optional classifier-free guidance)
 *   top-k: keep l >= (k-th largest l), others -> -inf   (k <= 0 or k >= count: off;
 *        ties at the threshold are kept, like the reference)
 *   token = argmax(l + temperature * gumbel)     (Gumbel-max; temperature 0 => argmax;
 *        ties -> lowest index, like jnp.argmax)
 *   tokens[outIndex] = start + idx + outAdd       (full-vocabulary id by default;
 *        outAdd = -start gives the in-level code)
 *
 * The Gumbel noise comes from a counter-based hash RNG:
 *   u = rand_uniform(seed, counter + stepAdd, salt, idx) in (0, 1)
 *   gumbel = -log(-log(u))
 * where `seed`, `temperature`, `topK` (and `cfgScale`) come from a
 * `SamplingParams` ParamBlock the CPU may change between steps, `counter`
 * is GPU state (frame index) and `salt` is static (e.g. the RVQ level). The
 * random stream therefore differs from JAX's threefry; it is bit-identical to
 * `sampleRef()` in src/testing/ref.ts.
 *
 * top-k threshold: exact k-th largest value by a 32-step bitwise search on
 * order-preserving u32 keys (count(key >= candidate) >= k), no sorting.
 */

import type {Gpu} from '../gpu/device.js';
import {bindView, numel, type Tensor} from '../gpu/buffers.js';
import {ParamBlock, ParamStruct} from '../gpu/params.js';
import type {Dispatch} from '../gpu/plan.js';
import {
  WGSL_COMMON,
  WGSL_RNG,
  buildDispatch,
  check,
  checkDtype,
  checkNoAlias,
  dummyTensor,
  type Counter,
} from './common.js';

/** Runtime sampling parameters (uniform, CPU-updatable between steps). */
export const SamplingStruct = new ParamStruct('Sampling', {
  temperature: 'f32',
  top_k: 'i32',
  seed: 'u32',
  cfg_scale: 'f32',
});

export type SamplingParams = ParamBlock<typeof SamplingStruct.fields>;

export function createSamplingParams(
  gpu: Gpu,
  init: {temperature?: number; topK?: number; seed?: number; cfgScale?: number} = {},
): SamplingParams {
  return new ParamBlock(gpu, SamplingStruct, {
    temperature: init.temperature ?? 1,
    top_k: init.topK ?? 0,
    seed: init.seed ?? 0,
    cfg_scale: init.cfgScale ?? 0,
  }, 'sampling');
}

const SampleParams = new ParamStruct('Params', {
  l_off: 'u32',
  u_off: 'u32',
  count: 'u32',
  start: 'u32',
  soft_cap: 'f32',
  t_off: 'u32',
  out_add: 'i32',
  s_idx: 'u32',
  step_add: 'u32',
  salt: 'u32',
});

export interface SampleArgs {
  label?: string;
  /** Full logits vector; the kernel reads [start, start+count). */
  logits: Tensor;
  /** Optional unconditional logits (same layout) for CFG. */
  uncond?: Tensor;
  start?: number;
  count?: number;
  /** Logits tensor holds only the range (start is then only added to the id). */
  logitsAreRange?: boolean;
  softCap?: number;
  params: SamplingParams;
  /** Frame counter for the RNG stream (optional; else step = stepAdd). */
  counter?: Counter;
  stepAdd?: number;
  /** Static RNG salt, e.g. the RVQ level. */
  salt?: number;
  tokens: Tensor; // u32 | i32
  outIndex?: number;
  /** Added to start + idx before writing. Default 0 (full-vocab id). */
  outAdd?: number;
}

const WG = 256;

export async function sample(gpu: Gpu, a: SampleArgs): Promise<Dispatch> {
  const op = `sample(${a.label ?? ''})`;
  checkDtype(a.logits, ['f32'], op, 'logits');
  checkDtype(a.tokens, ['u32', 'i32'], op, 'tokens');
  const start = a.start ?? 0;
  const count = a.count ?? numel(a.logits.shape) - (a.logitsAreRange ? 0 : start);
  const lstart = a.logitsAreRange ? 0 : start;
  check(count > 0 && count <= WG * 32, op, `count must be 1..${WG * 32}`);
  check(numel(a.logits.shape) >= lstart + count, op, 'logits too small for range');
  check(numel(a.tokens.shape) > (a.outIndex ?? 0), op, 'outIndex out of range');
  if (a.uncond) check(numel(a.uncond.shape) >= lstart + count, op, 'uncond too small');
  checkNoAlias(op, [a.tokens], [a.logits, ...(a.uncond ? [a.uncond] : [])]);
  const d = dummyTensor(gpu);
  const lb = bindView(gpu, a.logits);
  const ub = bindView(gpu, a.uncond ?? d);
  const tb = bindView(gpu, a.tokens);
  const sb = bindView(gpu, a.counter?.state ?? d);
  const params = SampleParams.createBuffer(gpu, {
    l_off: lb.elemOffset + lstart,
    u_off: ub.elemOffset + lstart,
    count,
    start,
    soft_cap: a.softCap ?? 0,
    t_off: tb.elemOffset + (a.outIndex ?? 0),
    out_add: a.outAdd ?? 0,
    s_idx: a.counter ? sb.elemOffset + a.counter.index : 0,
    step_add: a.stepAdd ?? 0,
    salt: a.salt ?? 0,
  });
  const per = Math.ceil(count / WG);
  const code = sampleCode({
    per,
    softCap: !!a.softCap,
    cfg: !!a.uncond,
    counter: !!a.counter,
    tokType: a.tokens.dtype as 'u32' | 'i32',
  });
  return buildDispatch(gpu, {
    label: a.label ?? 'sample',
    code,
    bindings: ['uniform', 'uniform', 'read', 'read', 'rw', 'read'],
    resources: [params, a.params.buffer, lb.resource, ub.resource, tb.resource, sb.resource],
    workgroups: [1],
  });
}

/** argmax over [start, start+count) -> tokens[outIndex] (= sample at T=0). */
export async function argmax(
  gpu: Gpu,
  a: Omit<SampleArgs, 'params' | 'counter' | 'stepAdd' | 'salt'>,
): Promise<Dispatch> {
  const params = createSamplingParams(gpu, {temperature: 0, topK: 0});
  params.flush();
  return sample(gpu, {...a, params, label: a.label ?? 'argmax'});
}

function sampleCode(o: {per: number; softCap: boolean; cfg: boolean; counter: boolean; tokType: 'u32' | 'i32'}): string {
  const P = o.per;
  return `${SampleParams.wgsl}
${SamplingStruct.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<uniform> sp: Sampling;
@group(0) @binding(2) var<storage, read> L: array<f32>;
@group(0) @binding(3) var<storage, read> U: array<f32>;
@group(0) @binding(4) var<storage, read_write> Tok: array<${o.tokType}>;
@group(0) @binding(5) var<storage, read> State: array<u32>;
${WGSL_COMMON}
${WGSL_RNG}
const PER: u32 = ${P}u;
var<workgroup> cnt: atomic<u32>;
var<workgroup> rv: array<f32, ${WG}>;
var<workgroup> ri: array<u32, ${WG}>;
// Order-preserving map f32 -> u32 (larger float => larger key).
fn fkey(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}
@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) lid: u32) {
  var v: array<f32, ${P}>;
  var valid: array<bool, ${P}>;
  for (var j = 0u; j < PER; j++) {
    let i = lid + j * ${WG}u;
    valid[j] = i < p.count;
    var l = -3.0e38;
    if (valid[j]) {
      l = L[p.l_off + i];
      ${o.softCap ? 'l = p.soft_cap * safe_tanh(l / p.soft_cap);' : ''}
      ${
        o.cfg
          ? `var u = U[p.u_off + i];
      ${o.softCap ? 'u = p.soft_cap * safe_tanh(u / p.soft_cap);' : ''}
      l = l + sp.cfg_scale * (l - u);`
          : ''
      }
    }
    v[j] = l;
  }
  // ---- top-k threshold (exact k-th largest key) ----
  let k = sp.top_k;
  var thresh = 0u;
  if (k > 0 && u32(k) < p.count) {
    for (var bit = 31i; bit >= 0; bit--) {
      let cand = thresh | (1u << u32(bit));
      if (lid == 0u) { atomicStore(&cnt, 0u); }
      workgroupBarrier();
      var c = 0u;
      for (var j = 0u; j < PER; j++) { if (valid[j] && fkey(v[j]) >= cand) { c++; } }
      if (c > 0u) { atomicAdd(&cnt, c); }
      workgroupBarrier();
      let total = atomicLoad(&cnt);
      workgroupBarrier();
      if (total >= u32(k)) { thresh = cand; }
    }
  }
  // ---- Gumbel-max ----
  let step = ${o.counter ? 'State[p.s_idx] + ' : ''}p.step_add;
  var best = -3.4e38;
  var besti = 0xffffffffu;
  for (var j = 0u; j < PER; j++) {
    let i = lid + j * ${WG}u;
    if (valid[j] && fkey(v[j]) >= thresh) {
      var s = v[j];
      if (sp.temperature > 0.0) {
        let u = rand_uniform(sp.seed, step, p.salt, i);
        s += sp.temperature * (-log(-log(u)));
      }
      if (s > best) { best = s; besti = i; }
    }
  }
  rv[lid] = best;
  ri[lid] = besti;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s >>= 1u) {
    if (lid < s) {
      let ov = rv[lid + s];
      let oi = ri[lid + s];
      if (ov > rv[lid] || (ov == rv[lid] && oi < ri[lid])) { rv[lid] = ov; ri[lid] = oi; }
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let idx = select(ri[0], 0u, ri[0] == 0xffffffffu);
    Tok[p.t_off] = ${o.tokType}(i32(p.start + idx) + p.out_add);
  }
}
`;
}
