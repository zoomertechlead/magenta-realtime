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
 * The sampling definition is the web spec in web/tools/depthformer_golden.py
 * (section 6, `sample_level`), which keeps the JAX semantics of
 * magenta_rt/jax/depthformer.py `_sample_categorical_with_temperature` and
 * replaces JAX's PRNG by a counter-based hash:
 *   l = logits[start : start + count]           (the valid range of this level:
 *        start = num_reserved + level * codebook_size, count = codebook_size;
 *        everything outside the valid range is masked in the reference, so
 *        computing only these logits is equivalent)
 *   l = softCap * tanh(l / softCap)             (optional; MultivariateDecoder soft cap 30)
 *   l = l + cfg * (l - uncond)                  (optional classifier-free guidance)
 *   greedy (temperature <= 0 or top_k == 1):  idx = argmax_i l_i, lowest i on ties
 *   otherwise:
 *     k = clamp(top_k, 1, count); keep i with l_i >= (k-th largest l), ties kept
 *        (top_k >= count keeps everything; top_k <= 0 behaves as k = 1)
 *     idx = argmax_{i kept} (l_i + temperature * G_i), lowest i on exact ties
 *   tokens[outIndex] = start + idx + outAdd      (full-vocabulary id by default;
 *        outAdd = -start gives the in-level code)
 *
 * Gumbel noise G_i (bit-identical inputs to the golden model, see
 * `WGSL_GUMBEL` and `gumbelRef()` / `hashUniformRef()` in testing/ref.ts):
 *   h = pcg4d(seed, step, salt, i).x,  step = counter + stepAdd (the frame),
 *        salt = the RVQ level
 *   u = (f32(h >> 9) + 0.5) * 2^-23            exact in f32, u in (0, 1)
 *   E = -log(u) (u < 0.5) or 2 atanh(z) by an 8-term odd series in
 *        z = (1-u)/(1+(1-u)) (u >= 0.5)        (accurate -log(u) near u = 1)
 *   G = -log(E)
 * `seed`, `temperature`, `topK` (and `cfgScale`) come from a `SamplingParams`
 * ParamBlock the CPU may change between steps; `counter` is GPU state.
 * h and u are bit-exact vs the golden model; E and G differ by a few ulp
 * (WGSL log is not correctly rounded, FMA contraction), so a draw can differ
 * from the golden model only when the two best scores are within ~1e-6.
 *
 * Model-specific extras (all optional, used by the Depthformer):
 *  - `forced`: i32 buffer; if forced[forcedIndex] >= 0 it replaces the
 *    written token (teacher forcing: the forced token is emitted and fed back).
 *  - `indexOut`: also writes (token - start) to indexOut[outIndex] (the codec
 *    index of the final, possibly forced, token; requires outAdd = 0).
 *  - `writeBack`: writes the processed logits (after soft cap and CFG) back
 *    over the input range, so tests and debugging see what the draw saw.
 *
 * top-k threshold: exact k-th largest value on order-preserving u32 keys,
 * no sorting: an MSB-first radix search, 4 bits per round (8 rounds), where
 * each round histograms the keys that share the threshold's prefix by their
 * next digit (workgroup atomics, triple-buffered so a round needs a single
 * barrier) and keeps the largest digit d with count(key >= prefix|d) >= k.
 * Then a two-level (16 x 16) argmax. 11 workgroup barriers in total
 * (previously a 1-bit-per-round search: 3 barriers x 32 rounds + an 8-level
 * tree). Counts are exact integers and the argmax is an order-independent
 * (max value, lowest index) reduction, so results are unchanged.
 */

import type {Gpu} from '../gpu/device.js';
import {bindView, numel, type Tensor} from '../gpu/buffers.js';
import {ParamBlock, ParamStruct} from '../gpu/params.js';
import type {Dispatch} from '../gpu/plan.js';
import {
  WGSL_COMMON,
  buildDispatch,
  check,
  checkDtype,
  checkNoAlias,
  dummyRwTensor,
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

/** topK: see file comment (>= count disables top-k; 1 = greedy). Default 0x7fffffff (off). */
export function createSamplingParams(
  gpu: Gpu,
  init: {temperature?: number; topK?: number; seed?: number; cfgScale?: number} = {},
): SamplingParams {
  return new ParamBlock(gpu, SamplingStruct, {
    temperature: init.temperature ?? 1,
    top_k: init.topK ?? 0x7fffffff,
    seed: init.seed ?? 0,
    cfg_scale: init.cfgScale ?? 0,
  }, 'sampling');
}

/** f32 coefficients 1/(2n+1), n = 0..7, of the atanh series (golden ATANH_COEFFS). */
export const ATANH_COEFFS: readonly number[] = Array.from({length: 8}, (_, n) => Math.fround(1 / (2 * n + 1)));

/**
 * WGSL: golden-spec noise (depthformer_golden.py section 6). `pcg4d`,
 * `hash_uniform(seed, frame, level, i)`, `neg_log_uniform(u)` and
 * `gumbel(seed, frame, level, i)`.
 */
export const WGSL_GUMBEL = /* wgsl */ `
fn pcg4d(vin: vec4<u32>) -> vec4<u32> {
  var v = vin * 1664525u + vec4<u32>(1013904223u);
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  v = v ^ (v >> vec4<u32>(16u));
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  return v;
}
fn hash_uniform(seed: u32, frame: u32, level: u32, i: u32) -> f32 {
  let h = pcg4d(vec4<u32>(seed, frame, level, i)).x;
  return (f32(h >> 9u) + 0.5) * 1.1920928955078125e-7;
}
// -log(u), accurate in relative terms for u in (0, 1).
fn neg_log_uniform(u: f32) -> f32 {
  if (u < 0.5) { return -log(u); }
  let v = 1.0 - u;
  let z = v / (2.0 - v);
  let z2 = z * z;
  var s = ${ATANH_COEFFS[7]};
${[6, 5, 4, 3, 2, 1, 0].map((n) => `  s = s * z2 + ${ATANH_COEFFS[n]};`).join('\n')}
  return 2.0 * z * s;
}
fn gumbel(seed: u32, frame: u32, level: u32, i: u32) -> f32 {
  return -log(neg_log_uniform(hash_uniform(seed, frame, level, i)));
}
`;

/**
 * WGSL: top-k threshold search and workgroup argmax shared by the sampling
 * kernels. Needs `const WG: u32 = 256u;` and `const PER: u32` (values per
 * thread, element i = lid + j * WG) declared by the including shader.
 *   fkey(x)                          order-preserving f32 -> u32 key
 *   topk_threshold(&v, &valid, k, lid) -> exact k-th largest key (k < count)
 *   argmax_wg(value, index, lid)     -> index of the max value (lowest index on ties)
 * Both functions contain barriers: call them in uniform control flow.
 */
export const WGSL_TOPK = /* wgsl */ `
var<workgroup> hist: array<atomic<u32>, 192>;
var<workgroup> rv: array<f32, 256>;
var<workgroup> ri: array<u32, 256>;
var<workgroup> rv2: array<f32, 16>;
var<workgroup> ri2: array<u32, 16>;
// Order-preserving map f32 -> u32 (larger float => larger key).
fn fkey(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}
// Largest t with count(key >= t) >= k, MSB first, one 4-bit digit per round.
// hist = 3 rotating buffers x 4 copies (lid % 4, less contention) x 16 bins;
// round r fills buffer r % 3 and clears buffer (r + 1) % 3, whose last
// readers (round r - 2) are separated from the clear by round r - 1's barrier.
fn topk_threshold(v: ptr<function, array<f32, PER>>, valid: ptr<function, array<bool, PER>>, k: u32, lid: u32) -> u32 {
  if (lid < 64u) { atomicStore(&hist[lid], 0u); }
  workgroupBarrier();
  var thresh = 0u;
  let copy = (lid & 3u) * 16u;
  for (var r = 0u; r < 8u; r++) {
    let shift = 28u - 4u * r;
    let hb = (r % 3u) * 64u;
    var hi_mask = 0u;
    if (r > 0u) { hi_mask = 0xffffffffu << (shift + 4u); }
    let hi_t = thresh & hi_mask;
    for (var j = 0u; j < PER; j++) {
      if ((*valid)[j]) {
        let key = fkey((*v)[j]);
        let hi_k = key & hi_mask;
        var m = 0u;
        if (hi_k > hi_t) { m = 15u; } else if (hi_k == hi_t) { m = (key >> shift) & 15u; }
        if (m > 0u) { atomicAdd(&hist[hb + copy + m], 1u); }
      }
    }
    if (lid < 64u) { atomicStore(&hist[((r + 1u) % 3u) * 64u + lid], 0u); }
    workgroupBarrier();
    var acc = 0u;
    var digit = 0u;
    for (var b = 15u; b > 0u; b--) {
      acc += atomicLoad(&hist[hb + b]) + atomicLoad(&hist[hb + 16u + b])
           + atomicLoad(&hist[hb + 32u + b]) + atomicLoad(&hist[hb + 48u + b]);
      if (acc >= k) { digit = b; break; }
    }
    thresh = thresh | (digit << shift);
  }
  return thresh;
}
fn argmax_better(ov: f32, oi: u32, bv: f32, bi: u32) -> bool {
  return ov > bv || (ov == bv && oi < bi);
}
fn argmax_wg(best: f32, besti: u32, lid: u32) -> u32 {
  rv[lid] = best;
  ri[lid] = besti;
  workgroupBarrier();
  if (lid < 16u) {
    var bv = rv[lid * 16u];
    var bi = ri[lid * 16u];
    for (var i = 1u; i < 16u; i++) {
      let ov = rv[lid * 16u + i];
      let oi = ri[lid * 16u + i];
      if (argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    rv2[lid] = bv;
    ri2[lid] = bi;
  }
  workgroupBarrier();
  var bv = rv2[0];
  var bi = ri2[0];
  for (var i = 1u; i < 16u; i++) {
    if (argmax_better(rv2[i], ri2[i], bv, bi)) { bv = rv2[i]; bi = ri2[i]; }
  }
  return bi;
}
`;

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
  f_off: 'u32',
  x_off: 'u32',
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
  /** Teacher forcing: i32 tensor; forced[forcedIndex] >= 0 replaces the token. */
  forced?: Tensor;
  /** Element of `forced` to read. Default outIndex. */
  forcedIndex?: number;
  /** Also write (final token - start) to indexOut[outIndex] (u32 | i32). */
  indexOut?: Tensor;
  /** Write the processed (soft-capped, CFG) logits back over the input range. */
  writeBack?: boolean;
}

const WG = 256;

export async function sample(gpu: Gpu, a: SampleArgs): Promise<Dispatch> {
  const op = `sample(${a.label ?? ''})`;
  checkDtype(a.logits, ['f32'], op, 'logits');
  checkDtype(a.tokens, ['u32', 'i32'], op, 'tokens');
  const start = a.start ?? 0;
  const count = a.count ?? numel(a.logits.shape) - (a.logitsAreRange ? 0 : start);
  const lstart = a.logitsAreRange ? 0 : start;
  const outIndex = a.outIndex ?? 0;
  check(count > 0 && count <= WG * 32, op, `count must be 1..${WG * 32}`);
  check(numel(a.logits.shape) >= lstart + count, op, 'logits too small for range');
  check(numel(a.tokens.shape) > outIndex, op, 'outIndex out of range');
  if (a.uncond) check(numel(a.uncond.shape) >= lstart + count, op, 'uncond too small');
  if (a.forced) {
    checkDtype(a.forced, ['i32'], op, 'forced');
    check(numel(a.forced.shape) > (a.forcedIndex ?? outIndex), op, 'forcedIndex out of range');
  }
  if (a.indexOut) {
    checkDtype(a.indexOut, ['u32', 'i32'], op, 'indexOut');
    check(numel(a.indexOut.shape) > outIndex, op, 'indexOut too small');
    check(a.indexOut.buffer !== a.tokens.buffer, op, 'indexOut and tokens must be different buffers');
    check(!a.outAdd, op, 'indexOut requires outAdd = 0 (tokens are full-vocabulary ids)');
  }
  const written = [a.tokens, ...(a.indexOut ? [a.indexOut] : [])];
  const read = [...(a.uncond ? [a.uncond] : []), ...(a.forced ? [a.forced] : [])];
  checkNoAlias(op, written, [a.logits, ...read]);
  if (a.writeBack) checkNoAlias(op, [a.logits], read);
  const d = dummyTensor(gpu);
  const lb = bindView(gpu, a.logits);
  const ub = bindView(gpu, a.uncond ?? d);
  const tb = bindView(gpu, a.tokens);
  const sb = bindView(gpu, a.counter?.state ?? d);
  const fb = bindView(gpu, a.forced ?? d);
  const xb = bindView(gpu, a.indexOut ?? dummyRwTensor(gpu, 0));
  const params = SampleParams.createBuffer(gpu, {
    l_off: lb.elemOffset + lstart,
    u_off: ub.elemOffset + lstart,
    count,
    start,
    soft_cap: a.softCap ?? 0,
    t_off: tb.elemOffset + outIndex,
    out_add: a.outAdd ?? 0,
    s_idx: a.counter ? sb.elemOffset + a.counter.index : 0,
    step_add: a.stepAdd ?? 0,
    salt: a.salt ?? 0,
    f_off: fb.elemOffset + (a.forcedIndex ?? outIndex),
    x_off: xb.elemOffset + outIndex,
  }, `${op}.params`);
  const per = Math.ceil(count / WG);
  const code = sampleCode({
    per,
    softCap: !!a.softCap,
    cfg: !!a.uncond,
    counter: !!a.counter,
    tokType: a.tokens.dtype as 'u32' | 'i32',
    forced: !!a.forced,
    indexOut: a.indexOut ? (a.indexOut.dtype as 'u32' | 'i32') : null,
    writeBack: !!a.writeBack,
  });
  return buildDispatch(gpu, {
    label: a.label ?? 'sample',
    code,
    bindings: ['uniform', 'uniform', a.writeBack ? 'rw' : 'read', 'read', 'rw', 'read', 'read', 'rw'],
    resources: [params, a.params.buffer, lb.resource, ub.resource, tb.resource, sb.resource, fb.resource, xb.resource],
    workgroups: [1],
  });
}

/** argmax over [start, start+count) -> tokens[outIndex] (= sample at T=0). */
export async function argmax(
  gpu: Gpu,
  a: Omit<SampleArgs, 'params' | 'counter' | 'stepAdd' | 'salt'>,
): Promise<Dispatch> {
  const params = createSamplingParams(gpu, {temperature: 0, topK: 1});
  params.flush();
  return sample(gpu, {...a, params, label: a.label ?? 'argmax'});
}

function sampleCode(o: {
  per: number;
  softCap: boolean;
  cfg: boolean;
  counter: boolean;
  tokType: 'u32' | 'i32';
  forced: boolean;
  indexOut: 'u32' | 'i32' | null;
  writeBack: boolean;
}): string {
  const P = o.per;
  return `${SampleParams.wgsl}
${SamplingStruct.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<uniform> sp: Sampling;
@group(0) @binding(2) var<storage, ${o.writeBack ? 'read_write' : 'read'}> L: array<f32>;
@group(0) @binding(3) var<storage, read> U: array<f32>;
@group(0) @binding(4) var<storage, read_write> Tok: array<${o.tokType}>;
@group(0) @binding(5) var<storage, read> State: array<u32>;
@group(0) @binding(6) var<storage, read> Forced: array<i32>;
@group(0) @binding(7) var<storage, read_write> IdxOut: array<${o.indexOut ?? 'f32'}>;
${WGSL_COMMON}
${WGSL_GUMBEL}
const WG: u32 = ${WG}u;
const PER: u32 = ${P}u;
${WGSL_TOPK}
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
      ${o.writeBack ? 'L[p.l_off + i] = l;' : ''}
    }
    v[j] = l;
  }
  let greedy = sp.temperature <= 0.0 || sp.top_k == 1;
  // ---- top-k threshold (exact k-th largest key), k = clamp(top_k, 1, count) ----
  let k = u32(clamp(sp.top_k, 1, i32(p.count)));
  var thresh = 0u;
  if (!greedy && k < p.count) { thresh = topk_threshold(&v, &valid, k, lid); }
  // ---- Gumbel-max (or argmax) ----
  let step = ${o.counter ? 'State[p.s_idx] + ' : ''}p.step_add;
  var best = -3.4e38;
  var besti = 0xffffffffu;
  for (var j = 0u; j < PER; j++) {
    let i = lid + j * ${WG}u;
    if (valid[j] && fkey(v[j]) >= thresh) {
      var s = v[j];
      if (!greedy) { s = s + sp.temperature * gumbel(sp.seed, step, p.salt, i); }
      if (s > best) { best = s; besti = i; }
    }
  }
  let wi = argmax_wg(best, besti, lid);
  if (lid == 0u) {
    let idx = select(wi, 0u, wi == 0xffffffffu);
    var tok = i32(p.start + idx) + p.out_add;
    ${o.forced ? 'let f = Forced[p.f_off]; if (f >= 0) { tok = f; }' : ''}
    Tok[p.t_off] = ${o.tokType}(tok);
    ${o.indexOut ? `IdxOut[p.x_off] = ${o.indexOut}(tok - i32(p.start));` : ''}
  }
}
`;
}
