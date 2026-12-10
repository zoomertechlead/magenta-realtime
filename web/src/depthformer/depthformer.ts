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
 * mrt2_small Depthformer on WebGPU: one streaming step (one 40 ms frame) per
 * run of `plan`. The specification is web/tools/depthformer_golden.py; the
 * section numbers below refer to its docstring.
 *
 * Per frame (all on the GPU, one pre-recorded plan, no CPU round trip):
 *   encoder (s3)   cond[144] -> 0.5 * (sum of 12 style rows + mean of 132
 *                  cond rows) -> LayerNorm -> enc[256]
 *   temporal (s4)  x = mean(dec.embed[prev_tokens]) -> 12 layers of
 *                  [self-attn over a KV ring, cross-attn over a ring of
 *                  projected encoder outputs, GELU FFN], pre+post RMSNorm
 *   depth (s5)     12 RVQ levels, each: adapter -> 2 layers (causal
 *                  self-attn over the levels of this frame) -> LayerNorm ->
 *                  1024 logits of the level -> soft cap -> sample (s6) ->
 *                  token (fed to the next level on the GPU)
 *   tail           frame counter += 1
 *
 * Two plan builders compute the same function:
 *
 *  - 'fused' (default; f32, f16 and q8 bundles). ~1 dispatch per weight
 *    matrix: every matvec computes its input in a prologue (residual add +
 *    post-norm of the previous sublayer + pre-norm of this one, see
 *    kernels.ts `fusedMatvec`), the self-attention QKV matvec writes K/V
 *    straight into the ring slots, the 12 cross-attention K/V projections
 *    are one dispatch over stacked weights that, when the GPU sees the
 *    conditioning unchanged since the last frame, only copies the previous
 *    ring slot (exactly the value the projection would produce) and the
 *    encoder is skipped likewise; the Gumbel noise of all levels is computed
 *    at the start of the frame, off the serial chain; level k's sampler
 *    gathers level k+1's input from a load-time table dep.adapter @ dec.embed
 *    and the last one advances the frame counter. Per depth level the serial
 *    chain is [qkv, attention, out-proj, ffn1, ffn2] x 2 + logits + sample.
 *  - 'reference' (f32 / f16): the phase-2 plan, one dispatch per op; kept as
 *    the baseline for A/B measurements.
 *
 * State (s7) lives in GPU buffers: the frame counter (`CounterSet`), the
 * previous frame's tokens (`tokens`, which is also where the depth levels
 * write; the temporal input gather reads it before level 0 overwrites it),
 * and the KV rings. Rings have capacity horizon + 1 = 42 (41 past frames +
 * the current one): the current K/V is written to slot frame % 42 *before*
 * attention and attention covers min(frame + 1, 42) slots. That is the
 * golden 41-slot rule (current used directly, then stored) with one extra
 * slot; softmax is permutation invariant (NoPE), so it is the same math.
 * Depth K/V are per-frame scratch indexed by level; level k only reads slots
 * 0..k, written earlier in the same frame, so they need no clearing.
 *
 * Outputs: `codecTokens` (u32[12], codec indices token - 6 - 1024 * level, in
 * level order) and `tokens` (u32[12], unique ids). Debug tensors (encoder
 * output, temporal output, the 12 x 1024 soft-capped logits the draws saw)
 * are ordinary buffers of the production plan and can be read back after a
 * frame at no extra cost; per-layer activations are copied out only by the
 * separate `tracePlan` (option `trace`), never by `plan`.
 *
 * Weights stay in their stored dtype (f32 or f16 matrices / embedding
 * tables, q8 matrices as packed int8 + f32 group scales); 1-D vectors (norm
 * scales, biases) and attention sinks are uploaded as f32.
 */

import {openBundle, type Bundle, type Progress, type WeightStore} from '../bundle/bundle.js';
import type {Gpu} from '../gpu/device.js';
import {
  BufferRegistry,
  DTYPE_BYTES,
  byteSize,
  numel,
  subview,
  writeTensor,
  type Tensor,
} from '../gpu/buffers.js';
import {Plan, type Dispatch} from '../gpu/plan.js';
import type {Flushable} from '../gpu/runner.js';
import {attention} from '../kernels/attention.js';
import {embed} from '../kernels/embed.js';
import {matvec, type MatvecArgs} from '../kernels/matvec.js';
import {norm, normResidual} from '../kernels/norm.js';
import {createSamplingParams, sample, type SamplingParams} from '../kernels/sample.js';
import {CounterSet, advanceCounters, ringWrite} from '../kernels/state.js';
import type {Counter} from '../kernels/common.js';
import {buildCondTokens, type Conditioning} from './cond.js';
import {
  TOPK_BARRIERS,
  adaptTable,
  encoderStep,
  fusedMatvec,
  inputStep,
  matvecShapeKey,
  sampleLevel,
  type FusedMatvecArgs,
  type MatvecTune,
  type MatWeight,
  type NormRef,
} from './kernels.js';
import {parseDepthformerMeta, type DepthformerMeta} from './meta.js';
import {resolveTuning, type DepthformerTuning} from './tuning.js';

export interface DepthformerOptions {
  /** Also build `tracePlan`, which copies per-layer activations out (tests). */
  trace?: boolean;
  /** Initial sampling parameters (golden defaults: T 1.3, top_k 40, seed 0). */
  temperature?: number;
  topK?: number;
  seed?: number;
  /** Plan builder (default 'fused'; 'reference' = phase-2 plan, f32/f16 only). */
  pipeline?: 'fused' | 'reference';
  /** Hardware tuning of the fused plan (JSON from `calibrateDepthformer`). */
  tuning?: Partial<DepthformerTuning>;
}

export interface LoadOptions extends DepthformerOptions {
  /** Cache shards with the Cache API. */
  cache?: boolean;
  onProgress?: (p: Progress) => void;
}

/** Hardware-independent per-frame numbers of the production plan. */
export interface DepthformerStats {
  dispatches: number;
  segments: number;
  /** Weight bytes read per frame (each used matrix row / gathered row once). */
  weightBytesReadPerFrame: number;
  /** Multiply-accumulates per frame in matvecs. */
  matvecMacsPerFrame: number;
  /** GPU memory: weights, activations + state, total (bytes). */
  weightBytes: number;
  stateBytes: number;
  totalBytes: number;
  /** 'fused' | 'reference'. */
  pipeline?: string;
  /** Matrix storage of the bundle: 'f32' | 'f16' | 'q8'. */
  weightKind?: string;
  /** Same, in a frame whose conditioning did not change (fused plan). */
  weightBytesReadPerFrameCondUnchanged?: number;
  /** Dispatches of depth level 1 (the serial chain of one level). */
  dispatchesPerDepthLevel?: number;
  /** Dispatches before depth level 0 (encoder + temporal). */
  dispatchesTemporal?: number;
  /** Workgroup barriers per sampler dispatch (sampled case). */
  samplerBarriers?: number;
  /** Max workgroup barriers in one matvec workgroup. */
  maxMatvecBarriers?: number;
  /** GPU bytes derived at load time (packed vectors, stacked xa weights, adapted table). */
  derivedBytes?: number;
  /**
   * Fused plan: per matvec shape key (`DepthformerTuning.matvec` keys), the
   * dispatches per frame, the launch shape used and the weight bytes read.
   */
  matvecShapes?: Record<string, {count: number; tune: MatvecTune; weightBytesPerFrame: number}>;
}

/** One fused-matvec dispatch of the plan, as built (for on-device calibration). */
export interface MatvecSite {
  key: string;
  args: Omit<FusedMatvecArgs, 'tune'>;
}

/** Upload dtype rule: matrices / tables keep their stored dtype; vectors and sinks -> f32. */
export function depthformerUploadDtype(name: string, shape: readonly number[]): 'keep' | 'f32' {
  if (shape.length < 2 || name.endsWith('.sink_k') || name.endsWith('.sink_v')) return 'f32';
  return 'keep';
}

/** Records the production plan and, optionally, a trace plan with copy taps. */
class PlanBuilder {
  readonly plan: Plan;
  readonly trace: Plan | null;
  readonly taps = new Map<string, Tensor>();
  weightBytes = 0;
  /** Bytes read only when the conditioning changed. */
  condBytes = 0;
  macs = 0;
  maxBarriers = 0;

  constructor(
    label: string,
    private readonly reg: BufferRegistry | null,
  ) {
    this.plan = new Plan(label);
    this.trace = reg ? new Plan(`${label}_trace`) : null;
  }

  segment(label: string): this {
    this.plan.segment(label);
    this.trace?.segment(label);
    return this;
  }

  add(...ops: Dispatch[]): this {
    this.plan.add(...ops);
    this.trace?.add(...ops);
    return this;
  }

  /** Trace plan only: copy `src` into a trace buffer named `name`. */
  tap(name: string, src: Tensor): void {
    if (!this.trace || !this.reg) return;
    const dst = this.reg.alloc(name, src.shape, src.dtype);
    this.taps.set(name, dst);
    this.trace.copy(src, dst, byteSize(src), `tap ${name}`);
  }
}

/** Everything a plan builder needs. */
interface BuildCtx {
  gpu: Gpu;
  weights: WeightStore;
  meta: DepthformerMeta;
  reg: BufferRegistry;
  b: PlanBuilder;
  frame: Counter;
  changed: Counter;
  sampling: SamplingParams;
  tuning: DepthformerTuning;
  cond: Tensor;
  forced: Tensor;
  tokens: Tensor;
  codec: Tensor;
}

interface Built {
  encOut: Tensor;
  h: Tensor;
  logits: Tensor;
  /** Cleared by reset(). */
  rings: Tensor[];
  stats: Partial<DepthformerStats>;
  derivedBytes: number;
  sites?: MatvecSite[];
}

export class Depthformer {
  /** One frame. Compose with `outer.add(df.plan)`; run once per frame. */
  readonly plan: Plan;
  /** Same dispatches as `plan` plus copies of per-layer activations (option `trace`). */
  readonly tracePlan: Plan | null;
  /** Codec indices of the frame (u32[12], level order), valid after `plan` ran. */
  readonly codecTokens: Tensor;
  /** Unique token ids of the frame (u32[12]); also the next frame's prev_tokens. */
  readonly tokens: Tensor;
  /** Teacher forcing input (i32[12], -1 = sample). */
  readonly forced: Tensor;
  /** Conditioning ids (i32[144]). */
  readonly cond: Tensor;
  /** Debug views (ordinary buffers of the production plan). */
  readonly debug: {
    enc: Tensor;
    /** Residual stream; holds the temporal output after a frame. */
    temporalOut: Tensor;
    /** [12, 1024] soft-capped logits each draw saw. */
    logits: Tensor;
    /** u32 counters: [0] = frames done, [1] = conditioning changed this frame (fused plan). */
    counters: Tensor;
    /** Trace buffers (filled by `tracePlan`) by golden name, e.g. 'tmp.3.after_sa'. */
    trace: Map<string, Tensor>;
  };
  readonly sampling: SamplingParams;
  /** ParamBlocks to flush before each submit (pass to StepRunner `params`). */
  readonly params: Flushable[];
  readonly meta: DepthformerMeta;
  readonly stats: DepthformerStats;
  /** The resolved tuning the fused plan was built with. */
  readonly tuning: DepthformerTuning;
  /** The bundle meta this engine was built from (for `Depthformer.create` of variants). */
  readonly rawMeta: Record<string, unknown>;
  /** Fused plan: every matvec dispatch with its arguments (calibrate.ts). */
  readonly matvecSites: readonly MatvecSite[];

  private readonly condHost: Int32Array;
  private readonly condScratch: Int32Array;
  private readonly forcedHost: Int32Array;
  private ownedWeights: WeightStore | null = null;

  private constructor(
    private readonly gpu: Gpu,
    readonly weights: WeightStore,
    private readonly reg: BufferRegistry,
    private readonly traceReg: BufferRegistry | null,
    private readonly counters: CounterSet,
    private readonly rings: Tensor[],
    init: {
      meta: DepthformerMeta;
      plan: Plan;
      trace: Plan | null;
      taps: Map<string, Tensor>;
      tensors: {codec: Tensor; tokens: Tensor; forced: Tensor; cond: Tensor; enc: Tensor; h: Tensor; logits: Tensor};
      sampling: SamplingParams;
      stats: DepthformerStats;
      tuning: DepthformerTuning;
      rawMeta: Record<string, unknown>;
      sites: MatvecSite[];
    },
  ) {
    this.rawMeta = init.rawMeta;
    this.matvecSites = init.sites;
    this.meta = init.meta;
    this.plan = init.plan;
    this.tracePlan = init.trace;
    this.codecTokens = init.tensors.codec;
    this.tokens = init.tensors.tokens;
    this.forced = init.tensors.forced;
    this.cond = init.tensors.cond;
    this.debug = {
      enc: init.tensors.enc,
      temporalOut: init.tensors.h,
      logits: init.tensors.logits,
      counters: counters.state,
      trace: init.taps,
    };
    this.sampling = init.sampling;
    this.params = [init.sampling];
    this.stats = init.stats;
    this.tuning = init.tuning;
    this.condHost = new Int32Array(init.meta.conditioning.num_tokens).fill(-1);
    this.condScratch = new Int32Array(init.meta.conditioning.num_tokens);
    this.forcedHost = new Int32Array(init.meta.target.num_levels).fill(-1);
  }

  /** Opens a bundle directory URL (f32, f16 or q8 export), uploads it and builds the engine. */
  static async load(gpu: Gpu, url: string, opts: LoadOptions = {}): Promise<Depthformer> {
    return Depthformer.fromBundle(gpu, await openBundle(url, {cache: opts.cache}), opts);
  }

  /** Uploads an opened bundle and builds the engine (which then owns the weights). */
  static async fromBundle(gpu: Gpu, bundle: Bundle, opts: DepthformerOptions & {onProgress?: (p: Progress) => void} = {}): Promise<Depthformer> {
    const weights = await bundle.upload(gpu, {
      dtype: (name, info) => depthformerUploadDtype(name, info.shape),
      onProgress: opts.onProgress,
      label: 'depthformer',
    });
    try {
      const df = await Depthformer.create(gpu, weights, bundle.meta, opts);
      df.ownedWeights = weights;
      return df;
    } catch (e) {
      weights.destroy();
      throw e;
    }
  }

  /**
   * Builds every pipeline, buffer and bind group for already-uploaded weights
   * (upload with `depthformerUploadDtype`). The weights are not copied (the
   * fused plan derives a few small buffers from them, see `stats.derivedBytes`).
   * Several engines (e.g. different tunings) may share one WeightStore.
   */
  static async create(gpu: Gpu, weights: WeightStore, rawMeta: Record<string, unknown>, opts: DepthformerOptions = {}): Promise<Depthformer> {
    const meta = parseDepthformerMeta(rawMeta);
    const pipeline = opts.pipeline ?? 'fused';
    const tuning = resolveTuning(opts.tuning);
    if (pipeline === 'reference' && meta.quantization) throw new Error("Depthformer: the 'reference' pipeline does not support q8 bundles");
    const tg = meta.target;
    const NL = tg.num_levels;
    const nCond = meta.conditioning.num_tokens;

    const reg = new BufferRegistry(gpu, 'depthformer/');
    const traceReg = opts.trace ? new BufferRegistry(gpu, 'depthformer/trace/') : null;
    const counters = new CounterSet(gpu, ['frame', 'cond_changed'], 'depthformer/counters');
    const sampling = createSamplingParams(gpu, {
      temperature: opts.temperature ?? 1.3,
      topK: opts.topK ?? 40,
      seed: opts.seed ?? 0,
    });
    try {
      // ---- inputs, outputs ----
      const cond = reg.alloc('cond', [nCond], 'i32', buildCondTokens(meta.conditioning));
      const forced = reg.alloc('forced', [NL], 'i32', new Int32Array(NL).fill(-1));
      const tokens = reg.alloc('tokens', [NL], 'u32', new Uint32Array(NL).fill(tg.sos_id));
      const codec = reg.alloc('codec_tokens', [NL], 'u32');
      const b = new PlanBuilder(`depthformer`, traceReg);
      const ctx: BuildCtx = {
        gpu, weights, meta, reg, b, sampling, tuning, cond, forced, tokens, codec,
        frame: counters.counter('frame'),
        changed: counters.counter('cond_changed'),
      };
      const built = pipeline === 'fused' ? await buildFused(ctx) : await buildReference(ctx);

      const stateBytes = reg.bytes() + counters.state.buffer.size + sampling.buffer.size - built.derivedBytes;
      const levelSeg = 'depth/level_01';
      const segs = b.plan.splitSegments();
      const firstDepth = b.plan.segmentLabels.indexOf('depth/level_00');
      const stats: DepthformerStats = {
        dispatches: b.plan.dispatchCount,
        segments: b.plan.segmentLabels.length,
        weightBytesReadPerFrame: b.weightBytes,
        matvecMacsPerFrame: b.macs,
        weightBytes: weights.totalBytes,
        stateBytes,
        totalBytes: weights.totalBytes + built.derivedBytes + stateBytes + (traceReg?.bytes() ?? 0),
        pipeline,
        weightKind: meta.quantization ? 'q8' : meta.dtype === 'float16' ? 'f16' : 'f32',
        weightBytesReadPerFrameCondUnchanged: b.weightBytes - b.condBytes,
        dispatchesPerDepthLevel: segs.find((p) => p.label === levelSeg)?.dispatchCount,
        dispatchesTemporal: segs.slice(0, firstDepth).reduce((a, p) => a + p.dispatchCount, 0),
        maxMatvecBarriers: b.maxBarriers,
        derivedBytes: built.derivedBytes,
        ...built.stats,
      };
      const df = new Depthformer(gpu, weights, reg, traceReg, counters, built.rings, {
        meta, plan: b.plan, trace: b.trace, taps: b.taps,
        tensors: {codec, tokens, forced, cond, enc: built.encOut, h: built.h, logits: built.logits},
        sampling, stats, tuning, rawMeta, sites: built.sites ?? [],
      });
      df.condHost.set(buildCondTokens(meta.conditioning));
      sampling.flush();
      counters.reset({frame: 0});
      return df;
    } catch (err) {
      reg.destroy();
      traceReg?.destroy();
      counters.state.buffer.destroy();
      sampling.buffer.destroy();
      throw err;
    }
  }

  // ------------------------------------------------------------------------
  // Controls (CPU writes only; no GPU objects are created)

  /**
   * Sets the conditioning (raw values, see cond.ts) or the 144 model ids
   * directly. Uploads (one 576-byte writeBuffer) only if the ids changed;
   * takes effect from the next submitted frame. Returns whether it uploaded.
   * (The fused plan detects unchanged conditioning on the GPU by itself; no
   * other call is needed for that fast path.)
   */
  setConditioning(c: Conditioning | ArrayLike<number>): boolean {
    let ids: ArrayLike<number>;
    if (ArrayBuffer.isView(c) || Array.isArray(c)) {
      ids = c as ArrayLike<number>;
      if (ids.length !== this.condHost.length) throw new Error(`setConditioning: need ${this.condHost.length} ids`);
    } else {
      ids = buildCondTokens(this.meta.conditioning, c as Conditioning, this.condScratch);
    }
    let changed = false;
    for (let i = 0; i < ids.length; i++) {
      if (this.condHost[i] !== ids[i]) {
        changed = true;
        this.condHost[i] = ids[i];
      }
    }
    if (changed) writeTensor(this.gpu, this.cond, this.condHost);
    return changed;
  }

  /** Current conditioning ids (CPU copy). */
  get condIds(): Int32Array {
    return this.condHost;
  }

  /**
   * Sampling controls (golden section 6). temperature <= 0 or topK == 1 is
   * greedy; topK is clamped to [1, 1024] on the GPU. Flushed by the runner
   * (`params`) before the next submit.
   */
  setSampling(s: {temperature?: number; topK?: number; seed?: number}): void {
    if (s.temperature !== undefined) this.sampling.set('temperature', s.temperature);
    if (s.topK !== undefined) this.sampling.set('top_k', Math.max(-0x80000000, Math.min(0x7fffffff, Math.trunc(s.topK))));
    if (s.seed !== undefined) this.sampling.set('seed', s.seed >>> 0);
  }

  /**
   * Teacher forcing (tests): entries >= 0 replace the sample at that level,
   * both as emitted token and as fed-back token (golden `forced`); -1 or
   * null = sample. Uploads only on change.
   */
  setForced(tokens: ArrayLike<number> | null): void {
    let changed = false;
    for (let i = 0; i < this.forcedHost.length; i++) {
      const v = tokens ? tokens[i] : -1;
      if (this.forcedHost[i] !== v) {
        this.forcedHost[i] = v;
        changed = true;
      }
    }
    if (changed) writeTensor(this.gpu, this.forced, this.forcedHost);
  }

  /**
   * Restores the initial state (frame 0, prev_tokens = SOS, empty KV rings).
   * Queue-ordered: affects frames submitted after this call. Conditioning,
   * sampling parameters and forcing are kept.
   */
  reset(): void {
    const enc = this.gpu.device.createCommandEncoder({label: 'depthformer/reset'});
    for (const t of this.rings) enc.clearBuffer(t.buffer, t.byteOffset, Math.ceil(byteSize(t) / 4) * 4);
    this.gpu.queue.submit([enc.finish()]);
    const sos = this.meta.target.sos_id;
    if (sos !== 0) writeTensor(this.gpu, this.tokens, new Uint32Array(this.meta.target.num_levels).fill(sos));
    this.counters.reset({frame: 0});
  }

  /** Frees GPU buffers (and the weights if this engine uploaded them). */
  destroy(): void {
    this.reg.destroy();
    this.traceReg?.destroy();
    this.counters.state.buffer.destroy();
    this.sampling.buffer.destroy();
    this.ownedWeights?.destroy();
  }
}

// ---------------------------------------------------------------------------
// Fused plan

/** The matrix `name` of the bundle as a MatWeight (q8: `name.q` + `name.qs`). */
function matWeight(weights: WeightStore, meta: DepthformerMeta, name: string): MatWeight {
  if (weights.has(name + '.q')) {
    const data = weights.get(name + '.q');
    const scales = weights.get(name + '.qs');
    return {kind: 'q8', data, scales, group: meta.quantization!.group_size, N: data.shape[0], K: data.shape[1] * 4, label: name};
  }
  const t = weights.get(name);
  if (t.dtype !== 'f32' && t.dtype !== 'f16') throw new Error(`Depthformer: ${name} has dtype ${t.dtype}`);
  return {kind: t.dtype, data: t, N: t.shape[0], K: numel(t.shape) / t.shape[0], label: name};
}

/** Packs every 1-D f32 weight into one buffer (16-byte aligned entries). */
function packVectors(gpu: Gpu, weights: WeightStore, reg: BufferRegistry): {vec: Tensor; off: (name: string) => number} {
  const offs = new Map<string, number>();
  let total = 0;
  for (const n of weights.names()) {
    const t = weights.get(n);
    if (t.shape.length !== 1 || t.dtype !== 'f32') continue;
    offs.set(n, total);
    total += Math.ceil(t.shape[0] / 4) * 4;
  }
  const vec = reg.alloc('derived/vectors', [Math.max(total, 4)]);
  const enc = gpu.device.createCommandEncoder({label: 'depthformer/pack_vectors'});
  for (const [n, o] of offs) {
    const t = weights.get(n);
    enc.copyBufferToBuffer(t.buffer, t.byteOffset, vec.buffer, o * 4, Math.ceil(byteSize(t) / 4) * 4);
  }
  gpu.queue.submit([enc.finish()]);
  return {
    vec,
    off: (name) => {
      const o = offs.get(name);
      if (o === undefined) throw new Error(`Depthformer: no 1-D weight ${name}`);
      return o;
    },
  };
}

/** Stacks L same-shape matrices into one buffer ([L, N, K]) by GPU copies. */
function stackWeights(gpu: Gpu, reg: BufferRegistry, mats: MatWeight[], label: string): MatWeight {
  const m0 = mats[0];
  const copyAll = (parts: Tensor[], name: string): Tensor => {
    const bytes = byteSize(parts[0]);
    const out = reg.alloc(name, [parts.length * numel(parts[0].shape)], parts[0].dtype);
    const enc = gpu.device.createCommandEncoder({label: `depthformer/${name}`});
    parts.forEach((p, i) => enc.copyBufferToBuffer(p.buffer, p.byteOffset, out.buffer, i * bytes, bytes));
    gpu.queue.submit([enc.finish()]);
    return out;
  };
  return {
    ...m0,
    label,
    M: mats.length,
    data: copyAll(mats.map((m) => m.data), `derived/${label}`),
    scales: m0.scales ? copyAll(mats.map((m) => m.scales!), `derived/${label}.scales`) : undefined,
  };
}

async function buildFused(ctx: BuildCtx): Promise<Built> {
  const {gpu, weights, meta, reg, b, frame, changed, sampling, tuning, cond, forced, tokens, codec} = ctx;
  const W = (name: string) => weights.get(name);
  const mat = (name: string) => matWeight(weights, meta, name);
  const enc = meta.encoder;
  const tm = meta.temporal;
  const dm = meta.depth;
  const tg = meta.target;
  const D = tm.model_dim;
  const HD = tm.num_heads * tm.head_dim;
  const DD = dm.model_dim;
  const DHD = dm.num_heads * dm.head_dim;
  const NLt = tm.num_layers;
  const NLd = dm.num_layers;
  const NL = tg.num_levels;
  const CB = tg.codebook_size;
  const capSa = tm.self_attn_past_horizon + 1;
  const capXa = tm.cross_attn_past_horizon + 1;
  const capDep = dm.past_horizon;
  const nCond = meta.conditioning.num_tokens;
  const embedTable = W('dec.embed');

  // ---- derived weights ----
  const before = reg.bytes();
  const {vec, off} = packVectors(gpu, weights, reg);
  const xaStack = stackWeights(gpu, reg, Array.from({length: NLt}, (_, l) => mat(`tmp.${l}.xa.wkv`)), 'xa_wkv_stacked');
  const adapter = mat('dep.adapter');
  let table: Tensor | null = null;
  if (tuning.adaptedTable) {
    const V = embedTable.shape[0];
    table = reg.alloc('derived/adapted_embed', [V, DD]);
    const init = new Plan('depthformer/adapted_embed');
    const CHUNK = 2048;
    for (let r0 = 0; r0 < V; r0 += CHUNK) {
      init.add(await adaptTable(gpu, {label: `depthformer/adapted_embed/${r0}`, w: adapter, table: embedTable, out: table, row0: r0, rows: Math.min(CHUNK, V - r0)}));
    }
    init.run(gpu);
  }
  const derivedBytes = reg.bytes() - before;

  // ---- activations and state ----
  const flags = reg.alloc('cond_prev', [nCond], 'u32', new Uint32Array(nCond).fill(0xffffffff));
  const rowBase = reg.alloc('cond_row_base', [enc.cond_channels], 'u32', Uint32Array.from(meta.conditioning.cond_channel_row_base));
  const encOut = reg.alloc('encoder/out', [enc.model_dim]);
  const hA = reg.alloc('temporal/h_a', [D]);
  const hB = reg.alloc('temporal/h_b', [D]);
  const hOut = reg.alloc('temporal/h', [D]);
  const dpre = tuning.fuseNorms ? null : reg.alloc('depth/pre', [DD]);
  const saStride = 2 * capSa * HD;
  const saBuf = reg.alloc('temporal/sa_q_kv_rings', [HD + NLt * saStride]);
  const xaStride = 2 * capXa * HD;
  const xaBuf = reg.alloc('temporal/xa_kv_rings', [NLt * xaStride]);
  const qx = reg.alloc('temporal/xa_q', [HD]);
  const attn = reg.alloc('temporal/attn', [HD]);
  const o = reg.alloc('temporal/o', [D]);
  const f1 = reg.alloc('temporal/ffn1', [tm.ffn_dim]);
  const f2 = reg.alloc('temporal/ffn2', [D]);
  const yA = reg.alloc('depth/y_a', [DD]);
  const yB = reg.alloc('depth/y_b', [DD]);
  const dStride = 2 * capDep * DHD;
  const dBuf = reg.alloc('depth/q_kv_rings', [DHD + NLd * dStride]);
  const dattn = reg.alloc('depth/attn', [DHD]);
  const dout = reg.alloc('depth/o', [DD]);
  const df1 = reg.alloc('depth/ffn1', [dm.ffn_dim]);
  const df2 = reg.alloc('depth/ffn2', [DD]);
  const hin = tuning.adaptedTable ? null : reg.alloc('depth/in', [D]);
  const logits = reg.alloc('depth/logits', [NL, CB]);
  const noise = reg.alloc('depth/noise', [NL, CB]);

  // ---- helpers ----
  const rms = (name: string, eps: number): NormRef => ({kind: 'rms', scale: off(name), eps});
  const sites: MatvecSite[] = [];
  const shapes: NonNullable<DepthformerStats['matvecShapes']> = {};
  const mv = async (a: Omit<FusedMatvecArgs, 'vec' | 'tune'>, condOnly = false) => {
    const key = matvecShapeKey({kind: a.w.kind, N: a.rows ?? a.w.N, K: a.w.K}, a.mode);
    const info = await fusedMatvec(gpu, {...a, vec, tune: tuning.matvec[key]});
    sites.push({key, args: {...a, vec}});
    const sh = (shapes[key] ??= {count: 0, tune: info.tune, weightBytesPerFrame: 0});
    sh.count++;
    sh.weightBytesPerFrame += info.weightBytes;
    b.weightBytes += info.weightBytes;
    if (condOnly) b.condBytes += info.weightBytes;
    b.macs += info.macs;
    b.maxBarriers = Math.max(b.maxBarriers, info.barriers);
    b.add(info.dispatch);
  };
  const gather = (t: Tensor, rows: number, condOnly = false) => {
    const bytes = rows * t.shape[1] * DTYPE_BYTES[t.dtype];
    b.weightBytes += bytes;
    if (condOnly) b.condBytes += bytes;
  };
  /** Residual-stream bookkeeping: the pending sublayer output to add. */
  interface Pending {
    x: Tensor;
    post: string;
    tap: string | null;
  }
  interface PreNorm {
    kind: 'rms' | 'layer';
    scale: string;
    bias?: string;
    eps: number;
  }
  type InputArgs = Pick<FusedMatvecArgs, 'mode' | 'x' | 'r' | 'rOut' | 'norm1' | 'norm2'>;
  const ref = (n: PreNorm): NormRef => ({kind: n.kind, scale: off(n.scale), bias: n.bias ? off(n.bias) : undefined, eps: n.eps});
  const spec = (n: PreNorm) => ({kind: n.kind, scale: W(n.scale), bias: n.bias ? W(n.bias) : undefined, eps: n.eps});
  const fuse = tuning.fuseNorms;
  /**
   * The residual stream of one decoder (temporal or one depth level).
   * Fused: the consumer matvec's prologue adds the pending sublayer output
   * (r_new = r + post_norm(x), written to the other buffer of the pair) and
   * applies its pre-norm. Unfused: a normResidual dispatch does that in place
   * into `pre`, and the matvec reads `pre`.
   */
  const stream = (a: Tensor, bb: Tensor, pre: Tensor | null, label: string) => {
    let cur = a;
    let other = bb;
    let pend: Pending | null = null;
    return {
      setPending(p: Pending) {
        pend = p;
      },
      /** Input args for a matvec whose input is preNorm(residual after the pending add). */
      async input(pn: PreNorm | null, eps: number): Promise<{args: InputArgs; after: () => void}> {
        const p: Pending | null = pend;
        pend = null;
        if (!fuse) {
          if (p) {
            b.add(await normResidual(gpu, {
              label: `${label}/${p.post}+pre_norm`, x: p.x, residual: cur, out: pn ? pre! : undefined, dim: numel(cur.shape),
              norm: {kind: 'rms', scale: W(p.post), eps}, norm2: pn ? spec(pn) : undefined,
            }));
          } else if (pn) {
            b.add(await norm(gpu, {label: `${label}/pre_norm`, x: cur, out: pre!, dim: numel(cur.shape), norm: spec(pn)}));
          }
          const t = cur;
          return {args: {mode: 'x', x: pn ? pre! : cur}, after: () => p?.tap && b.tap(p.tap, t)};
        }
        if (!p) return {args: pn ? {mode: 'norm', x: cur, norm2: ref(pn)} : {mode: 'x', x: cur}, after: () => {}};
        const args: InputArgs = {mode: 'res', x: p.x, r: cur, rOut: other, norm1: rms(p.post, eps), norm2: pn ? ref(pn) : undefined};
        const out = other;
        other = cur;
        cur = out;
        return {args, after: () => p.tap && b.tap(p.tap, out)};
      },
      /** Fused: consumes the pending add into `rOut` (and the args read it). */
      finishInto(rOut: Tensor, eps: number) {
        const p = pend!;
        pend = null;
        const args: InputArgs = {mode: 'res', x: p.x, r: cur, rOut, norm1: rms(p.post, eps)};
        return {args, after: () => p.tap && b.tap(p.tap, rOut)};
      },
    };
  };

  // ---- frame prologue ----
  b.segment('encoder');
  b.add(await encoderStep(gpu, {
    label: 'depthformer/encoder', cond, flags, changed, styleTable: W('enc.style_table'), condTable: W('enc.cond_table'),
    rowBase, vec, lnScale: off('enc.ln.scale'), lnBias: off('enc.ln.bias'), eps: enc.layer_norm_eps, enc: encOut, frame,
    nStyle: enc.style_channels, styleRowsPerChannel: enc.style_rows_per_channel, always: !tuning.skipUnchangedConditioning,
  }));
  gather(W('enc.style_table'), enc.style_channels, true);
  gather(W('enc.cond_table'), enc.cond_channels, true);
  b.tap('enc', encOut);
  // All 12 cross-attention K/V projections of the encoder output, straight
  // into the ring slot of this frame (or a copy of the previous slot).
  await mv({
    label: 'depthformer/temporal/cross_attn_kv_all', w: xaStack, mode: 'x', x: encOut,
    segments: [
      {start: 0, y: subview(xaBuf, 0, [capXa * HD]), ring: true},
      {start: HD, y: subview(xaBuf, capXa * HD, [capXa * HD]), ring: true},
    ],
    outMatStride: xaStride, ring: {counter: frame, capacity: capXa, slotStride: HD},
    gate: tuning.skipUnchangedConditioning ? changed : undefined,
  }, true);
  b.segment('temporal/input');
  b.add(await inputStep(gpu, {label: 'depthformer/temporal/input+noise', table: embedTable, tokens, h: hA, frame, noise, sampling, levels: NL, count: CB}));
  gather(embedTable, NL);
  b.tap('temporal_in', hA);

  // ---- temporal decoder ----
  const ts = stream(hA, hB, fuse ? null : reg.alloc('temporal/pre', [D]), 'depthformer/temporal');
  const eps = tm.rms_norm_eps;
  for (let l = 0; l < NLt; l++) {
    const p = `tmp.${l}.`;
    const L = `depthformer/temporal/layer_${l}`;
    b.segment(`temporal/layer_${String(l).padStart(2, '0')}`);
    const saRing = HD + l * saStride;
    let inp = await ts.input({kind: 'rms', scale: p + 'sa.pre_norm', eps}, eps);
    await mv({
      label: `${L}/self_attn/qkv`, w: mat(p + 'sa.wqkv'), ...inp.args,
      segments: [
        {start: 0, y: subview(saBuf, 0, [HD])},
        {start: HD, y: subview(saBuf, saRing, [capSa * HD]), ring: true},
        {start: 2 * HD, y: subview(saBuf, saRing + capSa * HD, [capSa * HD]), ring: true},
      ],
      ring: {counter: frame, capacity: capSa, slotStride: HD},
    });
    inp.after();
    b.add(await attention(gpu, {
      label: `${L}/self_attn/attend`, q: subview(saBuf, 0, [HD]), k: subview(saBuf, saRing, [capSa, HD]), v: subview(saBuf, saRing + capSa * HD, [capSa, HD]),
      out: attn, numHeads: tm.num_heads, headDim: tm.head_dim, capacity: capSa, counter: frame, validAdd: 1,
      qScale: 1, sink: {k: W(p + 'sa.sink_k'), v: W(p + 'sa.sink_v')},
    }));
    await mv({label: `${L}/self_attn/out`, w: mat(p + 'sa.wo'), mode: 'x', x: attn, segments: [{start: 0, y: o}]});
    ts.setPending({x: o, post: p + 'sa.post_norm', tap: `tmp.${l}.after_sa`});
    inp = await ts.input({kind: 'rms', scale: p + 'xa.pre_norm', eps}, eps);
    await mv({label: `${L}/cross_attn/q`, w: mat(p + 'xa.wq'), ...inp.args, segments: [{start: 0, y: qx}]});
    inp.after();
    const xaRing = l * xaStride;
    b.add(await attention(gpu, {
      label: `${L}/cross_attn/attend`, q: qx, k: subview(xaBuf, xaRing, [capXa, HD]), v: subview(xaBuf, xaRing + capXa * HD, [capXa, HD]),
      out: attn, numHeads: tm.num_heads, headDim: tm.head_dim, capacity: capXa, counter: frame, validAdd: 1,
      qScale: 1, sink: {k: W(p + 'xa.sink_k'), v: W(p + 'xa.sink_v')},
    }));
    await mv({label: `${L}/cross_attn/out`, w: mat(p + 'xa.wo'), mode: 'x', x: attn, segments: [{start: 0, y: o}]});
    ts.setPending({x: o, post: p + 'xa.post_norm', tap: `tmp.${l}.after_xa`});
    inp = await ts.input({kind: 'rms', scale: p + 'ffn.pre_norm', eps}, eps);
    await mv({label: `${L}/ffn/w1`, w: mat(p + 'ffn.w1'), ...inp.args, bias: off(p + 'ffn.b1'), activation: 'gelu', segments: [{start: 0, y: f1}]});
    inp.after();
    await mv({label: `${L}/ffn/w2`, w: mat(p + 'ffn.w2'), mode: 'x', x: f1, bias: off(p + 'ffn.b2'), segments: [{start: 0, y: f2}]});
    ts.setPending({x: f2, post: p + 'ffn.post_norm', tap: `tmp.${l}.out`});
  }

  // ---- depth decoder + sampling ----
  const deps = dm.rms_norm_eps;
  let samplerBarriers = 0;
  for (let k = 0; k < NL; k++) {
    const Lk = `depthformer/depth/level_${k}`;
    b.segment(`depth/level_${String(k).padStart(2, '0')}`);
    if (k === 0) {
      // Temporal output (last residual add) -> hOut, and the adapter.
      const fin = fuse ? ts.finishInto(hOut, eps) : await ts.input(null, eps);
      await mv({label: `${Lk}/adapter`, w: adapter, ...fin.args, segments: [{start: 0, y: yA}]});
      fin.after();
    } else if (!table) {
      gather(embedTable, 1);
      b.add(await embed(gpu, {label: `${Lk}/embed`, table: embedTable, ids: subview(tokens, k - 1, [1]), out: hin!}));
      await mv({label: `${Lk}/adapter`, w: adapter, mode: 'x', x: hin!, segments: [{start: 0, y: yA}]});
    } else {
      b.weightBytes += DD * 4; // the gathered adapted-table row
    }
    b.tap(`dep.L${k}.in`, yA);
    const ds = stream(yA, yB, dpre, Lk);
    for (let l = 0; l < NLd; l++) {
      const p = `dep.${l}.`;
      const L = `${Lk}/layer_${l}`;
      const ring = DHD + l * dStride;
      let inp = await ds.input({kind: 'rms', scale: p + 'sa.pre_norm', eps: deps}, deps);
      await mv({
        label: `${L}/self_attn/qkv`, w: mat(p + 'sa.wqkv'), ...inp.args,
        segments: [
          {start: 0, y: subview(dBuf, 0, [DHD])},
          {start: DHD, y: subview(dBuf, ring, [capDep * DHD]), ring: true},
          {start: 2 * DHD, y: subview(dBuf, ring + capDep * DHD, [capDep * DHD]), ring: true},
        ],
        ring: {capacity: capDep, slotStride: DHD, pos: k},
      });
      inp.after();
      b.add(await attention(gpu, {
        label: `${L}/self_attn/attend`, q: subview(dBuf, 0, [DHD]), k: subview(dBuf, ring, [capDep, DHD]), v: subview(dBuf, ring + capDep * DHD, [capDep, DHD]),
        out: dattn, numHeads: dm.num_heads, headDim: dm.head_dim, capacity: capDep, validAdd: k + 1, qScale: 1,
      }));
      await mv({label: `${L}/self_attn/out`, w: mat(p + 'sa.wo'), mode: 'x', x: dattn, segments: [{start: 0, y: dout}]});
      ds.setPending({x: dout, post: p + 'sa.post_norm', tap: null});
      inp = await ds.input({kind: 'rms', scale: p + 'ffn.pre_norm', eps: deps}, deps);
      await mv({label: `${L}/ffn/w1`, w: mat(p + 'ffn.w1'), ...inp.args, bias: off(p + 'ffn.b1'), activation: 'gelu', segments: [{start: 0, y: df1}]});
      inp.after();
      await mv({label: `${L}/ffn/w2`, w: mat(p + 'ffn.w2'), mode: 'x', x: df1, bias: off(p + 'ffn.b2'), segments: [{start: 0, y: df2}]});
      ds.setPending({x: df2, post: p + 'ffn.post_norm', tap: `dep.L${k}.layer${l}.out`});
    }
    const base = tg.num_reserved + k * CB;
    const lk = subview(logits, k * CB, [CB]);
    const inp = await ds.input({kind: 'layer', scale: 'dep.final_ln.scale', bias: 'dep.final_ln.bias', eps: dm.final_layer_norm_eps}, deps);
    await mv({
      label: `${Lk}/logits`, w: mat('dep.logits.w'), rowStart: base, rows: CB, ...inp.args,
      bias: off('dep.logits.b'), segments: [{start: 0, y: lk}],
    });
    inp.after();
    const last = k + 1 === NL;
    const s = await sampleLevel(gpu, {
      label: `${Lk}/sample`, logits: lk, start: base, softCap: tg.logit_soft_cap, params: sampling,
      noise: subview(noise, k * CB, [CB]), tokens, outIndex: k, forced, indexOut: codec,
      next: !last && table ? {table, y: yA} : undefined, advance: last ? frame : undefined,
    });
    samplerBarriers = s.barriers;
    b.add(s.dispatch);
  }
  return {
    encOut,
    h: fuse ? hOut : hA,
    logits,
    rings: [subview(saBuf, HD, [NLt * saStride]), xaBuf, tokens, codec, logits],
    derivedBytes,
    sites,
    stats: {samplerBarriers, matvecShapes: shapes},
  };
}

// ---------------------------------------------------------------------------
// Reference plan (phase 2): one dispatch per op

async function buildReference(ctx: BuildCtx): Promise<Built> {
  const {gpu, weights, meta, reg, b, frame, sampling, cond, forced, tokens, codec} = ctx;
  const W = (name: string) => weights.get(name);
  const enc = meta.encoder;
  const tm = meta.temporal;
  const dm = meta.depth;
  const tg = meta.target;
  const D = tm.model_dim;
  const HD = tm.num_heads * tm.head_dim;
  const DD = dm.model_dim;
  const DHD = dm.num_heads * dm.head_dim;
  const NL = tg.num_levels;
  const CB = tg.codebook_size;
  const capSa = tm.self_attn_past_horizon + 1;
  const capXa = tm.cross_attn_past_horizon + 1;
  const capDep = dm.past_horizon;

  const saK = reg.alloc('temporal/sa_k_ring', [tm.num_layers, capSa, HD]);
  const saV = reg.alloc('temporal/sa_v_ring', [tm.num_layers, capSa, HD]);
  const xaK = reg.alloc('temporal/xa_k_ring', [tm.num_layers, capXa, HD]);
  const xaV = reg.alloc('temporal/xa_v_ring', [tm.num_layers, capXa, HD]);
  // ---- activations (reused across layers / levels) ----
  const e = reg.alloc('encoder/sum', [enc.model_dim]);
  const encOut = reg.alloc('encoder/out', [enc.model_dim]);
  const h = reg.alloc('temporal/h', [D]);
  const pre = reg.alloc('temporal/pre', [D]);
  const qkv = reg.alloc('temporal/qkv', [3 * HD]);
  const qx = reg.alloc('temporal/xa_q', [HD]);
  const kvx = reg.alloc('temporal/xa_kv', [2 * HD]);
  const attn = reg.alloc('temporal/attn', [HD]);
  const o = reg.alloc('temporal/o', [D]);
  const f1 = reg.alloc('temporal/ffn1', [tm.ffn_dim]);
  const f2 = reg.alloc('temporal/ffn2', [D]);
  const hin = reg.alloc('depth/in', [D]);
  const y = reg.alloc('depth/y', [DD]);
  const dpre = reg.alloc('depth/pre', [DD]);
  const dqkv = reg.alloc('depth/qkv', [3 * DHD]);
  const dattn = reg.alloc('depth/attn', [DHD]);
  const dout = reg.alloc('depth/o', [DD]);
  const df1 = reg.alloc('depth/ffn1', [dm.ffn_dim]);
  const df2 = reg.alloc('depth/ffn2', [DD]);
  const dK = reg.alloc('depth/k', [dm.num_layers, capDep, DHD]);
  const dV = reg.alloc('depth/v', [dm.num_layers, capDep, DHD]);
  const logits = reg.alloc('depth/logits', [NL, CB]);

  const mv = async (a: MatvecArgs) => {
    const K = a.layout === 'oi' ? numel(a.weight.shape) / a.weight.shape[0] : a.weight.shape[0];
    const N = a.outRange?.count ?? numel(a.weight.shape) / K;
    b.weightBytes += N * K * DTYPE_BYTES[a.weight.dtype];
    b.macs += N * K;
    return matvec(gpu, a);
  };
  const gather = (table: Tensor, rows: number) => {
    b.weightBytes += rows * table.shape[1] * DTYPE_BYTES[table.dtype];
  };
  const rms = (scale: string, eps: number) => ({kind: 'rms' as const, scale: W(scale), eps});
  const ringOf = (ring: Tensor, l: number, cap: number, width: number) => subview(ring, l * cap * width, [cap, width]);

  // ---- encoder (s3) ----
  b.segment('encoder');
  const ns = enc.style_channels;
  gather(W('enc.style_table'), ns);
  gather(W('enc.cond_table'), enc.cond_channels);
  b.add(
    await embed(gpu, {
      label: 'depthformer/encoder/style', table: W('enc.style_table'), ids: subview(cond, 0, [ns]), out: e,
      channels: ns, channelOffsets: Array.from({length: ns}, (_, c) => c * enc.style_rows_per_channel), scale: 0.5,
    }),
    await embed(gpu, {
      label: 'depthformer/encoder/cond', table: W('enc.cond_table'), ids: subview(cond, ns, [enc.cond_channels]), out: e,
      channels: enc.cond_channels, channelOffsets: meta.conditioning.cond_channel_row_base,
      scale: 0.5 / enc.cond_channels, accumulate: true,
    }),
    await norm(gpu, {
      label: 'depthformer/encoder/ln', x: e, out: encOut, dim: enc.model_dim,
      norm: {kind: 'layer', scale: W('enc.ln.scale'), bias: W('enc.ln.bias'), eps: enc.layer_norm_eps},
    }),
  );
  b.tap('enc', encOut);

  // ---- temporal decoder (s4) ----
  b.segment('temporal/input');
  gather(W('dec.embed'), NL);
  b.add(
    await embed(gpu, {label: 'depthformer/temporal/input', table: W('dec.embed'), ids: tokens, out: h, channels: NL, scale: 1 / NL}),
    await norm(gpu, {label: 'depthformer/temporal/layer_0/sa_pre_norm', x: h, out: pre, dim: D, norm: rms('tmp.0.sa.pre_norm', tm.rms_norm_eps)}),
  );
  b.tap('temporal_in', h);
  for (let l = 0; l < tm.num_layers; l++) {
    const p = `tmp.${l}.`;
    const L = `depthformer/temporal/layer_${l}`;
    const eps = tm.rms_norm_eps;
    b.segment(`temporal/layer_${String(l).padStart(2, '0')}`);
    // Self-attention block.
    b.add(
      await mv({label: `${L}/self_attn/qkv`, weight: W(p + 'sa.wqkv'), layout: 'oi', x: pre, y: qkv}),
      await ringWrite(gpu, {
        label: `${L}/self_attn/kv_write`, width: HD, capacity: capSa, counter: frame,
        pairs: [
          {src: subview(qkv, HD, [HD]), ring: ringOf(saK, l, capSa, HD)},
          {src: subview(qkv, 2 * HD, [HD]), ring: ringOf(saV, l, capSa, HD)},
        ],
      }),
      await attention(gpu, {
        label: `${L}/self_attn/attend`, q: subview(qkv, 0, [HD]), k: ringOf(saK, l, capSa, HD), v: ringOf(saV, l, capSa, HD),
        out: attn, numHeads: tm.num_heads, headDim: tm.head_dim, capacity: capSa, counter: frame, validAdd: 1,
        qScale: 1, sink: {k: W(p + 'sa.sink_k'), v: W(p + 'sa.sink_v')},
      }),
      await mv({label: `${L}/self_attn/out`, weight: W(p + 'sa.wo'), layout: 'oi', x: attn, y: o}),
      await normResidual(gpu, {
        label: `${L}/self_attn/post_norm+xa_pre_norm`, x: o, residual: h, out: pre, dim: D,
        norm: rms(p + 'sa.post_norm', eps), norm2: rms(p + 'xa.pre_norm', eps),
      }),
    );
    b.tap(`tmp.${l}.after_sa`, h);
    // Cross-attention block (keys/values from this frame's encoder output).
    b.add(
      await mv({label: `${L}/cross_attn/q`, weight: W(p + 'xa.wq'), layout: 'oi', x: pre, y: qx}),
      await mv({label: `${L}/cross_attn/kv`, weight: W(p + 'xa.wkv'), layout: 'oi', x: encOut, y: kvx}),
      await ringWrite(gpu, {
        label: `${L}/cross_attn/kv_write`, width: HD, capacity: capXa, counter: frame,
        pairs: [
          {src: subview(kvx, 0, [HD]), ring: ringOf(xaK, l, capXa, HD)},
          {src: subview(kvx, HD, [HD]), ring: ringOf(xaV, l, capXa, HD)},
        ],
      }),
      await attention(gpu, {
        label: `${L}/cross_attn/attend`, q: qx, k: ringOf(xaK, l, capXa, HD), v: ringOf(xaV, l, capXa, HD),
        out: attn, numHeads: tm.num_heads, headDim: tm.head_dim, capacity: capXa, counter: frame, validAdd: 1,
        qScale: 1, sink: {k: W(p + 'xa.sink_k'), v: W(p + 'xa.sink_v')},
      }),
      await mv({label: `${L}/cross_attn/out`, weight: W(p + 'xa.wo'), layout: 'oi', x: attn, y: o}),
      await normResidual(gpu, {
        label: `${L}/cross_attn/post_norm+ffn_pre_norm`, x: o, residual: h, out: pre, dim: D,
        norm: rms(p + 'xa.post_norm', eps), norm2: rms(p + 'ffn.pre_norm', eps),
      }),
    );
    b.tap(`tmp.${l}.after_xa`, h);
    // Feed-forward block; its tail also computes the next layer's pre-norm.
    const last = l + 1 === tm.num_layers;
    b.add(
      await mv({label: `${L}/ffn/w1`, weight: W(p + 'ffn.w1'), layout: 'oi', x: pre, y: f1, bias: W(p + 'ffn.b1'), activation: 'gelu'}),
      await mv({label: `${L}/ffn/w2`, weight: W(p + 'ffn.w2'), layout: 'oi', x: f1, y: f2, bias: W(p + 'ffn.b2')}),
      last
        ? await normResidual(gpu, {label: `${L}/ffn/post_norm`, x: f2, residual: h, dim: D, norm: rms(p + 'ffn.post_norm', eps)})
        : await normResidual(gpu, {
            label: `${L}/ffn/post_norm+next_sa_pre_norm`, x: f2, residual: h, out: pre, dim: D,
            norm: rms(p + 'ffn.post_norm', eps), norm2: rms(`tmp.${l + 1}.sa.pre_norm`, eps),
          }),
    );
    b.tap(`tmp.${l}.out`, h);
  }

  // ---- depth decoder (s5) + sampling (s6), 12 levels chained on the GPU ----
  for (let k = 0; k < NL; k++) {
    const Lk = `depthformer/depth/level_${k}`;
    b.segment(`depth/level_${String(k).padStart(2, '0')}`);
    let x = h; // level 0: temporal output
    if (k > 0) {
      gather(W('dec.embed'), 1);
      b.add(await embed(gpu, {label: `${Lk}/embed`, table: W('dec.embed'), ids: subview(tokens, k - 1, [1]), out: hin}));
      x = hin;
    }
    b.add(
      await mv({label: `${Lk}/adapter`, weight: W('dep.adapter'), layout: 'oi', x, y}),
      await norm(gpu, {label: `${Lk}/layer_0/sa_pre_norm`, x: y, out: dpre, dim: DD, norm: rms('dep.0.sa.pre_norm', dm.rms_norm_eps)}),
    );
    b.tap(`dep.L${k}.in`, y);
    for (let l = 0; l < dm.num_layers; l++) {
      const p = `dep.${l}.`;
      const L = `${Lk}/layer_${l}`;
      const eps = dm.rms_norm_eps;
      const kRing = ringOf(dK, l, capDep, DHD);
      const vRing = ringOf(dV, l, capDep, DHD);
      const last = l + 1 === dm.num_layers;
      b.add(
        await mv({label: `${L}/self_attn/qkv`, weight: W(p + 'sa.wqkv'), layout: 'oi', x: dpre, y: dqkv}),
        await ringWrite(gpu, {
          label: `${L}/self_attn/kv_write`, width: DHD, capacity: capDep, staticPos: k,
          pairs: [
            {src: subview(dqkv, DHD, [DHD]), ring: kRing},
            {src: subview(dqkv, 2 * DHD, [DHD]), ring: vRing},
          ],
        }),
        await attention(gpu, {
          label: `${L}/self_attn/attend`, q: subview(dqkv, 0, [DHD]), k: kRing, v: vRing, out: dattn,
          numHeads: dm.num_heads, headDim: dm.head_dim, capacity: capDep, validAdd: k + 1, qScale: 1,
        }),
        await mv({label: `${L}/self_attn/out`, weight: W(p + 'sa.wo'), layout: 'oi', x: dattn, y: dout}),
        await normResidual(gpu, {
          label: `${L}/self_attn/post_norm+ffn_pre_norm`, x: dout, residual: y, out: dpre, dim: DD,
          norm: rms(p + 'sa.post_norm', eps), norm2: rms(p + 'ffn.pre_norm', eps),
        }),
        await mv({label: `${L}/ffn/w1`, weight: W(p + 'ffn.w1'), layout: 'oi', x: dpre, y: df1, bias: W(p + 'ffn.b1'), activation: 'gelu'}),
        await mv({label: `${L}/ffn/w2`, weight: W(p + 'ffn.w2'), layout: 'oi', x: df1, y: df2, bias: W(p + 'ffn.b2')}),
        await normResidual(gpu, {
          label: last ? `${L}/ffn/post_norm+final_ln` : `${L}/ffn/post_norm+next_sa_pre_norm`,
          x: df2, residual: y, out: dpre, dim: DD, norm: rms(p + 'ffn.post_norm', eps),
          norm2: last
            ? {kind: 'layer', scale: W('dep.final_ln.scale'), bias: W('dep.final_ln.bias'), eps: dm.final_layer_norm_eps}
            : rms(`dep.${l + 1}.sa.pre_norm`, eps),
        }),
      );
      b.tap(`dep.L${k}.layer${l}.out`, y);
    }
    const base = tg.num_reserved + k * CB;
    const lk = subview(logits, k * CB, [CB]);
    b.add(
      await mv({
        label: `${Lk}/logits`, weight: W('dep.logits.w'), layout: 'oi', x: dpre, y: lk,
        bias: W('dep.logits.b'), outRange: {start: base, count: CB},
      }),
      await sample(gpu, {
        label: `${Lk}/sample`, logits: lk, logitsAreRange: true, start: base, count: CB,
        softCap: tg.logit_soft_cap, writeBack: true, params: sampling, counter: frame, salt: k,
        tokens, outIndex: k, forced, indexOut: codec,
      }),
    );
  }
  b.segment('tail');
  b.add(await advanceCounters(gpu, [frame], 1, 'depthformer/advance_frame'));
  return {encOut, h, logits, rings: [saK, saV, xaK, xaV, tokens, codec, logits], derivedBytes: 0, stats: {samplerBarriers: TOPK_BARRIERS}};
}
