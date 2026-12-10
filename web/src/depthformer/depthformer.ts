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
 *                  token (fed to the next level by an on-GPU gather)
 *   tail           frame counter += 1
 *
 * State (s7) lives in GPU buffers: the frame counter (`CounterSet`), the
 * previous frame's tokens (`tokens`, which is also where the depth levels
 * write; the temporal input gather reads it before level 0 overwrites it),
 * and four KV rings per temporal layer. Rings have capacity horizon + 1 = 42
 * (41 past frames + the current one): the current K/V is written to slot
 * frame % 42 *before* attention and attention covers min(frame + 1, 42)
 * slots. That is the golden 41-slot rule (current used directly, then
 * stored) with one extra slot; softmax is permutation invariant (NoPE), so it
 * is the same math. Depth K/V are per-frame scratch indexed by level; level
 * k only reads slots 0..k, written earlier in the same frame, so they need
 * no clearing.
 *
 * Outputs: `codecTokens` (u32[12], codec indices token - 6 - 1024 * level, in
 * level order) and `tokens` (u32[12], unique ids). Debug tensors (encoder
 * output, temporal output, the 12 x 1024 soft-capped logits the draws saw)
 * are ordinary buffers of the production plan and can be read back after a
 * frame at no extra cost; per-layer activations are copied out only by the
 * separate `tracePlan` (option `trace`), never by `plan`.
 *
 * Weights stay in their stored dtype (f32 or f16 matrices / embedding
 * tables); 1-D vectors (norm scales, biases) and attention sinks are uploaded
 * as f32 (the kernels take f32 for those; < 0.3 MB).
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
import {buildCondTokens, type Conditioning} from './cond.js';
import {parseDepthformerMeta, type DepthformerMeta} from './meta.js';

export interface DepthformerOptions {
  /** Also build `tracePlan`, which copies per-layer activations out (tests). */
  trace?: boolean;
  /** Initial sampling parameters (golden defaults: T 1.3, top_k 40, seed 0). */
  temperature?: number;
  topK?: number;
  seed?: number;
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
  macs = 0;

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
    /** u32 counters: [0] = frames done. */
    counters: Tensor;
    /** Trace buffers (filled by `tracePlan`) by golden name, e.g. 'tmp.3.after_sa'. */
    trace: Map<string, Tensor>;
  };
  readonly sampling: SamplingParams;
  /** ParamBlocks to flush before each submit (pass to StepRunner `params`). */
  readonly params: Flushable[];
  readonly meta: DepthformerMeta;
  readonly stats: DepthformerStats;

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
    },
  ) {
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
    this.condHost = new Int32Array(init.meta.conditioning.num_tokens).fill(-1);
    this.condScratch = new Int32Array(init.meta.conditioning.num_tokens);
    this.forcedHost = new Int32Array(init.meta.target.num_levels).fill(-1);
  }

  /** Opens a bundle directory URL (f32 or f16 export), uploads it and builds the engine. */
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
   * (upload with `depthformerUploadDtype`). The weights are not copied.
   */
  static async create(gpu: Gpu, weights: WeightStore, rawMeta: Record<string, unknown>, opts: DepthformerOptions = {}): Promise<Depthformer> {
    const meta = parseDepthformerMeta(rawMeta);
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
    const nCond = meta.conditioning.num_tokens;

    const reg = new BufferRegistry(gpu, 'depthformer/');
    const traceReg = opts.trace ? new BufferRegistry(gpu, 'depthformer/trace/') : null;
    const counters = new CounterSet(gpu, ['frame'], 'depthformer/counters');
    const frame = counters.counter('frame');
    const sampling = createSamplingParams(gpu, {
      temperature: opts.temperature ?? 1.3,
      topK: opts.topK ?? 40,
      seed: opts.seed ?? 0,
    });
    try {
      // ---- inputs, outputs, state ----
      const cond = reg.alloc('cond', [nCond], 'i32', buildCondTokens(meta.conditioning));
      const forced = reg.alloc('forced', [NL], 'i32', new Int32Array(NL).fill(-1));
      const tokens = reg.alloc('tokens', [NL], 'u32', new Uint32Array(NL).fill(tg.sos_id));
      const codec = reg.alloc('codec_tokens', [NL], 'u32');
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

      const b = new PlanBuilder('depthformer', traceReg);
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
        const ring = {counter: frame, capacity: capSa};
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
            out: attn, numHeads: tm.num_heads, headDim: tm.head_dim, capacity: ring.capacity, counter: frame, validAdd: 1,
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

      const stateBytes = reg.bytes() + counters.state.buffer.size + sampling.buffer.size;
      const stats: DepthformerStats = {
        dispatches: b.plan.dispatchCount,
        segments: b.plan.segmentLabels.length,
        weightBytesReadPerFrame: b.weightBytes,
        matvecMacsPerFrame: b.macs,
        weightBytes: weights.totalBytes,
        stateBytes,
        totalBytes: weights.totalBytes + stateBytes + (traceReg?.bytes() ?? 0),
      };
      const df = new Depthformer(gpu, weights, reg, traceReg, counters, [saK, saV, xaK, xaV, tokens, codec, logits], {
        meta, plan: b.plan, trace: b.trace, taps: b.taps,
        tensors: {codec, tokens, forced, cond, enc: encOut, h, logits},
        sampling, stats,
      });
      df.condHost.set(buildCondTokens(meta.conditioning));
      sampling.flush();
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
