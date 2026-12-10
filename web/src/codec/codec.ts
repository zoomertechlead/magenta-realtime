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
 * Streaming SpectroStream decoder (mrt2_small codec) on WebGPU.
 *
 * One step = one 40 ms frame: 12 RVQ tokens (a u32 tensor on the GPU, e.g.
 * the Depthformer's `codecTokens`) -> 1920 x 2 interleaved f32 samples in
 * `audio`. Spec: web/tools/codec_golden.py; every size comes from the codec
 * bundle's `meta`.
 *
 *   const codec = await Codec.load(gpu, '/models/mrt2_small/codec', {tokens});
 *   plan.add(codec.plan);              // or: new StepRunner(gpu, {plan: codec.plan, readback: [regionOf(codec.audio)]})
 *   ... one submit per frame ...
 *   codec.reset();                     // back to the initial stream state
 *
 * Everything (pipelines, buffers, bind groups, uniforms) is built in
 * `create()`; `plan` is a pre-recorded list of ~30 dispatches with no CPU
 * involvement: the step counter that drives the ring-buffer state and the
 * lookahead mask is advanced by the plan's last dispatch.
 *
 * State. All streaming state lives in GPU ring buffers (see conv.ts): every
 * conv input tensor keeps its last H frames (H = kt-1 for a conv,
 * floor((kt-1)/st) for a transposed conv) in the slots that this step does
 * not overwrite. The transposed convs are evaluated in gather form, so the
 * golden model's pre-bias "carry" is represented by its equivalent, the
 * input history (codec_golden.py: "Either realisation is fine"); see
 * `debug.ts` for the conversion used by the tests. Other state: the
 * overlap-add tail (in place) and the step counter (lookahead countdown =
 * max(0, lookahead - T * steps)).
 *
 * Debugging: every layer output stays in its buffer until the next step, so
 * `readIntermediate()` / `readState()` read them after a step without any
 * extra work in the production plan.
 */

import type {Bundle, Progress, WeightStore} from '../bundle/bundle.js';
import {openBundle} from '../bundle/bundle.js';
import type {Gpu} from '../gpu/device.js';
import {BufferRegistry, readTensor, reshape, type Tensor} from '../gpu/buffers.js';
import {Plan, type Dispatch} from '../gpu/plan.js';
import {embed} from '../kernels/embed.js';
import {CounterSet, advanceCounters} from '../kernels/state.js';
import type {Counter} from '../kernels/common.js';
import {
  convGeometry,
  gpuConvLimits,
  resolveConvTile,
  ringElements,
  ringSlot,
  splitKScratch,
  streamConv,
  streamConvMacs,
  type ConvGeometry,
  type ConvStats,
  type RingView,
  type StreamConvArgs,
  type StreamConvBuilt,
  type TileConfig,
} from './conv.js';
import {floatToInt16Packed, istftSynthesis, istftSynthesisMacs, overlapAddInterleaved, type Int16Spec} from './istft.js';

// ---------------------------------------------------------------------------
// Bundle meta (the subset used here; written by tools/codec_export.py).
// ---------------------------------------------------------------------------

export interface CodecBlockMeta {
  name: string;
  groups: number;
  stride: [number, number];
  convt_kernel: [number, number];
  conv_kernel: [number, number];
  cin: number;
  cout: number;
  t_in: number;
  t_out: number;
  f_in: number;
  f_out: number;
  convt_pad_f_left: number;
  shortcut_conv: boolean;
}

export interface CodecOpMeta {
  name: string;
  op: string;
  macs: number;
  kernel?: [number, number];
  cin?: number;
  cout?: number;
  t_in?: number;
  f_in?: number;
  pad_f?: [number, number];
  groups?: number;
  [k: string]: unknown;
}

export interface CodecMeta {
  samples_per_frame: number;
  stft_frames_per_step: number;
  num_audio_channels: number;
  rvq: {num_levels: number; codebook_size: number; dim: number; tensor: string};
  input_layer: {embed_dim: number; bins: number; channels: number};
  num_groups: number;
  group_split_after: string;
  blocks: CodecBlockMeta[];
  istft: {frame_length: number; hop: number; num_bins: number; basis: string; fft_length?: number; window?: string};
  lookahead_stft_frames: number;
  int16: {gain: number; scale: number; offset: number; rounding: string};
  ops: CodecOpMeta[];
  state: Array<{name: string; shape: number[]; kind: string; dtype: string; init: number}>;
  total_macs_per_step: number;
}

export interface CodecOptions {
  /** u32 [num_levels] RVQ indices, in level order, valid when the plan runs. */
  tokens: Tensor;
  /** Also convert the audio to int16 on the GPU (`audioInt16`). */
  int16?: boolean;
  /** Split-K target for layers without a tuned splitK: parallelism to aim
   * for, in 64-thread workgroups; default 256. */
  targetWorkgroups?: number;
  /** Per-layer tiles, e.g. from `calibrateCodec()` on the target device
   * (JSON). Layers not listed (or with an invalid entry: warning) use
   * `defaultConvTile()`. Tuning changes speed, not results beyond f32
   * round-off (summation order). */
  tuning?: CodecTuning;
  /** Programmatic tile choice (experiments, tests): called per conv layer
   * after `tuning`; return a tile (with splitK) or undefined for the
   * default. */
  tileFn?: (name: string, geo: ConvGeometry, current: TileConfig) => TileConfig | undefined;
  /** Compute only half of the iSTFT basis columns using its symmetry
   * (default true when meta says real iDFT + Hann window). */
  istftSymmetry?: boolean;
  /** Compensated (Dot2) accumulation in the iSTFT synthesis matmul, default
   * true: the synthesis is ill-conditioned and plain f32 accumulation was
   * the decoder's largest error source (see istft.ts). */
  istftCompensated?: boolean;
  label?: string;
}

/**
 * Per-layer conv schedules (JSON-serializable). Keys are conv layer names:
 * 'input/first', 'input/b1', 'input/b2', 'iru/conv_a', 'iru/conv_b',
 * '<block>/convT', '<block>/conv', '<block>/shortcut', 'output/conv'.
 */
export interface CodecTuning {
  version: 1;
  /** Free-form provenance (adapter, browser, date). */
  device?: string;
  layers: Record<string, TileConfig>;
}

/** A conv layer of the built codec (for calibration / inspection). */
export interface CodecConvLayer {
  name: string;
  args: StreamConvArgs;
  built: StreamConvBuilt;
  /** Tile from opts.tuning (else the default). */
  tuned: boolean;
}

/** Per-op bookkeeping for profiling (one plan segment per op). */
export interface CodecLayerInfo {
  /** meta.ops name, e.g. 'block5/conv' (also the plan segment label). */
  name: string;
  macs: number;
  dispatches: number;
  splitK?: number;
  /** Tile (TM x TN) of the conv kernel. */
  tile?: string;
  workgroups: number;
  /** Bytes each op must touch at least once (weights + inputs incl. history
   * + outputs). */
  minBytes: number;
  /** Of which weight bytes (read once per frame at least). */
  weightBytes: number;
  /** MACs issued by the kernel (incl. padding of partial tiles), if known. */
  executedMacs?: number;
  /** Conv layers: the tile in use and its hardware-independent costs. */
  config?: TileConfig;
  stats?: ConvStats;
  /** Sub-layers sharing this entry's plan segment ('input': 3 convs). */
  parts?: CodecLayerInfo[];
}

interface Intermediate {
  view: RingView;
  /** Golden layout converter (default [G, T, F, C] from the ring). */
  kind: 'ring' | 'split' | 'plain';
  shape: number[];
}

type StateEntry =
  | {kind: 'hist'; view: RingView; frames: number; elu: boolean}
  | {kind: 'convT_history'; view: RingView; frames: number; block: CodecBlockMeta}
  | {kind: 'tail'; t: Tensor}
  | {kind: 'countdown'};

/** Uploads a codec bundle in its stored dtypes (biases of the input layer
 * as f32, which matvec requires; `istft/window` is not needed). */
export async function uploadCodecWeights(
  gpu: Gpu,
  bundle: Bundle,
  opts: {precision?: CodecWeightPrecision; onProgress?: (p: Progress) => void} = {},
): Promise<WeightStore> {
  const p = opts.precision ?? 'keep';
  const early = /^(input|iru|block0|block1)\//;
  return bundle.upload(gpu, {
    select: (name) => name !== 'istft/window',
    dtype: (name) => {
      if (name.startsWith('input/') && name.endsWith('/b')) return 'f32';
      if (name.endsWith('/w') && (p === 'f16' || (p === 'f16-early' && early.test(name)))) return 'f16';
      return 'keep';
    },
    onProgress: opts.onProgress,
    label: 'codec',
  });
}

/**
 * Device precision of the conv / dense weights at upload (default 'keep':
 * as stored in the bundle). Opt-in, lossy for an f32 bundle:
 *  - 'f16-early': f16 for the weight-bandwidth-bound layers (input layer,
 *    iru, block0, block1: 127 of the 146 MB of f32 weights read per frame),
 *    f32 for the compute-bound blocks 2-6 and the output conv;
 *  - 'f16': every conv / dense weight (like the codec_f16 bundle).
 * Activations and accumulation stay f32. See test/codec/codec.test.ts for
 * the measured SNR against the f32 golden.
 */
export type CodecWeightPrecision = 'keep' | 'f16' | 'f16-early';

export class Codec {
  readonly plan: Plan;
  /** [samples_per_frame, channels] f32, interleaved L R L R. */
  readonly audio: Tensor;
  /** [samples_per_frame * channels / 2] u32 = packed int16 (if opts.int16). */
  readonly audioInt16: Tensor | null;
  readonly layers: CodecLayerInfo[];
  readonly int16Spec: Int16Spec;
  private readonly inter = new Map<string, Intermediate>();
  private readonly states = new Map<string, StateEntry>();
  private ownedWeights: WeightStore | null = null;
  /** Conv layers in plan order (args, dispatches, tile). */
  convLayers: CodecConvLayer[] = [];

  private constructor(
    private readonly gpu: Gpu,
    readonly meta: CodecMeta,
    readonly weights: WeightStore,
    private readonly reg: BufferRegistry,
    readonly counters: CounterSet,
    readonly step: Counter,
    plan: Plan,
    audio: Tensor,
    audioInt16: Tensor | null,
    layers: CodecLayerInfo[],
  ) {
    this.plan = plan;
    this.audio = audio;
    this.audioInt16 = audioInt16;
    this.layers = layers;
    this.int16Spec = {gain: meta.int16.gain, scale: meta.int16.scale, offset: meta.int16.offset};
  }

  /** Opens a bundle URL (e.g. '/models/mrt2_small/codec'), uploads and builds. */
  static async load(
    gpu: Gpu,
    url: string,
    opts: CodecOptions & {cache?: boolean; weightPrecision?: CodecWeightPrecision; onProgress?: (p: Progress) => void},
  ): Promise<Codec> {
    const bundle = await openBundle(url, {cache: opts.cache});
    const weights = await uploadCodecWeights(gpu, bundle, {precision: opts.weightPrecision, onProgress: opts.onProgress});
    try {
      const codec = await Codec.create(gpu, weights, bundle.meta as unknown as CodecMeta, opts);
      codec.ownedWeights = weights;
      return codec;
    } catch (e) {
      weights.destroy();
      throw e;
    }
  }

  /** Builds the codec on already uploaded weights (see uploadCodecWeights). */
  static async create(gpu: Gpu, w: WeightStore, meta: CodecMeta, opts: CodecOptions): Promise<Codec> {
    const label = opts.label ?? 'codec';
    const reg = new BufferRegistry(gpu, `${label}/`);
    const counters = new CounterSet(gpu, ['step'], `${label}/counters`);
    const step = counters.counter('step');
    const plan = new Plan(label);
    const layers: CodecLayerInfo[] = [];
    const inter = new Map<string, Intermediate>();
    const states = new Map<string, StateEntry>();
    const opMeta = (name: string): CodecOpMeta => {
      const o = meta.ops.find((x) => x.name === name);
      if (!o) throw new Error(`codec meta has no op ${name}`);
      return o;
    };
    const ring = (name: string, v: Omit<RingView, 't'>): RingView => ({...v, t: reg.alloc(name, [ringElements(v)])});
    const T = meta.stft_frames_per_step;
    const limits = gpuConvLimits(gpu);
    const target = opts.targetWorkgroups ?? 256;

    // ---- geometry: one conv-input ring per layer input ----
    const il = meta.input_layer;
    const iruA = opMeta('iru/conv_a');
    const iruB = opMeta('iru/conv_b');
    const outOp = opMeta('output/conv');
    const kA = iruA.kernel!;
    const kB = iruB.kernel!;
    const kO = outOp.kernel!;
    const histT = (blk: CodecBlockMeta) => Math.floor((blk.convt_kernel[0] - 1) / blk.stride[0]);

    // Rings. Slots = history needed by the consumer + frames per step.
    const xIru = ring('iru/x', {groups: 1, slots: kA[0] - 1 + 1, frames: 1, freq: il.bins, channels: il.channels});
    // conv_a's output feeds only conv_b (through ELU): stored ELU'd.
    const aIru = ring('iru/a', {groups: 1, slots: kB[0] - 1 + 1, frames: 1, freq: il.bins, channels: iruA.cout!});
    const blockIn: RingView[] = meta.blocks.map((b) =>
      ring(`${b.name}/x`, {groups: b.groups, slots: histT(b) + b.t_in, frames: b.t_in, freq: b.f_in, channels: b.cin}));
    const last = meta.blocks[meta.blocks.length - 1];
    const xOut = ring('output/x', {
      groups: meta.num_groups, slots: kO[0] - 1 + last.t_out, frames: last.t_out, freq: last.f_out, channels: last.cout / (last.groups === 1 ? meta.num_groups : 1),
    });
    const bins = meta.istft.num_bins;
    const spec = ring('output/spec', {groups: meta.num_groups, slots: T, frames: T, freq: bins, channels: outOp.cout!});

    // ---- conv layers are declared first (tiles resolved, split-K scratch
    // sized), then built in plan order ----
    type ConvDecl = Omit<StreamConvArgs, 'label' | 'counter' | 'scratch' | 'targetWorkgroups' | 'tile' | 'splitK'>;
    type Item =
      | {kind: 'conv'; name: string; segment: string; args: ConvDecl; macs: number}
      | {kind: 'op'; name: string; build: () => Promise<Dispatch[]>; macs: number; minBytes: number; weightBytes: number; executedMacs?: number};
    const items: Item[] = [];
    const conv = (name: string, args: ConvDecl, segment = name) => {
      items.push({kind: 'conv', name, segment, args, macs: streamConvMacs(args)});
    };
    const bytesOf = (t: Tensor) => numelOf(t) * (t.dtype === 'f16' ? 2 : 4);

    // ---- 0. RVQ lookup ----
    const rvq = meta.rvq;
    const D = rvq.dim;
    const e = reg.alloc('rvq/e', [D]);
    const cb = w.get(rvq.tensor);
    const rvqBytes = (rvq.num_levels * D * bytesOf(cb)) / numelOf(cb);
    items.push({
      kind: 'op', name: 'rvq', macs: 0, minBytes: rvqBytes + rvq.num_levels * 4 + D * 4, weightBytes: rvqBytes,
      build: async () => [await embed(gpu, {
        label: `${label}/rvq`,
        table: reshape(cb, [cb.shape[0] * cb.shape[1], D]),
        ids: opts.tokens,
        out: e,
        channels: rvq.num_levels,
        channelOffsets: Array.from({length: rvq.num_levels}, (_, q) => q * rvq.codebook_size),
      })],
    });

    // ---- 1. input layer: h = e@Wf + bf + ELU(e@W1 + b1)@W2 + b2 -> iru/x
    // ring, as three 1x1 convs on one position (weights 'io' = [Cin, Cout]) ----
    const N = il.bins * il.channels;
    const point = (t: Tensor, channels: number, slots = 1): RingView => ({t, groups: 1, slots, frames: 1, freq: 1, channels});
    const dense = (n: string) => {
      const wt = w.get(`${n}/w`);
      return reshape(wt, [1, 1, wt.shape[0], wt.shape[1]]);
    };
    const eIn = point(e, D);
    const hFirst = point(reg.alloc('input/first_out', [N]), N);
    const hB1 = point(reg.alloc('input/b1_out', [N]), N);
    conv('input/first', {x: eIn, elu: false, weight: dense('input/first'), bias: w.get('input/first/b'), stride: [1, 1], padF: 0, y: hFirst}, 'input');
    // b1's only consumer is ELU(.) @ W2: stored ELU'd.
    conv('input/b1', {x: eIn, elu: false, eluOut: true, weight: dense('input/b1'), bias: w.get('input/b1/b'), stride: [1, 1], padF: 0, y: hB1}, 'input');
    conv('input/b2', {
      x: hB1, elu: false, weight: dense('input/b2'), bias: w.get('input/b2/b'), stride: [1, 1], padF: 0,
      y: point(xIru.t, N, xIru.slots), residual: {src: hFirst, upsample: [1, 1]},
    }, 'input');
    inter.set('input', {view: xIru, kind: 'ring', shape: [1, 1, il.bins, il.channels]});

    // ---- 2. input residual unit ----
    const padSame = (k: number) => (k - 1) >> 1;
    conv('iru/conv_a', {x: xIru, elu: true, eluOut: true, weight: w.get('iru/conv_a/w'), bias: w.get('iru/conv_a/b'), stride: [1, 1], padF: iruA.pad_f?.[0] ?? padSame(kA[1]), y: aIru});
    conv('iru/conv_b', {
      x: aIru, elu: false, weight: w.get('iru/conv_b/w'), bias: w.get('iru/conv_b/b'), stride: [1, 1], padF: iruB.pad_f?.[0] ?? padSame(kB[1]), y: blockIn[0],
      residual: {src: xIru, upsample: [1, 1]},
    });
    states.set('iru/conv_a/hist', {kind: 'hist', view: xIru, frames: kA[0] - 1, elu: true});
    states.set('iru/conv_b/hist', {kind: 'hist', view: aIru, frames: kB[0] - 1, elu: false});
    inter.set('iru', {view: blockIn[0], kind: 'ring', shape: [1, 1, il.bins, il.channels]});

    // ---- 3.-9. upsampling residual blocks ----
    for (let i = 0; i < meta.blocks.length; i++) {
      const b = meta.blocks[i];
      const x = blockIn[i];
      const G = b.groups;
      const kc = b.conv_kernel;
      // u feeds only the block's conv (through ELU): stored ELU'd.
      const u = ring(`${b.name}/u`, {groups: G, slots: kc[0] - 1 + b.t_out, frames: b.t_out, freq: b.f_out, channels: b.cout});
      const y = i + 1 < meta.blocks.length ? blockIn[i + 1] : xOut;
      let sc: RingView = x;
      if (b.shortcut_conv) {
        sc = ring(`${b.name}/sc`, {groups: G, slots: b.t_in, frames: b.t_in, freq: b.f_in, channels: b.cout});
        conv(`${b.name}/shortcut`, {
          x, elu: false, weight: reshape(w.get(`${b.name}/shortcut/w`), [1, 1, b.cin, b.cout]), bias: w.get(`${b.name}/shortcut/b`),
          stride: [1, 1], padF: 0, y: sc,
        });
      }
      conv(`${b.name}/convT`, {
        x, elu: true, eluOut: true, weight: w.get(`${b.name}/convT/w`), bias: w.get(`${b.name}/convT/b`), stride: b.stride, padF: b.convt_pad_f_left, y: u,
      });
      conv(`${b.name}/conv`, {
        x: u, elu: false, weight: w.get(`${b.name}/conv/w`), bias: w.get(`${b.name}/conv/b`), stride: [1, 1], padF: padSame(kc[1]), y,
        residual: {src: sc, upsample: b.stride},
      });
      states.set(`${b.name}/convT/carry`, {kind: 'convT_history', view: x, frames: histT(b), block: b});
      states.set(`${b.name}/conv/hist`, {kind: 'hist', view: u, frames: kc[0] - 1, elu: false});
      const split = b.name === meta.group_split_after;
      inter.set(b.name, {view: y, kind: split ? 'split' : 'ring', shape: [split ? 1 : y.groups, b.t_out, b.f_out, b.cout]});
    }

    // ---- 10. output conv -> spectra [G, T, bins, 2] ----
    conv('output/conv', {
      x: xOut, elu: true, weight: w.get('output/conv/w'), bias: w.get('output/conv/b'), stride: [1, 1], padF: outOp.pad_f?.[0] ?? padSame(kO[1]), y: spec,
    });
    states.set('output/conv/hist', {kind: 'hist', view: xOut, frames: kO[0] - 1, elu: true});
    inter.set('output', {view: spec, kind: 'plain', shape: [spec.groups, T, bins, spec.channels]});

    // ---- 11.-13. lookahead mask + iSTFT synthesis + overlap-add ----
    const L = meta.istft.frame_length;
    const hop = meta.istft.hop;
    if (L !== 2 * hop) throw new Error(`codec: overlap-add implemented for frame_length = 2 * hop (got ${L}, ${hop})`);
    const G = meta.num_groups;
    const frames = reg.alloc('istft/frames', [G, T, L]);
    const tail = reg.alloc('istft/ola_tail', [G, L - hop]);
    const audio = reg.alloc('audio', [T * hop, G]);
    if (T * hop !== meta.samples_per_frame || G !== meta.num_audio_channels) throw new Error('codec: inconsistent meta sizes');
    const basis = w.get(meta.istft.basis);
    // Real inverse DFT (fft_length = frame_length) times a symmetric (Hann)
    // window: basis columns n and L-n are (anti)symmetric, half is enough.
    const symmetric = meta.istft.fft_length === L && /hann/i.test(meta.istft.window ?? '') && opts.istftSymmetry !== false;
    const basisBytes = bytesOf(basis) * (symmetric ? (L / 2 + 1) / L : 1);
    items.push({
      kind: 'op', name: 'istft/synthesis', macs: opMeta('istft/synthesis').macs,
      executedMacs: istftSynthesisMacs(G, T, bins, L, symmetric),
      minBytes: basisBytes + (G * T * (2 * bins + L)) * 4, weightBytes: basisBytes,
      build: async () => [await istftSynthesis(gpu, {
        label: `${label}/istft/synthesis`, spec: reshape(spec.t, [G, T, bins, 2]), basis, frames, groups: G, framesPerStep: T,
        lookahead: meta.lookahead_stft_frames, counter: step, symmetric, compensated: opts.istftCompensated,
      })],
    });
    items.push({
      kind: 'op', name: 'istft/overlap_add', macs: 0, minBytes: (G * T * L + 2 * G * hop + T * hop * G) * 4, weightBytes: 0,
      build: async () => [await overlapAddInterleaved(gpu, {
        label: `${label}/istft/overlap_add`, frames, tail, out: audio, groups: G, framesPerStep: T, hop,
      })],
    });
    inter.set('istft_frames', {view: {t: frames, groups: G, slots: T, frames: T, freq: 1, channels: L}, kind: 'plain', shape: [G, T, L]});
    inter.set('audio', {view: {t: audio, groups: 1, slots: 1, frames: 1, freq: T * hop, channels: G}, kind: 'plain', shape: [T * hop, G]});
    inter.set('rvq', {view: {t: e, groups: 1, slots: 1, frames: 1, freq: 1, channels: D}, kind: 'plain', shape: [D]});
    states.set('istft/ola_tail', {kind: 'tail', t: tail});
    states.set('lookahead/countdown', {kind: 'countdown'});

    // ---- 14. optional int16, then advance the step counter ----
    let audioInt16: Tensor | null = null;
    if (opts.int16) {
      audioInt16 = reg.alloc('audio_int16', [(T * hop * G) / 2], 'u32');
      const a16 = audioInt16;
      items.push({
        kind: 'op', name: 'int16', macs: 0, minBytes: T * hop * G * 6, weightBytes: 0,
        build: async () => [await floatToInt16Packed(gpu, {label: `${label}/int16`, x: audio, out: a16, spec: {gain: meta.int16.gain, scale: meta.int16.scale, offset: meta.int16.offset}})],
      });
    }
    items.push({kind: 'op', name: 'step', macs: 0, minBytes: 4, weightBytes: 0, build: async () => [await advanceCounters(gpu, [step], 1, `${label}/advance_step`)]});

    for (const s of meta.state) {
      if (!states.has(s.name)) throw new Error(`codec: state ${s.name} from meta is not modelled`);
    }

    // ---- resolve tiles (tuning, else defaults), size the split-K scratch ----
    const tuning = opts.tuning?.layers ?? {};
    const resolved = new Map<string, {tile: TileConfig; tuned: boolean; note?: string}>();
    let scratchElems = 4;
    for (const it of items) {
      if (it.kind !== 'conv') continue;
      const geo = convGeometry(it.args);
      let r = resolveConvTile(geo, tuning[it.name], {targetWorkgroups: target, limits});
      if (r.note) console.warn(`codec: tuning for ${it.name} ignored: ${r.note}`);
      const alt = opts.tileFn?.(it.name, geo, r.tile);
      if (alt) {
        r = resolveConvTile(geo, alt, {targetWorkgroups: target, limits});
        if (r.note) throw new Error(`codec: tileFn tile for ${it.name} is invalid: ${r.note}`);
      }
      resolved.set(it.name, r);
      scratchElems = Math.max(scratchElems, splitKScratch(it.args, r.tile.splitK!));
    }
    const scratch = reg.alloc('splitk_scratch', [scratchElems]);

    // ---- build, in plan order ----
    const convs: CodecConvLayer[] = [];
    for (const it of items) {
      if (it.kind === 'op') {
        const ds = await it.build();
        plan.segment(it.name).add(ds);
        layers.push({
          name: it.name, macs: it.macs, dispatches: ds.length, workgroups: ds.reduce((a, d) => a + d.workgroups[0] * d.workgroups[1] * d.workgroups[2], 0),
          minBytes: it.minBytes, weightBytes: it.weightBytes, ...(it.executedMacs !== undefined ? {executedMacs: it.executedMacs} : {}),
        });
        continue;
      }
      const r = resolved.get(it.name)!;
      const args: StreamConvArgs = {...it.args, label: `${label}/${it.name}`, counter: step, scratch, tile: r.tile, targetWorkgroups: target};
      const built = await streamConv(gpu, args);
      convs.push({name: it.name, args, built, tuned: r.tuned});
      plan.segment(it.segment).add(built.dispatches);
      const wBytes = bytesOf(args.weight);
      const inBytes = args.x.groups * (convGeometry(args).hist + args.x.frames) * args.x.freq * args.x.channels * 4;
      const outBytes = args.y.groups * args.y.frames * args.y.freq * args.y.channels * 4;
      const resBytes = args.residual ? ringElements({...args.residual.src, slots: args.residual.src.frames}) * 4 : 0;
      const info: CodecLayerInfo = {
        name: it.name,
        macs: it.macs,
        executedMacs: built.stats.issuedMacs,
        dispatches: built.dispatches.length,
        splitK: built.splitK,
        tile: built.stats.tile,
        workgroups: built.dispatches.reduce((a, d) => a + d.workgroups[0] * d.workgroups[1] * d.workgroups[2], 0),
        minBytes: wBytes + inBytes + outBytes + resBytes,
        weightBytes: wBytes,
        config: built.tile,
        stats: built.stats,
      };
      // the input layer's three convs share one profiling segment / entry
      const prev = layers[layers.length - 1];
      if (it.segment !== it.name && prev && prev.name === it.segment) {
        prev.macs += info.macs;
        prev.executedMacs = (prev.executedMacs ?? 0) + info.executedMacs!;
        prev.dispatches += info.dispatches;
        prev.workgroups += info.workgroups;
        prev.minBytes += info.minBytes;
        prev.weightBytes += info.weightBytes;
        prev.parts = [...(prev.parts ?? []), info];
      } else if (it.segment !== it.name) {
        layers.push({...info, name: it.segment, parts: [info]});
      } else {
        layers.push(info);
      }
    }

    const codec = new Codec(gpu, meta, w, reg, counters, step, plan, audio, audioInt16, layers);
    for (const [k, v] of inter) codec.inter.set(k, v);
    for (const [k, v] of states) codec.states.set(k, v);
    codec.convLayers = convs;
    codec.reset();
    return codec;
  }

  /** The tuning actually in use (JSON; feed back via `opts.tuning`). */
  tuning(): CodecTuning {
    const layers: Record<string, TileConfig> = {};
    for (const c of this.convLayers) layers[c.name] = c.built.tile;
    return {version: 1, layers};
  }

  /** Restores the initial stream state (zero history/tail, step 0). Queue-
   * ordered: takes effect for the next submitted step. */
  reset(): void {
    this.reg.clearAll();
    this.counters.reset({step: 0});
  }

  /** GPU bytes owned by the codec (activations, state, scratch; not weights). */
  get activationBytes(): number {
    return this.reg.bytes();
  }

  /** Steps run since the last reset (reads the GPU counter). */
  async stepsRun(): Promise<number> {
    const c = (await readTensor(this.gpu, this.counters.state)) as Uint32Array;
    return c[this.step.index];
  }

  names(): {intermediates: string[]; states: string[]} {
    return {intermediates: [...this.inter.keys()], states: [...this.states.keys()]};
  }

  /**
   * Reads a layer output of the last step, in the golden layout
   * (codec_golden.py intermediate names: rvq, input, iru, block0..block6,
   * output, istft_frames, audio). Slow path for tests.
   */
  async readIntermediate(name: string): Promise<{data: Float32Array; shape: number[]}> {
    const it = this.inter.get(name);
    if (!it) throw new Error(`codec: no intermediate ${name}`);
    const raw = (await readTensor(this.gpu, it.view.t)) as Float32Array;
    if (it.kind === 'plain') return {data: raw.slice(0, it.shape.reduce((a, b) => a * b, 1)), shape: it.shape};
    const s = (await this.stepsRun()) - 1;
    const v = it.view;
    const cur = gatherRing(raw, v, s, 0, v.frames, false);
    if (it.kind === 'ring') return {data: cur, shape: it.shape};
    // 'split': [G', T, F, C'] -> [1, T, F, G'*C'] (undo the group split).
    const [, Tn, F, C] = it.shape;
    const Cg = v.channels;
    const out = new Float32Array(Tn * F * C);
    for (let g = 0; g < v.groups; g++) {
      for (let t = 0; t < Tn; t++) {
        for (let f = 0; f < F; f++) {
          for (let c = 0; c < Cg; c++) out[(t * F + f) * C + g * Cg + c] = cur[((g * Tn + t) * F + f) * Cg + c];
        }
      }
    }
    return {data: out, shape: it.shape};
  }

  /**
   * Reads a state tensor after the last step (meta.state names). Conv
   * histories, the OLA tail and the countdown are returned exactly in the
   * golden layout. For `<block>/convT/carry` the realisation differs: this
   * returns `kind: 'convT_history'`, the ELU'd last H input frames
   * [G, H, F_in, C_in]; `convTCarryFromHistory()` (debug.ts) converts it to
   * the golden pre-bias carry.
   */
  async readState(name: string): Promise<{kind: 'golden' | 'convT_history'; data: Float32Array; shape: number[]; block?: CodecBlockMeta}> {
    const st = this.states.get(name);
    if (!st) throw new Error(`codec: no state ${name}`);
    const s = (await this.stepsRun()) - 1;
    switch (st.kind) {
      case 'hist':
      case 'convT_history': {
        const v = st.view;
        const raw = (await readTensor(this.gpu, v.t)) as Float32Array;
        const H = st.frames;
        const data = gatherRing(raw, v, s, v.frames - H, H, st.kind === 'hist' ? st.elu : true);
        const shape = [v.groups, H, v.freq, v.channels];
        return st.kind === 'hist' ? {kind: 'golden', data, shape} : {kind: 'convT_history', data, shape, block: st.block};
      }
      case 'tail': {
        const data = (await readTensor(this.gpu, st.t)) as Float32Array;
        return {kind: 'golden', data, shape: [...st.t.shape]};
      }
      case 'countdown': {
        const L = this.meta.lookahead_stft_frames;
        const T = this.meta.stft_frames_per_step;
        return {kind: 'golden', data: new Float32Array([Math.max(0, L - T * (s + 1))]), shape: []};
      }
    }
  }

  /** Frees GPU resources owned by the codec (and weights it loaded itself). */
  destroy(): void {
    this.reg.destroy();
    this.counters.state.buffer.destroy();
    this.ownedWeights?.destroy();
  }
}

function numelOf(t: Tensor): number {
  return t.shape.reduce((a, b) => a * b, 1);
}

/** Frames [t0, t0+n) of step s (t0 may be negative) as [G, n, F, C]. */
function gatherRing(raw: Float32Array, v: RingView, s: number, t0: number, n: number, elu: boolean): Float32Array {
  const fc = v.freq * v.channels;
  const out = new Float32Array(v.groups * n * fc);
  for (let g = 0; g < v.groups; g++) {
    for (let i = 0; i < n; i++) {
      // Before the first step (s < 0) the ring is all zeros anyway.
      const slot = ringSlot(v, Math.max(s, 0), t0 + i);
      const src = raw.subarray((g * v.slots + slot) * fc, (g * v.slots + slot + 1) * fc);
      const dst = out.subarray((g * n + i) * fc, (g * n + i + 1) * fc);
      if (!elu) dst.set(src);
      else for (let k = 0; k < fc; k++) dst[k] = src[k] > 0 ? src[k] : Math.expm1(src[k]);
    }
  }
  return out;
}
