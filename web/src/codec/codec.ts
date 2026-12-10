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

import type {Bundle, WeightStore} from '../bundle/bundle.js';
import {openBundle} from '../bundle/bundle.js';
import type {Gpu} from '../gpu/device.js';
import {BufferRegistry, readTensor, reshape, type Tensor} from '../gpu/buffers.js';
import {Plan, type Dispatch} from '../gpu/plan.js';
import {embed} from '../kernels/embed.js';
import {matvec} from '../kernels/matvec.js';
import {CounterSet, advanceCounters} from '../kernels/state.js';
import type {Counter} from '../kernels/common.js';
import {
  chooseSplitK,
  defaultTile,
  ringElements,
  ringSlot,
  splitKScratch,
  streamConv,
  type RingView,
  type StreamConvArgs,
} from './conv.js';
import {floatToInt16Packed, istftSynthesis, overlapAddInterleaved, type Int16Spec} from './istft.js';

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
  istft: {frame_length: number; hop: number; num_bins: number; basis: string};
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
  /** Split-K target (workgroups per conv); default 256. */
  targetWorkgroups?: number;
  label?: string;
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
export async function uploadCodecWeights(gpu: Gpu, bundle: Bundle): Promise<WeightStore> {
  return bundle.upload(gpu, {
    select: (name) => name !== 'istft/window',
    dtype: (name) => (name.startsWith('input/') && name.endsWith('/b') ? 'f32' : 'keep'),
    label: 'codec',
  });
}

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
  static async load(gpu: Gpu, url: string, opts: CodecOptions & {cache?: boolean}): Promise<Codec> {
    const bundle = await openBundle(url, {cache: opts.cache});
    const weights = await uploadCodecWeights(gpu, bundle);
    const codec = await Codec.create(gpu, weights, bundle.meta as unknown as CodecMeta, opts);
    codec.ownedWeights = weights;
    return codec;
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

    // ---- geometry: one conv-input ring per layer input ----
    const il = meta.input_layer;
    const iruA = opMeta('iru/conv_a');
    const iruB = opMeta('iru/conv_b');
    const outOp = opMeta('output/conv');
    const kA = iruA.kernel!;
    const kB = iruB.kernel!;
    const kO = outOp.kernel!;
    const b0 = meta.blocks[0];
    const histT = (blk: CodecBlockMeta) => Math.floor((blk.convt_kernel[0] - 1) / blk.stride[0]);

    // Rings. Slots = history needed by the consumer + frames per step.
    const xIru = ring('iru/x', {groups: 1, slots: kA[0] - 1 + 1, frames: 1, freq: il.bins, channels: il.channels});
    const aIru = ring('iru/a', {groups: 1, slots: kB[0] - 1 + 1, frames: 1, freq: il.bins, channels: iruA.cout!});
    const blockIn: RingView[] = [];
    blockIn.push(ring('block0/x', {groups: b0.groups, slots: histT(b0) + b0.t_in, frames: b0.t_in, freq: b0.f_in, channels: b0.cin}));
    for (let i = 1; i < meta.blocks.length; i++) {
      const b = meta.blocks[i];
      blockIn.push(ring(`${b.name}/x`, {groups: b.groups, slots: histT(b) + b.t_in, frames: b.t_in, freq: b.f_in, channels: b.cin}));
    }
    const last = meta.blocks[meta.blocks.length - 1];
    const xOut = ring('output/x', {
      groups: meta.num_groups, slots: kO[0] - 1 + last.t_out, frames: last.t_out, freq: last.f_out, channels: last.cout / (last.groups === 1 ? meta.num_groups : 1),
    });
    const bins = meta.istft.num_bins;
    const spec = ring('output/spec', {groups: meta.num_groups, slots: T, frames: T, freq: bins, channels: outOp.cout!});

    // ---- split-K scratch: sized for the largest need ----
    const target = opts.targetWorkgroups ?? 256;
    let scratchElems = 4;
    const plannedScratch = (x: RingView, wName: string, wShape: number[] | null, stride: [number, number]) => {
      const wt = w.get(wName);
      const weight = wShape ? reshape(wt, wShape) : wt;
      const args = {x, weight, stride, targetWorkgroups: target} as const;
      scratchElems = Math.max(scratchElems, splitKScratch(args, chooseSplitK(args, defaultTile(weight.shape[3]))));
    };
    plannedScratch(xIru, 'iru/conv_a/w', null, [1, 1]);
    plannedScratch(aIru, 'iru/conv_b/w', null, [1, 1]);
    for (let i = 0; i < meta.blocks.length; i++) {
      const b = meta.blocks[i];
      if (b.shortcut_conv) plannedScratch(blockIn[i], `${b.name}/shortcut/w`, [1, 1, b.cin, b.cout], [1, 1]);
      plannedScratch(blockIn[i], `${b.name}/convT/w`, null, b.stride);
      const uGroups = b.groups;
      plannedScratch({groups: uGroups, slots: 1, frames: b.t_out, freq: b.f_out, channels: b.cout, t: blockIn[i].t}, `${b.name}/conv/w`, null, [1, 1]);
    }
    plannedScratch(xOut, 'output/conv/w', null, [1, 1]);
    const scratch = reg.alloc('splitk_scratch', [scratchElems]);

    const addConv = async (name: string, args: Omit<StreamConvArgs, 'label' | 'counter' | 'scratch' | 'targetWorkgroups'>) => {
      const built = await streamConv(gpu, {...args, label: `${label}/${name}`, counter: step, scratch, targetWorkgroups: target});
      plan.segment(name).add(built.dispatches);
      const wBytes = args.weight.shape.reduce((a, b) => a * b, 1) * (args.weight.dtype === 'f16' ? 2 : 4);
      const geo = {h: Math.floor((args.weight.shape[0] - 1) / args.stride[0])};
      const inBytes = args.x.groups * (geo.h + args.x.frames) * args.x.freq * args.x.channels * 4;
      const outBytes = args.y.groups * args.y.frames * args.y.freq * args.y.channels * 4;
      const resBytes = args.residual ? ringElements({...args.residual.src, slots: args.residual.src.frames}) * 4 : 0;
      layers.push({
        name,
        macs: built.macs,
        dispatches: built.dispatches.length,
        splitK: built.splitK,
        tile: `${built.tile.ty * built.tile.pm}x${built.tile.tx * built.tile.pn}`,
        workgroups: built.dispatches.reduce((a, d) => a + d.workgroups[0] * d.workgroups[1] * d.workgroups[2], 0),
        minBytes: wBytes + inBytes + outBytes + resBytes,
        weightBytes: wBytes,
      });
      return built;
    };
    const addOp = (name: string, ds: Dispatch[], macs: number, minBytes: number, weightBytes = 0) => {
      plan.segment(name).add(ds);
      layers.push({name, macs, dispatches: ds.length, workgroups: ds.reduce((a, d) => a + d.workgroups[0] * d.workgroups[1] * d.workgroups[2], 0), minBytes, weightBytes});
    };
    const bytesOf = (t: Tensor) => numelOf(t) * (t.dtype === 'f16' ? 2 : 4);

    // ---- 0. RVQ lookup ----
    const rvq = meta.rvq;
    const D = rvq.dim;
    const e = reg.alloc('rvq/e', [D]);
    const cb = w.get(rvq.tensor);
    addOp('rvq', [await embed(gpu, {
      label: `${label}/rvq`,
      table: reshape(cb, [cb.shape[0] * cb.shape[1], D]),
      ids: opts.tokens,
      out: e,
      channels: rvq.num_levels,
      channelOffsets: Array.from({length: rvq.num_levels}, (_, q) => q * rvq.codebook_size),
    })], 0, (rvq.num_levels * D * bytesOf(cb)) / numelOf(cb) + rvq.num_levels * 4 + D * 4, (rvq.num_levels * D * bytesOf(cb)) / numelOf(cb));

    // ---- 1. input layer: h = e@Wf + bf + ELU(e@W1 + b1)@W2 + b2 -> iru/x ring ----
    const N = il.bins * il.channels;
    const tmp = reg.alloc('input/b1_out', [N]);
    const xRing = {counter: step, capacity: xIru.slots, slotStride: N};
    const inDs = [
      await matvec(gpu, {label: `${label}/input/first`, weight: w.get('input/first/w'), layout: 'io', x: e, y: xIru.t, bias: w.get('input/first/b'), yRing: xRing}),
      await matvec(gpu, {label: `${label}/input/b1`, weight: w.get('input/b1/w'), layout: 'io', x: e, y: tmp, bias: w.get('input/b1/b'), activation: 'elu'}),
      await matvec(gpu, {label: `${label}/input/b2`, weight: w.get('input/b2/w'), layout: 'io', x: tmp, y: xIru.t, bias: w.get('input/b2/b'), accumulate: true, yRing: xRing}),
    ];
    const inMacs = ['input/first', 'input/b1', 'input/b2'].reduce((a, n) => a + opMeta(n).macs, 0);
    const inW = ['input/first/w', 'input/b1/w', 'input/b2/w'].reduce((a, n) => a + bytesOf(w.get(n)), 0);
    addOp('input', inDs, inMacs, inW + (D + 3 * N) * 4, inW);
    inter.set('input', {view: xIru, kind: 'ring', shape: [1, 1, il.bins, il.channels]});

    // ---- 2. input residual unit ----
    const padSame = (k: number) => (k - 1) >> 1;
    await addConv('iru/conv_a', {x: xIru, elu: true, weight: w.get('iru/conv_a/w'), bias: w.get('iru/conv_a/b'), stride: [1, 1], padF: iruA.pad_f?.[0] ?? padSame(kA[1]), y: aIru});
    await addConv('iru/conv_b', {
      x: aIru, elu: true, weight: w.get('iru/conv_b/w'), bias: w.get('iru/conv_b/b'), stride: [1, 1], padF: iruB.pad_f?.[0] ?? padSame(kB[1]), y: blockIn[0],
      residual: {src: xIru, upsample: [1, 1]},
    });
    states.set('iru/conv_a/hist', {kind: 'hist', view: xIru, frames: kA[0] - 1, elu: true});
    states.set('iru/conv_b/hist', {kind: 'hist', view: aIru, frames: kB[0] - 1, elu: true});
    inter.set('iru', {view: blockIn[0], kind: 'ring', shape: [1, 1, il.bins, il.channels]});

    // ---- 3.-9. upsampling residual blocks ----
    for (let i = 0; i < meta.blocks.length; i++) {
      const b = meta.blocks[i];
      const x = blockIn[i];
      const G = b.groups;
      const kc = b.conv_kernel;
      const u = ring(`${b.name}/u`, {groups: G, slots: kc[0] - 1 + b.t_out, frames: b.t_out, freq: b.f_out, channels: b.cout});
      const y = i + 1 < meta.blocks.length ? blockIn[i + 1] : xOut;
      let sc: RingView = x;
      if (b.shortcut_conv) {
        sc = ring(`${b.name}/sc`, {groups: G, slots: b.t_in, frames: b.t_in, freq: b.f_in, channels: b.cout});
        await addConv(`${b.name}/shortcut`, {
          x, elu: false, weight: reshape(w.get(`${b.name}/shortcut/w`), [1, 1, b.cin, b.cout]), bias: w.get(`${b.name}/shortcut/b`),
          stride: [1, 1], padF: 0, y: sc,
        });
      }
      await addConv(`${b.name}/convT`, {
        x, elu: true, weight: w.get(`${b.name}/convT/w`), bias: w.get(`${b.name}/convT/b`), stride: b.stride, padF: b.convt_pad_f_left, y: u,
      });
      await addConv(`${b.name}/conv`, {
        x: u, elu: true, weight: w.get(`${b.name}/conv/w`), bias: w.get(`${b.name}/conv/b`), stride: [1, 1], padF: padSame(kc[1]), y,
        residual: {src: sc, upsample: b.stride},
      });
      states.set(`${b.name}/convT/carry`, {kind: 'convT_history', view: x, frames: histT(b), block: b});
      states.set(`${b.name}/conv/hist`, {kind: 'hist', view: u, frames: kc[0] - 1, elu: true});
      const split = b.name === meta.group_split_after;
      inter.set(b.name, {view: y, kind: split ? 'split' : 'ring', shape: [split ? 1 : y.groups, b.t_out, b.f_out, b.cout]});
    }

    // ---- 10. output conv -> spectra [G, T, bins, 2] ----
    await addConv('output/conv', {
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
    addOp('istft/synthesis', [await istftSynthesis(gpu, {
      label: `${label}/istft/synthesis`, spec: reshape(spec.t, [G, T, bins, 2]), basis, frames, groups: G, framesPerStep: T,
      lookahead: meta.lookahead_stft_frames, counter: step,
    })], opMeta('istft/synthesis').macs, bytesOf(basis) + (G * T * (2 * bins + L)) * 4, bytesOf(basis));
    addOp('istft/overlap_add', [await overlapAddInterleaved(gpu, {
      label: `${label}/istft/overlap_add`, frames, tail, out: audio, groups: G, framesPerStep: T, hop,
    })], 0, (G * T * L + 2 * G * hop + T * hop * G) * 4);
    inter.set('istft_frames', {view: {t: frames, groups: G, slots: T, frames: T, freq: 1, channels: L}, kind: 'plain', shape: [G, T, L]});
    inter.set('audio', {view: {t: audio, groups: 1, slots: 1, frames: 1, freq: T * hop, channels: G}, kind: 'plain', shape: [T * hop, G]});
    inter.set('rvq', {view: {t: e, groups: 1, slots: 1, frames: 1, freq: 1, channels: D}, kind: 'plain', shape: [D]});
    states.set('istft/ola_tail', {kind: 'tail', t: tail});
    states.set('lookahead/countdown', {kind: 'countdown'});

    // ---- 14. optional int16, then advance the step counter ----
    let audioInt16: Tensor | null = null;
    if (opts.int16) {
      audioInt16 = reg.alloc('audio_int16', [(T * hop * G) / 2], 'u32');
      addOp('int16', [await floatToInt16Packed(gpu, {label: `${label}/int16`, x: audio, out: audioInt16, spec: {gain: meta.int16.gain, scale: meta.int16.scale, offset: meta.int16.offset}})], 0, T * hop * G * 6);
    }
    addOp('step', [await advanceCounters(gpu, [step], 1, `${label}/advance_step`)], 0, 4);

    for (const s of meta.state) {
      if (!states.has(s.name)) throw new Error(`codec: state ${s.name} from meta is not modelled`);
    }
    const codec = new Codec(gpu, meta, w, reg, counters, step, plan, audio, audioInt16, layers);
    for (const [k, v] of inter) codec.inter.set(k, v);
    for (const [k, v] of states) codec.states.set(k, v);
    codec.reset();
    return codec;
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
        const data = gatherRing(raw, v, s, v.frames - H, H, true);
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
