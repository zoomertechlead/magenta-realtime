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
 * MagentaEngine: the whole mrt2_small streaming model (Depthformer + codec)
 * as one object. Conditioning in, 40 ms of 48 kHz stereo audio out per
 * frame.
 *
 *   const gpu = await createGpu();
 *   const engine = await MagentaEngine.load(gpu, {variant: 'f16', onProgress});
 *   engine.setStyle(styleTokens);          // 12 MusicCoCa tokens
 *   engine.noteOn(60);                     // onset next frame, held after
 *   for (;;) {
 *     const frame = await engine.nextFrame();   // {audio: Float32Array(3840), tokens, ...}
 *     play(frame.audio);
 *   }
 *
 * One frame = ONE queue submit: the Depthformer plan and the codec plan are
 * recorded back to back into one `Plan`; the codec reads the Depthformer's
 * `codecTokens` buffer directly, so tokens never leave the GPU. The only
 * transfer back is one small pipelined readback (15 KB of audio, plus 48 B of
 * tokens if `readTokens`), through a ring of `inFlight` staging buffers:
 * `nextFrame()` keeps up to `inFlight` frames submitted ahead and resolves
 * with the oldest one when its map completes (nothing ever blocks on the
 * GPU; the caller just awaits).
 *
 * Controls (style, notes, drums, CFG, sampling, reset) are CPU writes of a
 * few bytes applied at the next submit; none creates GPU objects. Because of
 * the pipeline, a control change is heard `inFlight - 1` frames + the
 * player's buffer later.
 *
 * This class touches no DOM: it runs on the main thread or in a Worker (the
 * demo runs it in a Worker via EngineHost / EngineClient).
 */

import {Codec, uploadCodecWeights, type CodecMeta} from '../codec/codec.js';
import {Depthformer} from '../depthformer/depthformer.js';
import {openBundle, type Bundle, type Progress, type WeightStore} from '../bundle/bundle.js';
import type {Gpu} from '../gpu/device.js';
import {Plan} from '../gpu/plan.js';
import {regionOf} from '../gpu/readback.js';
import {StepRunner, type PendingStep} from '../gpu/runner.js';
import {GpuProfiler, type SegmentStat} from '../gpu/timing.js';
import {ConditioningState, type CfgScales} from './controls.js';

export type WeightsVariant = 'f16' | 'f32';

export const SAMPLE_RATE = 48000;
export const FRAME_RATE = 25;
export const SAMPLES_PER_FRAME = 1920;
export const CHANNELS = 2;
/** Real-time budget per frame (ms). */
export const FRAME_MS = 1000 / FRAME_RATE;

export interface EngineLoadProgress {
  phase: 'manifest' | 'depthformer' | 'codec' | 'build' | 'ready';
  /** Weight bytes fetched so far (both bundles). */
  loadedBytes: number;
  totalBytes: number;
  /** Of which came from the persistent cache. */
  cachedBytes: number;
}

export interface SamplingOptions {
  /** Default 1.3; <= 0 is greedy. */
  temperature?: number;
  /** Default 40; clamped to [1, 1024] on the GPU (1 = greedy). */
  topK?: number;
  /** RNG seed (u32), default 0. Sampling is a hash of (seed, frame, level, i). */
  seed?: number;
}

export interface EngineOptions extends SamplingOptions {
  /** Weight bundles: 'f16' (default, 504 MB) or 'f32' (1004 MB). */
  variant?: WeightsVariant;
  /** Directory holding depthformer{,_f16}/ and codec{,_f16}/ (default '/models/mrt2_small'). */
  modelBaseUrl?: string;
  /** Explicit bundle URLs (override variant / modelBaseUrl). */
  depthformerUrl?: string;
  codecUrl?: string;
  /** Cache weight shards with the Cache API (default true). */
  cache?: boolean;
  onProgress?: (p: EngineLoadProgress) => void;
  /** Also read back the 12 token ids per frame (default true; 48 bytes). */
  readTokens?: boolean;
  /** Frames submitted ahead of the one being read (default 2, min 1). */
  inFlight?: number;
  /** Per-segment GPU timing from the start (see setProfiling). */
  profile?: boolean;
}

export interface EngineFrame {
  /** Frames since the last reset (0 = first frame, which is silence). */
  index: number;
  /**
   * Interleaved stereo, SAMPLES_PER_FRAME * 2 values (L R L R ...), the raw
   * codec output (peaks can exceed 1; the reference output is
   * clamp(info.outputGain * x, -1, 1)). Owned by the caller.
   */
  audio: Float32Array;
  /** Unique token ids (u32[12]) if readTokens. */
  tokens: Uint32Array | null;
  /** performance.now() at submit and when the readback was mapped. */
  submittedAt: number;
  readyAt: number;
}

export interface EngineMetrics {
  framesGenerated: number;
  /** Frames dropped because they were in flight during reset() / discardPending(). */
  framesDiscarded: number;
  /**
   * GPU-bound time per frame (ms), mean over the recent window: the
   * interval between consecutive completions while the pipeline was busy,
   * else submit -> completion. <= 40 ms is real time.
   */
  msPerFrame: number;
  msPerFrameMax: number;
  /** submit -> readback mapped (ms), recent mean (includes pipelining). */
  latencyMs: number;
  /** Real-time factor = 40 ms / msPerFrame (>= 1: faster than real time). */
  realtimeFactor: number;
  /** Frames delivered per wall-clock second over the recent window (includes idle time). */
  deliveredFps: number;
  /** Frames currently submitted and not yet read. */
  inFlight: number;
}

export interface EngineInfo {
  variant: WeightsVariant;
  depthformerUrl: string;
  codecUrl: string;
  dispatchesPerFrame: number;
  depthformerDispatches: number;
  codecDispatches: number;
  submitsPerFrame: 1;
  readbackBytesPerFrame: number;
  weightBytes: number;
  segments: number;
  loadMs: number;
  /** Gain applied before clipping when converting to output (codec meta, 0.5). */
  outputGain: number;
}

export interface GpuTimingSummary {
  mode: 'timestamp' | 'wall';
  /** Mean ms per frame of every plan segment (timestamp mode) or '(step wall)'. */
  segments: SegmentStat[];
  /** Sums of segment means by model half (timestamp mode). */
  depthformerMs: number;
  codecMs: number;
  totalMs: number;
}

interface InFlight {
  pending: PendingStep;
  epoch: number;
  index: number;
  submittedAt: number;
}

const WINDOW = 50;

function shardBytes(b: Bundle): number {
  return b.manifest.shards.reduce((a, s) => a + s.bytes, 0);
}

export class MagentaEngine {
  readonly plan: Plan;
  readonly controls = new ConditioningState();
  readonly info: EngineInfo;
  private readonly runner: StepRunner;
  private profiler: GpuProfiler | null = null;
  private readonly queue: InFlight[] = [];
  private readonly inFlightTarget: number;
  private epoch = 0;
  private frameIndex = 0;
  private lock: Promise<unknown> = Promise.resolve();
  private destroyed = false;
  // Metrics (ring windows).
  private generated = 0;
  private discarded = 0;
  private lastReadyAt = -1;
  private readonly busyMs: number[] = [];
  private readonly latMs: number[] = [];
  private readonly readyTimes: number[] = [];

  private constructor(
    readonly gpu: Gpu,
    readonly depthformer: Depthformer,
    readonly codec: Codec,
    private readonly codecWeights: WeightStore,
    opts: EngineOptions,
    info: Omit<EngineInfo, 'dispatchesPerFrame' | 'depthformerDispatches' | 'codecDispatches' | 'submitsPerFrame' | 'readbackBytesPerFrame' | 'segments'>,
  ) {
    this.plan = new Plan('engine').add(depthformer.plan).add(codec.plan);
    const readback = [regionOf(codec.audio)];
    if (opts.readTokens ?? true) readback.push(regionOf(depthformer.tokens));
    this.inFlightTarget = Math.max(1, Math.trunc(opts.inFlight ?? 2));
    // Params (sampling) are flushed in submitOne's prepare, after onBeforeSubmit,
    // so a change made there applies to that very frame.
    this.runner = new StepRunner(gpu, {plan: this.plan, readback, slots: this.inFlightTarget});
    this.info = {
      ...info,
      dispatchesPerFrame: this.plan.dispatchCount,
      depthformerDispatches: depthformer.plan.dispatchCount,
      codecDispatches: codec.plan.dispatchCount,
      submitsPerFrame: 1,
      readbackBytesPerFrame: readback.reduce((a, r) => a + r.bytes, 0),
      segments: this.plan.segmentLabels.length,
    };
    if (opts.profile) this.setProfiling(true);
  }

  /** Default bundle URLs of a variant. */
  static bundleUrls(variant: WeightsVariant = 'f16', modelBaseUrl = '/models/mrt2_small'): {depthformer: string; codec: string} {
    const base = modelBaseUrl.replace(/\/+$/, '');
    const sfx = variant === 'f16' ? '_f16' : '';
    return {depthformer: `${base}/depthformer${sfx}`, codec: `${base}/codec${sfx}`};
  }

  /** Fetches (or reads from cache) both bundles, uploads them and builds the composed plan. */
  static async load(gpu: Gpu, opts: EngineOptions = {}): Promise<MagentaEngine> {
    const t0 = performance.now();
    const variant = opts.variant ?? 'f16';
    if (variant !== 'f16' && variant !== 'f32') throw new Error(`unknown weights variant "${variant}"`);
    const urls = MagentaEngine.bundleUrls(variant, opts.modelBaseUrl);
    const dfUrl = opts.depthformerUrl ?? urls.depthformer;
    const codecUrl = opts.codecUrl ?? urls.codec;
    const cache = opts.cache ?? true;
    const report = opts.onProgress ?? (() => {});
    report({phase: 'manifest', loadedBytes: 0, totalBytes: 0, cachedBytes: 0});
    const [dfManifest, cb] = await Promise.all([openBundle(dfUrl, {cache}), openBundle(codecUrl, {cache})]);
    const prog = {df: {loaded: 0, total: shardBytes(dfManifest), cached: 0}, codec: {loaded: 0, total: shardBytes(cb), cached: 0}};
    const emit = (phase: EngineLoadProgress['phase']) =>
      report({
        phase,
        loadedBytes: prog.df.loaded + prog.codec.loaded,
        totalBytes: prog.df.total + prog.codec.total,
        cachedBytes: prog.df.cached + prog.codec.cached,
      });
    const track = (which: 'df' | 'codec', phase: EngineLoadProgress['phase']) => (p: Progress) => {
      const s = prog[which];
      s.loaded = p.loadedBytes;
      s.total = p.totalBytes;
      s.cached = p.cachedBytes;
      emit(phase);
    };
    emit('depthformer');
    const df = await Depthformer.load(gpu, dfUrl, {
      cache,
      onProgress: track('df', 'depthformer'),
      temperature: opts.temperature,
      topK: opts.topK,
      seed: opts.seed,
    });
    let cw: WeightStore | null = null;
    try {
      // Codec.load has no progress callback: upload through the codec's own
      // upload rule (uploadCodecWeights) on a bundle whose upload() reports.
      const upload = cb.upload.bind(cb);
      const onCodec = track('codec', 'codec');
      (cb as {upload: Bundle['upload']}).upload = (g, o = {}) =>
        upload(g, {...o, onProgress: (p) => (o.onProgress?.(p), onCodec(p))});
      emit('codec');
      cw = await uploadCodecWeights(gpu, cb);
      emit('build');
      const codec = await Codec.create(gpu, cw, cb.meta as unknown as CodecMeta, {tokens: df.codecTokens, label: 'codec'});
      const engine = new MagentaEngine(gpu, df, codec, cw, opts, {
        variant,
        depthformerUrl: dfUrl,
        codecUrl,
        weightBytes: df.stats.weightBytes + cw.totalBytes,
        loadMs: 0,
        outputGain: codec.int16Spec.gain,
      });
      (engine.info as {loadMs: number}).loadMs = performance.now() - t0;
      emit('ready');
      return engine;
    } catch (e) {
      cw?.destroy();
      df.destroy();
      throw e;
    }
  }

  // --------------------------------------------------------------------------
  // Controls: CPU state only; applied when the next frame is submitted.

  /** 12 raw MusicCoCa tokens in [0, 1024) (entries -1 = masked), or null = no style. */
  setStyle(tokens: ArrayLike<number> | null): void {
    this.controls.setStyle(tokens);
  }
  /** Live playing: onset on the next frame, held afterwards. */
  noteOn(pitch: number): void {
    this.controls.pianoroll.noteOn(pitch);
  }
  noteOff(pitch: number): void {
    this.controls.pianoroll.noteOff(pitch);
  }
  allNotesOff(): void {
    this.controls.pianoroll.allNotesOff();
  }
  /** 128 explicit pianoroll states used verbatim every frame, or null = masked. */
  setNotes(states: ArrayLike<number> | null): void {
    this.controls.pianoroll.setNotes(states);
  }
  /** Notes conditioning mode: 'masked' (model free) or 'keys' (live; unplayed pitches off). */
  setNotesMode(mode: 'masked' | 'keys'): void {
    if (mode === 'masked') this.controls.pianoroll.setNotes(null);
    else this.controls.pianoroll.useKeys();
  }
  /** -1 masked, 0 none, 1 hit every frame. */
  setDrums(state: number): void {
    this.controls.setDrums(state);
  }
  /** A drum hit on the next frame only. */
  drumHit(): void {
    this.controls.drumHit();
  }
  setCfg(c: CfgScales): void {
    this.controls.setCfg(c);
  }
  setSampling(s: SamplingOptions): void {
    this.depthformer.setSampling(s);
  }

  /**
   * Back to the initial stream state (frame 0, empty attention history,
   * codec state cleared). Conditioning and sampling settings are kept.
   * Non-blocking: frames already in flight are dropped when they complete;
   * the next frame returned is frame 0 of the new stream (silence, the
   * codec's lookahead).
   */
  reset(): void {
    this.epoch++;
    this.frameIndex = 0;
    this.depthformer.reset();
    this.codec.reset();
  }

  /** Drops frames already submitted (their conditioning is stale), keeping the stream state. */
  discardPending(): void {
    this.epoch++;
  }

  /** Conditioning ids (int32[144]) of the most recently submitted frame. */
  get condIds(): Int32Array {
    return this.depthformer.condIds;
  }

  // --------------------------------------------------------------------------
  // Generation

  /** Frames submitted and not yet returned. */
  get pendingFrames(): number {
    return this.queue.length;
  }

  /**
   * Called right before each frame is submitted with the index (since reset)
   * of the frame about to be generated; set controls here to schedule them
   * frame-accurately despite the pipeline (sequencers, tests).
   */
  onBeforeSubmit: ((frameIndex: number) => void) | null = null;

  /** Frames submitted since load (each one queue submit). */
  submittedFrames = 0;

  private async submitOne(): Promise<void> {
    let submittedAt = 0;
    let index = 0;
    let epoch = 0;
    const pending = await this.runner.submit(() => {
      // Runs synchronously right before encoding (after a staging slot is free).
      index = this.frameIndex++;
      epoch = this.epoch;
      this.onBeforeSubmit?.(index);
      this.depthformer.setConditioning(this.controls.next());
      for (const p of this.depthformer.params) p.flush();
      submittedAt = performance.now();
    });
    this.submittedFrames++;
    this.queue.push({pending, epoch, index, submittedAt});
  }

  /**
   * The next audio frame. Keeps up to `inFlight` frames submitted (so the
   * GPU works on the next frame while this one is read back) and resolves
   * when the oldest is mapped. Calls are serialized.
   */
  nextFrame(): Promise<EngineFrame> {
    const run = this.lock.then(() => this.nextFrameLocked());
    this.lock = run.catch(() => {});
    return run;
  }

  private async nextFrameLocked(): Promise<EngineFrame> {
    for (;;) {
      if (this.destroyed) throw new Error('MagentaEngine destroyed');
      // Frames submitted under an old epoch were from before reset(); the
      // new stream starts at index 0, so stale entries only get dropped.
      while (this.queue.length < this.inFlightTarget) await this.submitOne();
      const q = this.queue.shift()!;
      const slot = await q.pending.read();
      const readyAt = performance.now();
      if (!slot) throw new Error('readback slot missing');
      if (q.epoch !== this.epoch) {
        slot.release();
        this.discarded++;
        continue;
      }
      const audio = slot.f32(0).slice();
      const tokens = this.info.readbackBytesPerFrame > audio.byteLength ? slot.u32(1).slice() : null;
      slot.release();
      this.record(q.submittedAt, readyAt);
      return {index: q.index, audio, tokens, submittedAt: q.submittedAt, readyAt};
    }
  }

  private record(submittedAt: number, readyAt: number): void {
    // Busy interval: if this frame was submitted before the previous one
    // completed, it was queued behind it and its own cost is the gap.
    const busy = this.lastReadyAt >= 0 && submittedAt < this.lastReadyAt ? readyAt - this.lastReadyAt : readyAt - submittedAt;
    push(this.busyMs, busy);
    push(this.latMs, readyAt - submittedAt);
    push(this.readyTimes, readyAt);
    this.lastReadyAt = readyAt;
    this.generated++;
  }

  metrics(): EngineMetrics {
    const ms = mean(this.busyMs);
    const rt = this.readyTimes;
    const span = rt.length > 1 ? rt[rt.length - 1] - rt[0] : 0;
    return {
      framesGenerated: this.generated,
      framesDiscarded: this.discarded,
      msPerFrame: ms,
      msPerFrameMax: this.busyMs.length ? Math.max(...this.busyMs) : 0,
      latencyMs: mean(this.latMs),
      realtimeFactor: ms > 0 ? FRAME_MS / ms : 0,
      deliveredFps: span > 0 ? ((rt.length - 1) * 1000) / span : 0,
      inFlight: this.queue.length,
    };
  }

  resetMetrics(): void {
    this.busyMs.length = 0;
    this.latMs.length = 0;
    this.readyTimes.length = 0;
    this.lastReadyAt = -1;
    this.profiler?.reset();
  }

  /**
   * Per-segment GPU timing (timestamp queries if the adapter supports
   * 'timestamp-query', else wall time per step). With profiling on, every
   * plan segment is encoded as its own compute pass, which itself costs a
   * little; it creates GPU objects once, when first enabled.
   */
  setProfiling(on: boolean): void {
    if (on && !this.profiler) this.profiler = new GpuProfiler(this.gpu);
    this.runner.profiler = on ? this.profiler : null;
  }

  get profiling(): boolean {
    return this.runner.profiler !== null;
  }

  gpuTiming(): GpuTimingSummary | null {
    const p = this.profiler;
    if (!p) return null;
    const segments = p.summary();
    let dfMs = 0;
    let codecMs = 0;
    for (const s of segments) {
      if (s.label.startsWith('depthformer/') || s.label === 'depthformer') dfMs += s.meanMs;
      else if (s.label.startsWith('codec/') || s.label === 'codec') codecMs += s.meanMs;
    }
    const total = segments.find((s) => s.label === '(sum of passes)' || s.label === '(step wall)')?.meanMs ?? dfMs + codecMs;
    return {mode: p.mode, segments, depthformerMs: dfMs, codecMs, totalMs: total};
  }

  /** Waits for in-flight frames, then frees every GPU resource of the engine. */
  async destroy(): Promise<void> {
    if (this.destroyed) return;
    await this.lock.catch(() => {});
    this.destroyed = true;
    for (const q of this.queue) await q.pending.read().then((s) => s?.release(), () => {});
    this.queue.length = 0;
    await this.gpu.queue.onSubmittedWorkDone();
    this.runner.destroy();
    this.profiler?.destroy();
    this.codec.destroy();
    this.codecWeights.destroy();
    this.depthformer.destroy();
  }
}

function push(a: number[], v: number): void {
  a.push(v);
  if (a.length > WINDOW) a.shift();
}

function mean(a: number[]): number {
  return a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0;
}
