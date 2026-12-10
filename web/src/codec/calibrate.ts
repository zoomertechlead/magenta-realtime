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
 * On-device calibration of the codec's conv tiles.
 *
 * The best tile shape, threads per workgroup, staging variant and split-K
 * factor of each conv layer depend on the GPU. `calibrateCodec()` builds the
 * codec on the real weights, decodes a few frames of random tokens (so every
 * ring holds realistic data), then for every conv layer times each candidate
 * of `convCandidates()` at the layer's real shape and buffers (GPU
 * timestamps when `timestamp-query` is available, else submit-to-done wall
 * time), checks that its output matches the default tile's (a guard against
 * miscompiles), and returns a JSON-serializable `CodecTuning` with the
 * fastest valid tile per layer:
 *
 *   const {tuning, report} = await calibrateCodec(gpu, weights, meta);
 *   localStorage.codecTuning = JSON.stringify(tuning);
 *   ...
 *   const codec = await Codec.load(gpu, url, {tokens, tuning: JSON.parse(localStorage.codecTuning)});
 *
 * The test page runs it too: test/codec/calibrate.test.ts (see its comment).
 * Each layer is timed in isolation (warm caches, no neighbours), which is
 * how the frame runs it too: one dispatch after another in one pass.
 */

import type {WeightStore} from '../bundle/bundle.js';
import {createTensor, readTensor, type Tensor} from '../gpu/buffers.js';
import type {Gpu} from '../gpu/device.js';
import {describeGpu} from '../gpu/device.js';
import type {Dispatch} from '../gpu/plan.js';
import {Codec, type CodecMeta, type CodecTuning} from './codec.js';
import {convCandidates, convGeometry, gpuConvLimits, splitKScratch, streamConv, type ConvStats, type TileConfig} from './conv.js';

export interface CalibrateOptions {
  /** Only these conv layers (CodecTuning keys); default: all. */
  layers?: string[];
  /** At most this many candidates per layer (default: all, ~20-70). */
  maxCandidates?: number;
  /** Repeat each measured submission until it lasts >= this (ms; default 2). */
  minMs?: number;
  /** Measurements per candidate, median taken (default 5). */
  samples?: number;
  /** Candidate output must match the default tile's within rtol * peak (default 1e-4). */
  rtol?: number;
  /** Start from this tuning (its tiles are the reference and always candidates). */
  tuning?: CodecTuning;
  /** Split-K target used for the default tiles. */
  targetWorkgroups?: number;
  onProgress?: (msg: string) => void;
}

export interface CandidateResult {
  tile: TileConfig;
  /** Median GPU time per run (ms), if it ran and matched. */
  ms?: number;
  error?: string;
  stats?: ConvStats;
}

export interface LayerCalibration {
  layer: string;
  macs: number;
  reference: CandidateResult;
  best: CandidateResult;
  candidates: CandidateResult[];
}

export interface CalibrationResult {
  tuning: CodecTuning;
  method: 'timestamp' | 'wall';
  report: LayerCalibration[];
  /** Sum over layers of reference / best time (ms). */
  totalReferenceMs: number;
  totalBestMs: number;
}

/** Times `dispatches` (one run = all of them in order); median ms per run. */
export class DispatchTimer {
  readonly mode: 'timestamp' | 'wall';
  private readonly qs: GPUQuerySet | null = null;
  private readonly resolve: GPUBuffer | null = null;
  private readonly read: GPUBuffer | null = null;

  constructor(private readonly gpu: Gpu) {
    this.mode = gpu.features.timestampQuery ? 'timestamp' : 'wall';
    if (this.mode === 'timestamp') {
      this.qs = gpu.device.createQuerySet({type: 'timestamp', count: 2});
      this.resolve = gpu.device.createBuffer({size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC});
      this.read = gpu.device.createBuffer({size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
    }
  }

  /** One submission of `reps` runs; returns ms per run. */
  async once(ds: Dispatch[], reps: number): Promise<number> {
    const enc = this.gpu.device.createCommandEncoder({label: 'calibrate'});
    const pass = enc.beginComputePass(this.qs ? {timestampWrites: {querySet: this.qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1}} : {});
    for (let r = 0; r < reps; r++) {
      for (const d of ds) {
        pass.setPipeline(d.pipeline);
        pass.setBindGroup(0, d.bindGroup);
        pass.dispatchWorkgroups(d.workgroups[0], d.workgroups[1], d.workgroups[2]);
      }
    }
    pass.end();
    if (this.qs) {
      enc.resolveQuerySet(this.qs, 0, 2, this.resolve!, 0);
      enc.copyBufferToBuffer(this.resolve!, 0, this.read!, 0, 16);
    }
    const t0 = performance.now();
    this.gpu.queue.submit([enc.finish()]);
    if (!this.qs) {
      await this.gpu.queue.onSubmittedWorkDone();
      return (performance.now() - t0) / reps;
    }
    await this.read!.mapAsync(GPUMapMode.READ);
    const ts = new BigUint64Array(this.read!.getMappedRange().slice(0));
    this.read!.unmap();
    return Number(ts[1] - ts[0]) / 1e6 / reps;
  }

  /** Warm-up, choose reps for >= minMs per submission, median of `samples`. */
  async time(ds: Dispatch[], opts: {minMs?: number; samples?: number} = {}): Promise<number> {
    const minMs = opts.minMs ?? 2;
    const samples = opts.samples ?? 5;
    const est = Math.max(await this.once(ds, 1), 1e-3);
    const reps = Math.max(1, Math.min(200, Math.ceil(minMs / est)));
    const t: number[] = [];
    for (let i = 0; i < samples; i++) t.push(await this.once(ds, reps));
    t.sort((a, b) => a - b);
    return t[Math.floor(t.length / 2)];
  }

  destroy(): void {
    this.qs?.destroy();
    this.resolve?.destroy();
    this.read?.destroy();
  }
}

async function runOnce(gpu: Gpu, ds: Dispatch[]): Promise<void> {
  const enc = gpu.device.createCommandEncoder();
  const pass = enc.beginComputePass();
  for (const d of ds) {
    pass.setPipeline(d.pipeline);
    pass.setBindGroup(0, d.bindGroup);
    pass.dispatchWorkgroups(d.workgroups[0], d.workgroups[1], d.workgroups[2]);
  }
  pass.end();
  gpu.queue.submit([enc.finish()]);
  await gpu.queue.onSubmittedWorkDone();
}

function maxAbs(a: ArrayLike<number>, b?: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - (b ? b[i] : 0));
    if (!(d <= m)) m = Number.isNaN(d) ? Infinity : d;
  }
  return m;
}

/**
 * Times every candidate tile of every conv layer on this device and returns
 * the fastest per layer (see file comment). Takes minutes on a real GPU
 * (pipeline compilation dominates); restrict with `layers` /
 * `maxCandidates` for a quick run.
 */
export async function calibrateCodec(gpu: Gpu, weights: WeightStore, meta: CodecMeta, opts: CalibrateOptions = {}): Promise<CalibrationResult> {
  const log = opts.onProgress ?? (() => {});
  const tokens = createTensor(gpu, [meta.rvq.num_levels], 'u32', {label: 'calibrate/tokens'});
  const codec = await Codec.create(gpu, weights, meta, {tokens, label: 'calibrate', tuning: opts.tuning, targetWorkgroups: opts.targetWorkgroups});
  const timer = new DispatchTimer(gpu);
  const limits = gpuConvLimits(gpu);
  const report: LayerCalibration[] = [];
  const layers: Record<string, TileConfig> = {};
  try {
    // A few frames of random tokens so that every ring holds real data.
    let seed = 12345;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) >>> 8) % meta.rvq.codebook_size;
    for (let f = 0; f < 3; f++) {
      gpu.queue.writeBuffer(tokens.buffer, tokens.byteOffset, Uint32Array.from({length: meta.rvq.num_levels}, rnd));
      codec.plan.run(gpu);
      await gpu.queue.onSubmittedWorkDone();
    }
    for (const c of codec.convLayers) {
      if (opts.layers && !opts.layers.includes(c.name)) continue;
      const geo = convGeometry(c.args);
      const refRes: CandidateResult = {tile: c.built.tile, stats: c.built.stats};
      // reference output (the layer's inputs are unchanged by re-running it)
      await runOnce(gpu, c.built.dispatches);
      const ref = (await readTensor(gpu, c.args.y.t)) as Float32Array;
      const peak = maxAbs(ref);
      refRes.ms = await timer.time(c.built.dispatches, opts);
      const cands = convCandidates(geo, {limits, targetWorkgroups: opts.targetWorkgroups, max: opts.maxCandidates});
      const maxS = Math.max(1, ...cands.map((t) => t.splitK ?? 1));
      const scratch: Tensor = createTensor(gpu, [Math.max(4, splitKScratch(c.args, maxS))], 'f32', {label: 'calibrate/scratch'});
      const results: CandidateResult[] = [];
      log(`${c.name}: ${cands.length} candidates, reference ${refRes.ms.toFixed(3)} ms (${c.built.stats.mode} ${c.built.stats.tile} S${c.built.splitK})`);
      try {
        for (const tile of cands) {
          const r: CandidateResult = {tile};
          try {
            gpu.device.pushErrorScope('validation');
            let built;
            try {
              built = await streamConv(gpu, {...c.args, label: `calibrate/${c.name}`, scratch, tile, splitK: tile.splitK});
              await runOnce(gpu, built.dispatches);
            } finally {
              const err = await gpu.device.popErrorScope();
              if (err) throw new Error(err.message);
            }
            r.stats = built.stats;
            const got = (await readTensor(gpu, c.args.y.t)) as Float32Array;
            const d = maxAbs(got, ref);
            if (!(d <= (opts.rtol ?? 1e-4) * Math.max(peak, 1e-30))) throw new Error(`output differs from the reference tile: max abs ${d} (peak ${peak})`);
            r.ms = await timer.time(built.dispatches, opts);
          } catch (e) {
            r.error = e instanceof Error ? e.message : String(e);
          }
          results.push(r);
        }
      } finally {
        scratch.buffer.destroy();
      }
      // restore the reference output (later layers' inputs do not depend on it, but keep the state sane)
      await runOnce(gpu, c.built.dispatches);
      const ok = results.filter((r) => r.ms !== undefined);
      const best = [refRes, ...ok].reduce((a, b) => (b.ms! < a.ms! ? b : a));
      layers[c.name] = best.tile;
      report.push({layer: c.name, macs: c.built.macs, reference: refRes, best, candidates: results});
      log(`${c.name}: best ${best.ms!.toFixed(3)} ms ${best.stats?.mode} ${best.stats?.tile} S${best.tile.splitK} (${results.length - ok.length} failed)`);
    }
  } finally {
    timer.destroy();
    codec.destroy();
    tokens.buffer.destroy();
  }
  // Layers not calibrated keep the incoming tuning.
  const all = {...(opts.tuning?.layers ?? {}), ...layers};
  return {
    tuning: {version: 1, device: `${describeGpu(gpu)}; ${new Date().toISOString()}`, layers: all},
    method: timer.mode,
    report,
    totalReferenceMs: report.reduce((a, r) => a + r.reference.ms!, 0),
    totalBestMs: report.reduce((a, r) => a + r.best.ms!, 0),
  };
}

/** Compact text table of a calibration (per layer: reference vs best). */
export function formatCalibration(r: CalibrationResult): string {
  const lines = [`method ${r.method}; sum of layers: reference ${r.totalReferenceMs.toFixed(3)} ms -> best ${r.totalBestMs.toFixed(3)} ms`];
  for (const l of r.report) {
    const f = (c: CandidateResult) => `${c.ms?.toFixed(3) ?? '-'} ms ${c.stats?.mode ?? c.tile.mode} ${c.stats?.tile ?? ''} S${c.tile.splitK ?? 1}`;
    lines.push(`${l.layer.padEnd(18)} ${(l.macs / 1e6).toFixed(1).padStart(7)} MMAC  ref ${f(l.reference)}  ->  best ${f(l.best)}  (${(l.macs / 1e6 / l.best.ms!).toFixed(1)} GMAC/s)`);
  }
  return lines.join('\n');
}
