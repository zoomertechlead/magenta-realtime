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
 * On-device calibration of the fused Depthformer plan.
 *
 * The best matvec launch shape (threads per row, workgroup size) and whether
 * the norm-in-prologue fusion pays off depend on the GPU. Usage, on the
 * device that will run the model:
 *
 *   const df = await Depthformer.load(gpu, url);            // any bundle
 *   const r = await calibrateDepthformer(gpu, df);
 *   console.log(formatDepthformerCalibration(r));
 *   const json = JSON.stringify(r.tuning);                  // keep / send this
 *   ...
 *   const df2 = await Depthformer.load(gpu, url, {tuning: JSON.parse(json)});
 *
 * 1. Matvecs: for every shape key of the plan (`df.stats.matvecShapes`), every
 *    candidate launch shape is built for *all* dispatches of that key in the
 *    real plan (real weights, real buffers, e.g. the 12 temporal w1 matvecs,
 *    each reading its own matrix, so caches behave as in a frame) and the
 *    group is timed back to back in one compute pass (GPU timestamps with
 *    `timestamp-query`, else submit-to-done wall time over many repetitions).
 *    Each candidate's output is compared with the default's (a miscompile
 *    guard). A key keeps the default unless a candidate is >= `minGain`
 *    faster.
 * 2. Plan variants (option `variants`, default true): whole frames of the
 *    engine with fuseNorms on/off (and adaptedTable on/off) are timed
 *    (wall time per submitted frame, median), sharing the uploaded weights;
 *    the fastest is kept. Matvec keys of a variant are calibrated on that
 *    variant's engine.
 *
 * Calibration runs dispatches out of order, so the engine's state (rings,
 * frame counter) is garbage afterwards: it calls `df.reset()` at the end.
 * Every tuning computes the same function up to float32 summation order.
 */

import {readTensor} from '../gpu/buffers.js';
import type {Gpu} from '../gpu/device.js';
import type {Dispatch} from '../gpu/plan.js';
import {Depthformer, type MatvecSite} from './depthformer.js';
import {defaultMatvecTune, fusedMatvec, type MatvecTune} from './kernels.js';
import {resolveTuning, type DepthformerTuning} from './tuning.js';

export interface DepthformerCalibrateOptions {
  /** Only these matvec shape keys (default: all of the plan). */
  keys?: string[];
  /** Candidate launch shapes (default: `matvecCandidates`). */
  candidates?: (key: string, site: MatvecSite) => MatvecTune[];
  /** Also time whole-frame plan variants (fuseNorms, adaptedTable); default true. */
  variants?: boolean;
  /** Keep a non-default launch shape only if it is this much faster (default 0.03). */
  minGain?: number;
  /** Each timed submission lasts >= this (ms; default 2). */
  minMs?: number;
  /** Timed submissions per candidate, median taken (default 5). */
  samples?: number;
  /** Frames per whole-plan measurement, median taken (default 8). */
  frames?: number;
  onProgress?: (msg: string) => void;
}

export interface MatvecCandidateResult {
  tune: MatvecTune;
  /** Median GPU time of the key's dispatches of one frame (ms). */
  ms?: number;
  error?: string;
}

export interface MatvecKeyCalibration {
  key: string;
  /** Dispatches per frame with this key. */
  count: number;
  weightBytesPerFrame: number;
  default: MatvecCandidateResult;
  best: MatvecCandidateResult;
  /** Effective bandwidth of the best candidate (GB/s, weights only). */
  bestGBps?: number;
  candidates: MatvecCandidateResult[];
}

export interface DepthformerCalibrationResult {
  /** Pass as `Depthformer.load(gpu, url, {tuning})`; JSON-serializable. */
  tuning: DepthformerTuning;
  method: 'timestamp' | 'wall';
  adapter: string;
  weightKind: string;
  matvec: MatvecKeyCalibration[];
  /** Whole-frame wall time per plan variant (ms, median). */
  variants: Array<{fuseNorms: boolean; adaptedTable: boolean; frameMs: number}>;
}

/**
 * Default candidates: threads per row 1..64 (capped at the row's 16-byte
 * chunk count) x workgroup size 64 / 128 / 256.
 */
export function matvecCandidates(_key: string, site: MatvecSite): MatvecTune[] {
  const w = site.args.w;
  const ch = (w.K * (w.kind === 'f32' ? 4 : w.kind === 'f16' ? 2 : 1)) / 16;
  const out: MatvecTune[] = [];
  for (const wg of [64, 128, 256]) {
    for (const tpr of [1, 2, 4, 8, 16, 32, 64]) {
      if (tpr > wg || tpr > ch) continue;
      out.push({tpr, wg});
    }
  }
  return out;
}

/** Times a list of dispatches (one run = all, in order, in one pass). */
class Timer {
  readonly mode: 'timestamp' | 'wall';
  private readonly qs: GPUQuerySet | null = null;
  private readonly resolveBuf: GPUBuffer | null = null;
  private readonly readBuf: GPUBuffer | null = null;

  constructor(private readonly gpu: Gpu) {
    this.mode = gpu.features.timestampQuery ? 'timestamp' : 'wall';
    if (this.mode === 'timestamp') {
      const d = gpu.device;
      this.qs = d.createQuerySet({type: 'timestamp', count: 2});
      this.resolveBuf = d.createBuffer({size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC});
      this.readBuf = d.createBuffer({size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
    }
  }

  private async once(ds: Dispatch[], reps: number): Promise<number> {
    const enc = this.gpu.device.createCommandEncoder({label: 'depthformer/calibrate'});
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
      enc.resolveQuerySet(this.qs, 0, 2, this.resolveBuf!, 0);
      enc.copyBufferToBuffer(this.resolveBuf!, 0, this.readBuf!, 0, 16);
    }
    const t0 = performance.now();
    this.gpu.queue.submit([enc.finish()]);
    if (!this.qs) {
      await this.gpu.queue.onSubmittedWorkDone();
      return (performance.now() - t0) / reps;
    }
    await this.readBuf!.mapAsync(GPUMapMode.READ);
    const ts = new BigUint64Array(this.readBuf!.getMappedRange().slice(0));
    this.readBuf!.unmap();
    return Number(ts[1] - ts[0]) / 1e6 / reps;
  }

  async time(ds: Dispatch[], minMs: number, samples: number): Promise<number> {
    const est = Math.max(await this.once(ds, 1), 1e-3);
    const reps = Math.max(1, Math.min(500, Math.ceil(minMs / est)));
    const t: number[] = [];
    for (let i = 0; i < samples; i++) t.push(await this.once(ds, reps));
    t.sort((a, b) => a - b);
    return t[Math.floor(t.length / 2)];
  }

  destroy(): void {
    this.qs?.destroy();
    this.resolveBuf?.destroy();
    this.readBuf?.destroy();
  }
}

async function runOnce(gpu: Gpu, ds: Dispatch[]): Promise<void> {
  const enc = gpu.device.createCommandEncoder({label: 'depthformer/calibrate'});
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

/** Output of the first site of a group (its first segment, and rOut if any). */
async function siteOutput(gpu: Gpu, site: MatvecSite): Promise<Float32Array> {
  const parts = [await readTensor(gpu, site.args.segments[0].y)];
  if (site.args.rOut) parts.push(await readTensor(gpu, site.args.rOut));
  const n = parts.reduce((a, p) => a + p.byteLength / 4, 0);
  const out = new Float32Array(n);
  let o = 0;
  for (const p of parts) {
    const f = new Float32Array(p.buffer, p.byteOffset, p.byteLength / 4);
    out.set(f, o);
    o += f.length;
  }
  return out;
}

function relErr(a: Float32Array, b: Float32Array): number {
  let peak = 0;
  let d = 0;
  for (let i = 0; i < a.length; i++) {
    peak = Math.max(peak, Math.abs(b[i]));
    const e = Math.abs(a[i] - b[i]);
    if (!(e <= d)) d = Number.isNaN(e) ? Infinity : e;
  }
  return d / Math.max(peak, 1e-30);
}

const tuneKey = (t: MatvecTune) => `${t.tpr}/${t.wg}`;

async function calibrateMatvecs(gpu: Gpu, df: Depthformer, timer: Timer, o: Required<Pick<DepthformerCalibrateOptions, 'minGain' | 'minMs' | 'samples'>> & DepthformerCalibrateOptions, log: (m: string) => void): Promise<MatvecKeyCalibration[]> {
  const groups = new Map<string, MatvecSite[]>();
  for (const s of df.matvecSites) {
    if (o.keys && !o.keys.includes(s.key)) continue;
    if (!groups.has(s.key)) groups.set(s.key, []);
    groups.get(s.key)!.push(s);
  }
  const report: MatvecKeyCalibration[] = [];
  for (const [key, sites] of groups) {
    const site0 = sites[0];
    const staged = site0.args.mode !== 'x';
    const def = defaultMatvecTune(site0.args.w, staged);
    const cands = (o.candidates ?? matvecCandidates)(key, site0);
    if (!cands.some((c) => tuneKey(c) === tuneKey(def))) cands.unshift(def);
    const build = async (tune: MatvecTune) => Promise.all(sites.map(async (s) => (await fusedMatvec(gpu, {...s.args, tune})).dispatch));
    const defDs = await build(def);
    await runOnce(gpu, defDs.slice(0, 1));
    const ref = await siteOutput(gpu, site0);
    const results: MatvecCandidateResult[] = [];
    let defRes: MatvecCandidateResult = {tune: def};
    for (const tune of cands) {
      const r: MatvecCandidateResult = {tune};
      try {
        const ds = tuneKey(tune) === tuneKey(def) ? defDs : await build(tune);
        await runOnce(gpu, ds.slice(0, 1));
        const e = relErr(await siteOutput(gpu, site0), ref);
        if (!(e <= 1e-4)) throw new Error(`output differs from the default launch shape (rel ${e.toExponential(2)})`);
        r.ms = await timer.time(ds, o.minMs, o.samples);
      } catch (err) {
        r.error = String((err as Error).message ?? err);
      }
      results.push(r);
      if (tuneKey(tune) === tuneKey(def)) defRes = r;
    }
    const ok = results.filter((r) => r.ms !== undefined);
    let best = defRes;
    for (const r of ok) if (best.ms === undefined || r.ms! < best.ms) best = r;
    if (defRes.ms !== undefined && best.ms! > defRes.ms * (1 - o.minGain)) best = defRes;
    const wb = df.stats.matvecShapes?.[key]?.weightBytesPerFrame ?? 0;
    report.push({
      key, count: sites.length, weightBytesPerFrame: wb, default: defRes, best,
      bestGBps: best.ms ? wb / (best.ms * 1e6) : undefined,
      candidates: results,
    });
    log(`${key} x${sites.length}: default ${tuneKey(def)} ${defRes.ms?.toFixed(3)} ms, best ${tuneKey(best.tune)} ${best.ms?.toFixed(3)} ms`);
  }
  return report;
}

async function frameMs(gpu: Gpu, df: Depthformer, frames: number): Promise<number> {
  df.reset();
  for (const p of df.params) p.flush();
  const run = async () => {
    const enc = gpu.device.createCommandEncoder({label: 'depthformer/calibrate/frame'});
    df.plan.encode(enc);
    const t0 = performance.now();
    gpu.queue.submit([enc.finish()]);
    await gpu.queue.onSubmittedWorkDone();
    return performance.now() - t0;
  };
  await run();
  await run();
  const t: number[] = [];
  for (let i = 0; i < frames; i++) t.push(await run());
  t.sort((a, b) => a - b);
  return t[Math.floor(t.length / 2)];
}

/**
 * Calibrates `df`'s fused plan on this device (see the file comment). Takes
 * on the order of a minute on a real GPU (pipeline compilation dominates).
 */
export async function calibrateDepthformer(gpu: Gpu, df: Depthformer, opts: DepthformerCalibrateOptions = {}): Promise<DepthformerCalibrationResult> {
  if (df.stats.pipeline !== 'fused') throw new Error('calibrateDepthformer: needs the fused pipeline');
  const log = opts.onProgress ?? (() => {});
  const o = {minGain: 0.03, minMs: 2, samples: 5, ...opts};
  const timer = new Timer(gpu);
  const engines: Depthformer[] = [];
  try {
    const base = df.tuning;
    const variants: DepthformerCalibrationResult['variants'] = [];
    let chosen = {fuseNorms: base.fuseNorms, adaptedTable: base.adaptedTable};
    let matvec = await calibrateMatvecs(gpu, df, timer, o, log);
    if (opts.variants ?? true) {
      const tuned = (m: MatvecKeyCalibration[]) => Object.fromEntries(m.map((r) => [r.key, r.best.tune]));
      const combos = [
        {fuseNorms: true, adaptedTable: true},
        {fuseNorms: false, adaptedTable: true},
        {fuseNorms: true, adaptedTable: false},
      ];
      const byCombo: Array<{c: (typeof combos)[0]; ms: number; m: MatvecKeyCalibration[]}> = [];
      for (const c of combos) {
        let e = df;
        let m = matvec;
        if (c.fuseNorms !== base.fuseNorms || c.adaptedTable !== base.adaptedTable) {
          log(`building variant ${JSON.stringify(c)}`);
          e = await Depthformer.create(gpu, df.weights, df.rawMeta, {tuning: {...base, ...c, matvec: {}}});
          engines.push(e);
          const known = new Set(matvec.map((r) => r.key));
          const extra = await calibrateMatvecs(gpu, e, timer, {...o, keys: [...new Set(e.matvecSites.map((s) => s.key))].filter((k) => !known.has(k) && (!o.keys || o.keys.includes(k)))}, log);
          m = [...matvec.filter((r) => e.matvecSites.some((s) => s.key === r.key)), ...extra];
          const tunedE = await Depthformer.create(gpu, df.weights, df.rawMeta, {tuning: {...base, ...c, matvec: tuned(m)}});
          engines.push(tunedE);
          e.destroy();
          engines.splice(engines.indexOf(e), 1);
          e = tunedE;
        } else {
          const tunedE = await Depthformer.create(gpu, df.weights, df.rawMeta, {tuning: {...base, matvec: tuned(m)}});
          engines.push(tunedE);
          e = tunedE;
        }
        const ms = await frameMs(gpu, e, opts.frames ?? 8);
        variants.push({...c, frameMs: ms});
        byCombo.push({c, ms, m});
        log(`variant ${JSON.stringify(c)}: ${ms.toFixed(2)} ms/frame (wall)`);
      }
      const best = byCombo.reduce((a, b) => (b.ms < a.ms ? b : a));
      chosen = best.c;
      matvec = best.m;
    }
    const tuning = resolveTuning({
      ...base,
      ...chosen,
      matvec: Object.fromEntries(matvec.filter((r) => tuneKey(r.best.tune) !== tuneKey(r.default.tune)).map((r) => [r.key, r.best.tune])),
      note: `calibrateDepthformer ${new Date().toISOString()} on ${describeAdapter(gpu)} (${timer.mode})`,
    });
    return {tuning, method: timer.mode, adapter: describeAdapter(gpu), weightKind: df.stats.weightKind ?? '?', matvec, variants};
  } finally {
    for (const e of engines) e.destroy();
    timer.destroy();
    df.reset();
  }
}

function describeAdapter(gpu: Gpu): string {
  const a = gpu.adapterInfo;
  return [a.vendor, a.architecture, a.device, a.description].filter(Boolean).join(' / ') + (a.isFallback ? ' [fallback]' : '');
}

/** Human-readable table of a calibration result. */
export function formatDepthformerCalibration(r: DepthformerCalibrationResult): string {
  const lines = [`Depthformer calibration (${r.weightKind}, ${r.method}) on ${r.adapter}`];
  lines.push('key                        n  default(tpr/wg)     ms  best(tpr/wg)     ms   GB/s');
  for (const m of r.matvec) {
    lines.push(
      `${m.key.padEnd(26)} ${String(m.count).padStart(2)}  ${tuneKey(m.default.tune).padStart(14)} ${(m.default.ms ?? NaN).toFixed(3).padStart(7)}  ` +
        `${tuneKey(m.best.tune).padStart(11)} ${(m.best.ms ?? NaN).toFixed(3).padStart(7)} ${(m.bestGBps ?? NaN).toFixed(1).padStart(6)}`,
    );
  }
  for (const v of r.variants) lines.push(`frame (fuseNorms ${v.fuseNorms}, adaptedTable ${v.adaptedTable}): ${v.frameMs.toFixed(2)} ms (wall)`);
  lines.push(`tuning: ${JSON.stringify(r.tuning)}`);
  return lines.join('\n');
}
