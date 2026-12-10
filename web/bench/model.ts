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
 * Model benchmark (bench/model.html): one run on the target machine collects
 * everything needed to choose defaults, as one JSON with a Copy button.
 *
 *   npm run dev -> http://localhost:8080/bench/model.html       real browser
 *   npm run bench:model [-- --frames=2 --variants=q8 ...]       headless
 *
 * Steps (all on one device created with `limits: 'minimal'`, the limits the
 * demo uses, unless ?limits=max):
 *  1. adapter info, adapter + device limits, features;
 *  2. for each weights variant (q8, f16, f32): load the engine, check parity
 *     against /testdata/e2e_short_<variant>/ if it exists, then time, after
 *     `warmup` discarded frames (pipelines are compiled at load):
 *       - Depthformer plan alone, codec plan alone, composed engine plan: one
 *         frame at a time (submit -> readback mapped; "latency") and
 *         back-to-back (`frames` submits, then wait; "throughput");
 *       - the engine streaming with 2 frames in flight (what the demo does);
 *       - per-segment GPU time with timestamp queries if available;
 *  3. A/B on one variant (`abVariant`, default f16): Depthformer pipeline
 *     fused vs reference, fuseNorms on/off, adaptedTable on/off,
 *     skipUnchangedConditioning on/off (each built on the same uploaded
 *     weights); codec reasoned default tiles vs the phase-2 tile, and the
 *     compensated iSTFT on/off;
 *  4. optional Calibrate (checkbox / ?calibrate=1): calibrateDepthformer +
 *     calibrateCodec on `calVariant` (default: the fastest variant of step
 *     2), emits an EngineTuning JSON, reloads the engine with it, re-checks
 *     parity (a different tiling changes the float32 summation order) and
 *     re-times streaming. "Save for the demo" stores it in localStorage.
 *
 * URL params: frames (30), warmup (5), variants (q8,f16,f32), ab (1),
 * abVariant (f16), parity (1), parityFrames (5), calibrate (0 | 1 | quick),
 * calVariant, limits (minimal | max), models (bundle base URL), cache (1),
 * autostart (0; the page waits for the Start button otherwise).
 */

import {chooseSplitK, defaultTile, tileError, gpuConvLimits} from '../src/codec/conv.js';
import {Codec, type CodecMeta} from '../src/codec/codec.js';
import {calibrateCodec, formatCalibration} from '../src/codec/calibrate.js';
import {Depthformer, type DepthformerOptions} from '../src/depthformer/depthformer.js';
import {calibrateDepthformer, formatDepthformerCalibration} from '../src/depthformer/calibrate.js';
import {createTensor, type Tensor} from '../src/gpu/buffers.js';
import {createGpu, describeGpu, watchGpuErrors, type Gpu, type GpuErrorEvent, type LimitsMode} from '../src/gpu/device.js';
import {regionOf} from '../src/gpu/readback.js';
import {StepRunner, type Flushable} from '../src/gpu/runner.js';
import type {Plan} from '../src/gpu/plan.js';
import type {SegmentStat} from '../src/gpu/timing.js';
import {FRAME_MS, MagentaEngine, type EngineInfo, type EngineOptions, type WeightsVariant} from '../src/engine/engine.js';
import {checkParity, type ParityResult} from '../src/engine/parity.js';
import {describeTuning, storeTuning, type EngineTuning} from '../src/engine/tuning.js';

const q = new URLSearchParams(location.search);
const num = (k: string, d: number) => (q.has(k) ? Math.max(0, Number(q.get(k))) : d);
const P = {
  frames: Math.max(1, num('frames', 30)),
  warmup: num('warmup', 5),
  variants: (q.get('variants') ?? 'q8,f16,f32').split(',').filter(Boolean) as WeightsVariant[],
  ab: q.get('ab') !== '0',
  abVariant: (q.get('abVariant') ?? 'f16') as WeightsVariant,
  parity: q.get('parity') !== '0',
  parityFrames: Math.max(2, num('parityFrames', 5)),
  calibrate: (q.get('calibrate') ?? '0') as '0' | '1' | 'quick',
  calVariant: (q.get('calVariant') ?? '') as WeightsVariant | '',
  limits: (q.get('limits') === 'max' ? 'max' : 'minimal') as LimitsMode,
  models: q.get('models') ?? '/models/mrt2_small',
  cache: q.get('cache') !== '0',
};
const STYLE = [660, 597, 771, 56, 264, 215, 748, 497, 175, 934, 902, 175]; // "Disco Funk" (demo/styles.json)

const $ = (id: string) => document.getElementById(id)!;
const out = $('out');
const jsonEl = $('json') as HTMLTextAreaElement;
const tuningEl = $('tuning') as HTMLTextAreaElement;

interface Timing {
  meanMs: number;
  medianMs: number;
  minMs: number;
  maxMs: number;
  p90Ms: number;
  realtimeFactor: number;
}
interface PlanTiming {
  /** One frame at a time: submit -> readback mapped. */
  latency: Timing;
  /** `frames` submits back to back, then wait: wall ms per frame. */
  throughputMs: number;
  dispatches: number;
}
interface VariantResult {
  variant: WeightsVariant;
  load?: {ms: number; downloadedBytes: number; cachedBytes: number};
  info?: EngineInfo;
  parity?: ParityResult | null;
  depthformer?: PlanTiming;
  codec?: PlanTiming;
  engine?: PlanTiming;
  streaming?: {inFlight: number; msPerFrame: number; realtimeFactor: number; engineMetricMs: number};
  gpu?: null | {mode: string; depthformerMs: number; codecMs: number; totalMs: number; segments: Array<{label: string; meanMs: number; minMs: number; maxMs: number}>};
  error?: string;
}
interface AbEntry {
  name: string;
  options?: unknown;
  timing?: PlanTiming;
  /** Relative to the first entry (default), throughput: < 1 is faster. */
  vsDefault?: number;
  error?: string;
}

const result: Record<string, unknown> = {
  kind: 'mrt-web model benchmark',
  version: 2,
  date: new Date().toISOString(),
  userAgent: navigator.userAgent,
  params: P,
  timingNotes: 'All ms are wall-clock in this browser after warm-up frames; latency = one frame submit->readback; ' +
    'throughput = frames submitted back to back. Real time = 40 ms per frame. GPU segment times: timestamp queries ' +
    '(Chrome quantizes them to 100 us unless started with --enable-dawn-features=allow_unsafe_apis).',
};
const gpuErrors: GpuErrorEvent[] = [];
let t0 = 0;

function log(s: string): void {
  out.textContent += s + '\n';
  console.log(s);
}
function step(s: string): void {
  $('step').textContent = s;
  log(s);
}
const f = (x: number | undefined | null) => (x === undefined || x === null || !Number.isFinite(x) ? String(x) : x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2));
const rtf = (ms: number) => FRAME_MS / ms;
const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));

function stats(ms: number[]): Timing {
  const s = [...ms].sort((a, b) => a - b);
  const mean = ms.reduce((a, b) => a + b, 0) / ms.length;
  const med = s[Math.floor(s.length / 2)];
  return {meanMs: mean, medianMs: med, minMs: s[0], maxMs: s[s.length - 1], p90Ms: s[Math.min(s.length - 1, Math.floor(s.length * 0.9))], realtimeFactor: rtf(med)};
}

/** Times one plan (warm-up frames discarded): latency and back-to-back throughput. */
async function timePlan(gpu: Gpu, plan: Plan, read: Tensor, params: Flushable[]): Promise<PlanTiming> {
  const runner = new StepRunner(gpu, {plan, readback: [regionOf(read, Math.min(16, read.shape.reduce((a, b) => a * b, 1)))], slots: 1, params});
  try {
    for (let i = 0; i < P.warmup; i++) (await runner.step())?.release();
    const ms: number[] = [];
    for (let i = 0; i < P.frames; i++) {
      const a = performance.now();
      (await runner.step())?.release();
      ms.push(performance.now() - a);
    }
    for (const p of params) p.flush();
    await gpu.queue.onSubmittedWorkDone();
    const a = performance.now();
    for (let i = 0; i < P.frames; i++) plan.run(gpu);
    await gpu.queue.onSubmittedWorkDone();
    const throughputMs = (performance.now() - a) / P.frames;
    return {latency: stats(ms), throughputMs, dispatches: plan.dispatchCount};
  } finally {
    runner.destroy();
  }
}
const fmtP = (t: PlanTiming) =>
  `latency median ${f(t.latency.medianMs)} ms (min ${f(t.latency.minMs)}, p90 ${f(t.latency.p90Ms)}), back-to-back ${f(t.throughputMs)} ms/frame, ${t.dispatches} dispatches`;

async function loadEngine(gpu: Gpu, variant: WeightsVariant, extra: Partial<EngineOptions> = {}): Promise<{e: MagentaEngine; load: VariantResult['load']}> {
  let last = {loadedBytes: 0, cachedBytes: 0};
  let lastPct = -10;
  const a = performance.now();
  const e = await MagentaEngine.load(gpu, {
    variant,
    cache: P.cache,
    modelBaseUrl: P.models,
    inFlight: 2,
    failOnGpuError: true,
    onGpuError: (x) => gpuErrors.push(x),
    onProgress: (p) => {
      last = p;
      const pct = p.totalBytes ? (100 * p.loadedBytes) / p.totalBytes : 0;
      if (pct - lastPct >= 25 || p.phase === 'ready') {
        lastPct = pct;
        $('step').textContent = `${variant}: ${p.phase} ${(p.loadedBytes / 1048576).toFixed(0)} / ${(p.totalBytes / 1048576).toFixed(0)} MiB`;
      }
    },
    ...extra,
  });
  return {e, load: {ms: performance.now() - a, downloadedBytes: last.loadedBytes - last.cachedBytes, cachedBytes: last.cachedBytes}};
}

async function runParity(e: MagentaEngine, variant: WeightsVariant): Promise<ParityResult | null> {
  if (!P.parity) return null;
  const r = await checkParity(e, `/testdata/e2e_short_${variant}`, P.parityFrames);
  if (!r) log(`  parity: /testdata/e2e_short_${variant}/ not found (run tools/e2e_make_testdata.py), skipped`);
  else {
    const fr = r.freeRunning;
    const tf = r.teacherForced;
    const L = tf.logits;
    log(`  parity vs NumPy golden (${r.frames} frames): grade '${r.grade}'${r.pass ? ' (exact: the test-suite criterion)' : ''}`);
    log(`    free-running: tokens identical for ${fr.tokensMatchingFrames} frames, audio SNR ${f(fr.snrDb)} dB (min frame ${f(fr.minFrameSnrDb)}), frame 0 silent ${fr.frame0Silent}`);
    log(`    teacher-forced: audio SNR ${f(tf.snrDb)} dB (min frame ${f(tf.minFrameSnrDb)})` + (L
      ? `, logits max |diff| ${L.maxAbsDiff.toExponential(2)}, mean KL ${L.meanKl.toExponential(2)}, golden in top-k ${L.goldenInTopK}/${L.draws}, ` +
        `replica draws agree ${L.replicaAgrees}/${L.draws} (max gap ${L.maxDisagreementGap.toExponential(2)})`
      : ' (golden has no logits: regenerate with tools/e2e_make_testdata.py)'));
    const fb = (result.adapter as {isFallback?: boolean} | undefined)?.isFallback;
    if (!r.pass && r.grade !== 'failed' && !fb) log(`    (on a hardware GPU '${r.grade}' means driver arithmetic differs from SwiftShader; the results are not wrong)`);
  }
  return r;
}

async function benchVariant(gpu: Gpu, variant: WeightsVariant): Promise<{r: VariantResult; e: MagentaEngine}> {
  step(`\n== ${variant} ==`);
  const {e, load} = await loadEngine(gpu, variant);
  const r: VariantResult = {variant, load, info: e.info};
  const i = e.info;
  log(`  loaded in ${(load!.ms / 1000).toFixed(1)} s (${(load!.downloadedBytes / 1e6).toFixed(0)} MB downloaded, ${(load!.cachedBytes / 1e6).toFixed(0)} MB from cache); ` +
    `dispatches/frame: Depthformer ${i.depthformerDispatches} (${i.pipeline}, ${i.depthformerWeights}), codec ${i.codecDispatches} (${i.codecWeights}), engine ${i.dispatchesPerFrame}; ` +
    `weights read/frame: Depthformer ${(i.depthformerBytesPerFrame / 1e6).toFixed(0)} MB (${(i.depthformerBytesPerFrameCondUnchanged / 1e6).toFixed(0)} MB unchanged conditioning), codec ${(i.codecBytesPerFrame / 1e6).toFixed(0)} MB`);
  r.parity = await runParity(e, variant);
  e.setStyle(STYLE);
  const df = e.depthformer;
  df.setConditioning(e.controls.next());
  step(`  ${variant}: Depthformer alone (${P.warmup} warm-up + ${P.frames} frames)`);
  r.depthformer = await timePlan(gpu, df.plan, df.tokens, df.params);
  log(`    ${fmtP(r.depthformer)}`);
  step(`  ${variant}: codec alone`);
  r.codec = await timePlan(gpu, e.codec.plan, e.codec.audio, []);
  log(`    ${fmtP(r.codec)}`);
  step(`  ${variant}: engine plan (Depthformer + codec, one submit)`);
  r.engine = await timePlan(gpu, e.plan, e.codec.audio, df.params);
  log(`    ${fmtP(r.engine)}`);
  step(`  ${variant}: engine streaming, 2 frames in flight`);
  e.reset();
  for (let k = 0; k < P.warmup; k++) await e.nextFrame();
  e.resetMetrics();
  const a = performance.now();
  for (let k = 0; k < P.frames; k++) await e.nextFrame();
  const ms = (performance.now() - a) / P.frames;
  r.streaming = {inFlight: 2, msPerFrame: ms, realtimeFactor: rtf(ms), engineMetricMs: e.metrics().msPerFrame};
  log(`    ${f(ms)} ms/frame -> ${rtf(ms).toFixed(2)}x real time`);
  r.gpu = null;
  if (gpu.features.timestampQuery) {
    step(`  ${variant}: per-segment GPU time (timestamp queries, one pass per segment)`);
    e.setProfiling(true);
    for (let k = 0; k < Math.min(P.warmup, 2); k++) await e.nextFrame();
    e.resetMetrics();
    for (let k = 0; k < P.frames; k++) await e.nextFrame();
    const g = e.gpuTiming()!;
    e.setProfiling(false);
    const segs = g.segments.filter((s: SegmentStat) => !s.label.startsWith('('));
    r.gpu = {mode: g.mode, depthformerMs: g.depthformerMs, codecMs: g.codecMs, totalMs: g.totalMs, segments: segs.map((s) => ({label: s.label, meanMs: s.meanMs, minMs: s.minMs, maxMs: s.maxMs}))};
    log(`    GPU: Depthformer ${f(g.depthformerMs)} ms + codec ${f(g.codecMs)} ms = ${f(g.totalMs)} ms/frame (sum of passes)`);
    for (const s of [...segs].sort((x, y) => y.meanMs - x.meanMs).slice(0, 10)) log(`      ${s.label.padEnd(36)} ${f(s.meanMs).padStart(8)} ms`);
  } else {
    log(`  (no 'timestamp-query' feature: per-segment GPU time unavailable)`);
  }
  return {r, e};
}

/** Depthformer + codec A/B on one loaded engine (variants share its weights). */
async function abTests(gpu: Gpu, e: MagentaEngine): Promise<Record<string, unknown>> {
  const df0 = e.depthformer;
  const isQ8 = e.info.depthformerWeights === 'q8';
  const dfCases: Array<{name: string; opts: DepthformerOptions}> = [
    {name: 'fused (default)', opts: {pipeline: 'fused'}},
    ...(isQ8 ? [] : [{name: 'reference', opts: {pipeline: 'reference'} as DepthformerOptions}]),
    {name: 'fused, fuseNorms off', opts: {pipeline: 'fused', tuning: {fuseNorms: false}}},
    {name: 'fused, adaptedTable off', opts: {pipeline: 'fused', tuning: {adaptedTable: false}}},
    {name: 'fused, skipUnchangedConditioning off (= cost of a frame whose conditioning changed)', opts: {pipeline: 'fused', tuning: {skipUnchangedConditioning: false}}},
  ];
  const dfRes: AbEntry[] = [];
  for (const c of dfCases) {
    step(`  A/B Depthformer ${e.info.variant}: ${c.name}`);
    let df: Depthformer | null = null;
    const ent: AbEntry = {name: c.name, options: c.opts};
    try {
      df = await Depthformer.create(gpu, df0.weights, df0.rawMeta, c.opts);
      df.setConditioning(df0.condIds);
      ent.timing = await timePlan(gpu, df.plan, df.tokens, df.params);
      log(`    ${fmtP(ent.timing)}`);
    } catch (x) {
      ent.error = errMsg(x);
      log(`    FAILED: ${ent.error}`);
    } finally {
      df?.destroy();
    }
    dfRes.push(ent);
  }
  const meta = e.codec.meta as CodecMeta;
  const tokens = createTensor(gpu, [meta.rvq.num_levels], 'u32', {label: 'ab/tokens', init: new Uint32Array(meta.rvq.num_levels).map((_, k) => (k * 97 + 13) % meta.rvq.codebook_size)});
  const limits = gpuConvLimits(gpu);
  const codecCases: Array<{name: string; opts: Partial<Parameters<typeof Codec.create>[3]>}> = [
    {name: 'reasoned default tiles (default)', opts: {}},
    {
      name: 'phase-2 tile (16x64 tiled, kc 16) everywhere, same split-K',
      opts: {
        tileFn: (_n, geo, cur) => {
          const t = {...defaultTile(geo.cout), splitK: cur.splitK};
          if (!tileError(geo, t, t.splitK ?? 1, limits)) return t;
          const args = {x: {groups: geo.G, frames: geo.tin, freq: geo.fin}, weight: {shape: [geo.kt, geo.kf, geo.cin, geo.cout]}, stride: [geo.st, geo.sf] as const, padF: geo.pf};
          return {...t, splitK: chooseSplitK(args, t, true, limits)};
        },
      },
    },
    {name: 'iSTFT plain f32 accumulation (istftCompensated off; less accurate)', opts: {istftCompensated: false}},
    {name: 'iSTFT full basis (istftSymmetry off)', opts: {istftSymmetry: false}},
  ];
  const codecRes: AbEntry[] = [];
  try {
    for (const c of codecCases) {
      step(`  A/B codec ${e.info.codecWeights}: ${c.name}`);
      const ent: AbEntry = {name: c.name, options: Object.fromEntries(Object.entries(c.opts).map(([k, v]) => [k, typeof v === 'function' ? '(function)' : v]))};
      let codec: Codec | null = null;
      try {
        codec = await Codec.create(gpu, e.codec.weights, meta, {...c.opts, tokens, label: 'ab_codec'});
        ent.timing = await timePlan(gpu, codec.plan, codec.audio, []);
        log(`    ${fmtP(ent.timing)}`);
      } catch (x) {
        ent.error = errMsg(x);
        log(`    FAILED: ${ent.error}`);
      } finally {
        codec?.destroy();
      }
      codecRes.push(ent);
    }
  } finally {
    tokens.buffer.destroy();
  }
  for (const list of [dfRes, codecRes]) {
    const base = list[0]?.timing?.throughputMs;
    for (const x of list) if (base && x.timing) x.vsDefault = x.timing.throughputMs / base;
  }
  return {variant: e.info.variant, depthformerWeights: e.info.depthformerWeights, codecWeights: e.info.codecWeights, depthformer: dfRes, codec: codecRes};
}

/** Calibration + tuned engine re-check. */
async function calibrate(gpu: Gpu, variant: WeightsVariant, pipelineAb: AbEntry[] | null, before: VariantResult | undefined): Promise<Record<string, unknown>> {
  const quick = P.calibrate === 'quick';
  step(`\n== Calibrate (${variant}${quick ? ', quick smoke-test mode: 1 matvec key, 1 codec layer' : ''}) ==`);
  const {e} = await loadEngine(gpu, variant);
  let dfCal;
  let codecCal;
  try {
    const progress = (m: string) => ($('step').textContent = `calibrate: ${m}`);
    step('  calibrateDepthformer (matvec launch shapes, fuseNorms / adaptedTable)');
    dfCal = await calibrateDepthformer(gpu, e.depthformer, quick
      ? {keys: [e.depthformer.matvecSites[0].key], variants: false, samples: 2, frames: 2, onProgress: progress}
      : {onProgress: progress});
    log(formatDepthformerCalibration(dfCal).split('\n').map((l) => `    ${l}`).join('\n'));
    step('  calibrateCodec (per-layer conv tiles)');
    codecCal = await calibrateCodec(gpu, e.codec.weights, e.codec.meta as CodecMeta, quick
      ? {layers: [e.codec.convLayers[e.codec.convLayers.length - 1].name], maxCandidates: 2, samples: 2, onProgress: progress}
      : {onProgress: progress});
    log(formatCalibration(codecCal).split('\n').map((l) => `    ${l}`).join('\n'));
  } finally {
    await e.destroy();
  }
  // Pipeline: keep 'fused' unless the A/B measured 'reference' >= 5% faster (f16 / f32 only).
  const ref = pipelineAb?.find((x) => x.name === 'reference')?.vsDefault;
  const tuning: EngineTuning = {
    version: 1,
    depthformer: dfCal.tuning,
    codec: codecCal.tuning,
    ...(ref !== undefined && ref < 0.95 ? {depthformerPipeline: 'reference' as const} : {}),
    source: {adapter: describeGpu(gpu), userAgent: navigator.userAgent, date: new Date().toISOString(), variant, quick},
  };
  step(`  reloading ${variant} with the tuning: ${describeTuning(tuning)}`);
  const {e: t} = await loadEngine(gpu, variant, {tuning});
  let parityAfter: ParityResult | null = null;
  let streamingAfter: number | undefined;
  try {
    parityAfter = await runParity(t, variant);
    t.setStyle(STYLE);
    for (let k = 0; k < P.warmup; k++) await t.nextFrame();
    const a = performance.now();
    for (let k = 0; k < P.frames; k++) await t.nextFrame();
    streamingAfter = (performance.now() - a) / P.frames;
    log(`  tuned streaming: ${f(streamingAfter)} ms/frame (before: ${f(before?.streaming?.msPerFrame)})`);
  } finally {
    await t.destroy();
  }
  tuningEl.value = JSON.stringify(tuning, null, 1);
  ($('tuning-box') as HTMLElement).hidden = false;
  (window as unknown as {__mrtTuning: EngineTuning}).__mrtTuning = tuning;
  return {
    variant,
    quick,
    tuning,
    depthformer: {method: dfCal.method, variants: dfCal.variants, matvec: dfCal.matvec.map((m) => ({key: m.key, count: m.count, defaultMs: m.default.ms, best: m.best.tune, bestMs: m.best.ms, bestGBps: m.bestGBps}))},
    codec: {method: codecCal.method, totalReferenceMs: codecCal.totalReferenceMs, totalBestMs: codecCal.totalBestMs, layers: codecCal.report.map((l) => ({layer: l.layer, referenceMs: l.reference.ms, bestMs: l.best.ms, best: l.best.tile, failed: l.candidates.filter((c) => c.error).length}))},
    parityAfter,
    streamingMsBefore: before?.streaming?.msPerFrame,
    streamingMsAfter: streamingAfter,
  };
}

function estimate(): string {
  const nv = P.variants.length;
  const framesPerVariant = (P.parity ? P.parityFrames : 0) + 4 * (P.warmup + 2 * P.frames) + (P.warmup + P.frames);
  const builds = nv + (P.ab ? 8 : 0) + (P.calibrate !== '0' ? 2 : 0);
  const frames = nv * framesPerVariant + (P.ab ? 8 * (P.warmup + 2 * P.frames) : 0);
  const lo = (frames * 0.02 + builds * 5) / 60;
  const hi = (frames * 0.1 + builds * 20) / 60;
  const cal = P.calibrate === '0' ? '' : ` Calibrate adds roughly ${P.calibrate === 'quick' ? '1' : '3-15'} more minutes (it compiles and times hundreds of candidate kernels).`;
  const mb = {q8: 335, f16: 528, f32: 1052} as Record<string, number>;
  const dl = P.variants.reduce((a, v) => a + (mb[v] ?? 0), 0);
  return `About ${frames} timed frames and ${builds} engine builds: on a desktop GPU we expect roughly ${Math.max(1, Math.round(lo))}-${Math.ceil(hi)} min ` +
    `(an estimate from 20-100 ms per frame and 5-20 s per shader build; nothing has been measured on a real GPU yet), plus the first-time download ` +
    `of up to ${dl} MB (shards are cached afterwards).${cal} On a software adapter it takes hours.`;
}

async function main(): Promise<void> {
  t0 = performance.now();
  ($('start') as HTMLButtonElement).disabled = true;
  $('status').textContent = 'running…';
  const timer = setInterval(() => ($('elapsed').textContent = `${((performance.now() - t0) / 60000).toFixed(1)} min elapsed`), 1000);
  const variants: VariantResult[] = [];
  try {
    const gpu = await createGpu({limits: P.limits});
    const watch = watchGpuErrors(gpu, (x) => {
      gpuErrors.push(x);
      log(`!! GPU ${x.kind}: ${x.message}`);
      $('gpuerr').hidden = false;
      $('gpuerr').textContent = `GPU ${x.kind}: ${x.message}`;
    });
    const a = gpu.adapterInfo;
    const allLimits = (l: GPUSupportedLimits) => {
      const o: Record<string, number> = {};
      for (const k in l) {
        const v = (l as unknown as Record<string, unknown>)[k];
        if (typeof v === 'number') o[k] = v;
      }
      return o;
    };
    result.adapter = {vendor: a.vendor, architecture: a.architecture, device: a.device, description: a.description, isFallback: a.isFallback};
    result.adapterSummary = describeGpu(gpu);
    result.features = {adapter: [...gpu.adapter.features].sort(), device: [...gpu.device.features].sort()};
    result.limitsMode = gpu.limitsMode;
    result.requestedLimits = gpu.requestedLimits;
    result.adapterLimits = allLimits(gpu.adapter.limits);
    result.deviceLimits = allLimits(gpu.limits);
    log(`adapter: ${describeGpu(gpu)}; device limits mode '${gpu.limitsMode}'`);
    log(`frames ${P.frames}, warm-up ${P.warmup}, variants ${P.variants.join(', ')}; real time = ${FRAME_MS} ms per frame`);
    let abResult: Record<string, unknown> | null = null;
    const abVariant = P.variants.includes(P.abVariant) ? P.abVariant : P.variants[0];
    for (const v of P.variants) {
      let e: MagentaEngine | null = null;
      try {
        const b = await benchVariant(gpu, v);
        e = b.e;
        variants.push(b.r);
        if (P.ab && v === abVariant) abResult = await abTests(gpu, e);
      } catch (x) {
        log(`  ${v} FAILED: ${errMsg(x)}`);
        variants.push({variant: v, error: errMsg(x)});
      } finally {
        await e?.destroy().catch(() => {});
      }
      result.variants = variants;
      result.ab = abResult;
      renderSummary(variants, abResult);
    }
    if (P.calibrate !== '0') {
      const ok = variants.filter((v) => v.streaming);
      const best = ok.length ? ok.reduce((x, y) => (y.streaming!.msPerFrame < x.streaming!.msPerFrame ? y : x)).variant : 'f16';
      const cv = (P.calVariant || best) as WeightsVariant;
      try {
        const ab = (abResult?.depthformer as AbEntry[] | undefined) ?? null;
        result.calibration = await calibrate(gpu, cv, abResult?.variant === cv ? ab : null, variants.find((x) => x.variant === cv));
      } catch (x) {
        log(`calibration FAILED: ${errMsg(x)}`);
        result.calibration = {variant: cv, error: errMsg(x)};
      }
    }
    watch.stop();
    result.summary = summarize(variants, abResult);
  } catch (e) {
    result.error = errMsg(e);
    log(`ERROR: ${result.error}`);
    $('summary').textContent = `Benchmark failed: ${result.error}`;
  }
  clearInterval(timer);
  result.gpuErrors = gpuErrors;
  result.elapsedMin = (performance.now() - t0) / 60000;
  jsonEl.value = JSON.stringify(result, (_k, v) => (typeof v === 'number' && !Number.isFinite(v) ? String(v) : v), 1);
  (window as unknown as {__mrtModelBench: unknown}).__mrtModelBench = JSON.parse(jsonEl.value);
  $('status').textContent = gpuErrors.length ? `done, with ${gpuErrors.length} GPU error(s)` : 'done';
  $('step').textContent = `finished in ${(result.elapsedMin as number).toFixed(1)} min`;
}

function summarize(vs: VariantResult[], ab: Record<string, unknown> | null): Record<string, unknown> {
  const ok = vs.filter((v) => v.streaming);
  const fastest = ok.length ? ok.reduce((x, y) => (y.streaming!.msPerFrame < x.streaming!.msPerFrame ? y : x)) : null;
  return {
    realtime: Object.fromEntries(ok.map((v) => [v.variant, v.streaming!.realtimeFactor >= 1])),
    streamingMsPerFrame: Object.fromEntries(ok.map((v) => [v.variant, v.streaming!.msPerFrame])),
    fastestVariant: fastest?.variant ?? null,
    parityGrade: Object.fromEntries(vs.filter((v) => v.parity).map((v) => [v.variant, v.parity!.grade])),
    abVsDefault: ab
      ? Object.fromEntries([...(ab.depthformer as AbEntry[]), ...(ab.codec as AbEntry[])].map((x) => [x.name, x.vsDefault ?? x.error ?? null]))
      : null,
    gpuErrors: gpuErrors.length,
  };
}

function renderSummary(vs: VariantResult[], ab: Record<string, unknown> | null): void {
  const fallback = (result.adapter as {isFallback?: boolean} | undefined)?.isFallback;
  const rows = vs.map((v) => {
    if (!v.streaming) return `<tr><td>${v.variant}</td><td colspan="8" class="bad">${v.error ?? ''}</td></tr>`;
    const r = v.streaming.realtimeFactor;
    const par = v.parity ? `<span class="${v.parity.grade === 'failed' ? 'bad' : 'good'}">${v.parity.grade}</span>` : 'n/a';
    return `<tr><td>${v.variant}</td><td>${f(v.depthformer?.latency.medianMs)}</td><td>${f(v.codec?.latency.medianMs)}</td><td>${f(v.engine?.latency.medianMs)}</td>` +
      `<td>${f(v.engine?.throughputMs)}</td><td>${f(v.streaming.msPerFrame)}</td><td class="${r >= 1 ? 'good' : 'bad'}">${r.toFixed(r < 0.1 ? 4 : 2)}×</td>` +
      `<td>${v.gpu ? `${f(v.gpu.depthformerMs)} + ${f(v.gpu.codecMs)}` : 'n/a'}</td><td>${par}</td></tr>`;
  }).join('');
  const abRows = ab
    ? [...(ab.depthformer as AbEntry[]).map((x) => ['Depthformer', x] as const), ...(ab.codec as AbEntry[]).map((x) => ['codec', x] as const)]
      .map(([w, x]) => `<tr><td>${w}: ${x.name}</td><td>${x.timing ? f(x.timing.throughputMs) : x.error}</td><td>${x.vsDefault ? x.vsDefault.toFixed(2) : ''}</td></tr>`).join('')
    : '';
  $('summary').innerHTML = `${fallback ? '<p class="bad">Software adapter: these are CPU-emulation numbers, not GPU numbers.</p>' : ''}
<table><thead><tr><th>weights</th><th>Depthformer ms</th><th>codec ms</th><th>engine ms</th><th>engine back-to-back</th><th>streaming ms/frame</th><th>real-time factor</th><th>GPU ms (DF + codec)</th><th>parity</th></tr></thead><tbody>${rows}</tbody></table>
<p class="muted">Depthformer / codec / engine: median latency of one frame (submit to readback). Back-to-back: frames submitted without waiting. Streaming: 2 frames in flight (what the demo does). Real time needs &le; 40 ms per frame.</p>
${ab ? `<h3>A/B on ${ab.variant} (back-to-back ms/frame; ratio &lt; 1 is faster than the default)</h3><table><tbody>${abRows}</tbody></table>` : ''}`;
}

$('plan').textContent = estimate();
$('start').addEventListener('click', () => {
  if (($('cal') as HTMLInputElement).checked && P.calibrate === '0') P.calibrate = '1';
  void main();
});
($('cal') as HTMLInputElement).checked = P.calibrate !== '0';
($('cal') as HTMLInputElement).addEventListener('change', () => {
  P.calibrate = ($('cal') as HTMLInputElement).checked ? '1' : '0';
  $('plan').textContent = estimate();
});
$('save').addEventListener('click', () => {
  const t = (window as unknown as {__mrtTuning?: EngineTuning}).__mrtTuning;
  if (!t) return;
  storeTuning(t);
  $('saved').textContent = 'Saved: the demo on this origin will use it (shown under "Load model").';
});
if (q.get('autostart') === '1') void main();
