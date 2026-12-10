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
 * Model benchmark (bench/model.html): is mrt2_small real time on this GPU?
 *
 *   npm run dev -> http://localhost:8080/bench/model.html       real browser
 *   npm run bench:model [-- --frames=3 --warmup=1 --variants=f16]   headless
 *
 * For each weight variant (f16, f32) it loads the engine and, after
 * `warmup` frames, times `frames` frames of
 *   - the Depthformer plan alone, the codec plan alone and the composed
 *     engine plan, each one frame at a time (submit -> readback mapped:
 *     latency, nothing else in flight);
 *   - the composed engine streaming with 2 frames in flight (throughput,
 *     what the demo does): ms/frame and real-time factor = 40 ms / (ms/frame);
 *   - per-segment GPU time with timestamp queries if the adapter has
 *     'timestamp-query' (each segment then runs as its own compute pass).
 * It reports dispatches per frame, adapter info, features and limits, and
 * a JSON blob (window.__mrtModelBench) to paste back.
 *
 * URL params: frames (default 50), warmup (5), variants (f16,f32),
 * models (bundle base URL), cache (1: use the Cache API, default 1).
 */

import {createGpu, describeGpu, type Gpu} from '../src/gpu/device.js';
import {regionOf} from '../src/gpu/readback.js';
import {StepRunner} from '../src/gpu/runner.js';
import type {Plan} from '../src/gpu/plan.js';
import type {SegmentStat} from '../src/gpu/timing.js';
import {FRAME_MS, MagentaEngine, type WeightsVariant} from '../src/engine/engine.js';
import type {Tensor} from '../src/gpu/buffers.js';

const q = new URLSearchParams(location.search);
const FRAMES = Math.max(1, Number(q.get('frames') ?? 50));
const WARMUP = Math.max(0, Number(q.get('warmup') ?? 5));
const VARIANTS = (q.get('variants') ?? 'f16,f32').split(',').filter(Boolean) as WeightsVariant[];
const CACHE = q.get('cache') !== '0';
const out = document.getElementById('out')!;
const summaryEl = document.getElementById('summary')!;
const jsonEl = document.getElementById('json') as HTMLTextAreaElement;

interface Timing {
  meanMs: number;
  medianMs: number;
  minMs: number;
  maxMs: number;
  p90Ms: number;
  realtimeFactor: number;
}

interface VariantResult {
  variant: WeightsVariant;
  loadMs: number;
  weightBytes: number;
  dispatches: {depthformer: number; codec: number; engine: number};
  submitsPerFrame: 1;
  sequential: {depthformer: Timing; codec: Timing; engine: Timing};
  streaming: {inFlight: number; msPerFrame: number; realtimeFactor: number; wallMsTotal: number};
  gpu: null | {
    mode: 'timestamp' | 'wall';
    depthformerMs: number;
    codecMs: number;
    totalMs: number;
    realtimeFactor: number;
    segments: Array<{label: string; meanMs: number; minMs: number; maxMs: number}>;
  };
  error?: string;
}

function log(s: string): void {
  out.textContent += s + '\n';
}

function stats(ms: number[]): Timing {
  const s = [...ms].sort((a, b) => a - b);
  const mean = ms.reduce((a, b) => a + b, 0) / ms.length;
  const med = s[Math.floor(s.length / 2)];
  return {
    meanMs: mean,
    medianMs: med,
    minMs: s[0],
    maxMs: s[s.length - 1],
    p90Ms: s[Math.min(s.length - 1, Math.floor(s.length * 0.9))],
    realtimeFactor: FRAME_MS / med,
  };
}

const f = (x: number) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2));
const fmtT = (t: Timing) => `median ${f(t.medianMs)} ms (mean ${f(t.meanMs)}, min ${f(t.minMs)}, p90 ${f(t.p90Ms)}, max ${f(t.maxMs)}) -> ${t.realtimeFactor.toFixed(t.realtimeFactor < 0.1 ? 4 : 2)}x real time`;

/** One plan, one frame at a time: submit -> readback mapped. */
async function timePlan(gpu: Gpu, plan: Plan, read: Tensor, params: Array<{flush(): void}>): Promise<Timing> {
  const runner = new StepRunner(gpu, {plan, readback: [regionOf(read)], slots: 1, params});
  try {
    for (let i = 0; i < WARMUP; i++) (await runner.step())?.release();
    const ms: number[] = [];
    for (let i = 0; i < FRAMES; i++) {
      const t0 = performance.now();
      (await runner.step())?.release();
      ms.push(performance.now() - t0);
    }
    return stats(ms);
  } finally {
    runner.destroy();
  }
}

async function benchVariant(gpu: Gpu, variant: WeightsVariant): Promise<VariantResult> {
  log(`\n== ${variant} ==`);
  let lastPct = -10;
  const engine = await MagentaEngine.load(gpu, {
    variant,
    cache: CACHE,
    modelBaseUrl: q.get('models') ?? undefined,
    inFlight: 2,
    onProgress: (p) => {
      const pct = p.totalBytes ? (100 * p.loadedBytes) / p.totalBytes : 0;
      if (pct - lastPct >= 25 || p.phase === 'ready') {
        lastPct = pct;
        log(`  load ${p.phase}: ${(p.loadedBytes / 1048576).toFixed(0)} / ${(p.totalBytes / 1048576).toFixed(0)} MiB (${(p.cachedBytes / 1048576).toFixed(0)} cached)`);
      }
    },
  });
  try {
    const i = engine.info;
    log(`  loaded in ${(i.loadMs / 1000).toFixed(1)} s; dispatches/frame: depthformer ${i.depthformerDispatches}, codec ${i.codecDispatches}, engine ${i.dispatchesPerFrame} (1 submit)`);
    engine.setStyle([660, 597, 771, 56, 264, 215, 748, 497, 175, 934, 902, 175]); // Disco Funk
    const df = engine.depthformer;
    df.setConditioning(engine.controls.next());
    log(`  depthformer alone (${FRAMES} frames after ${WARMUP} warm-up)...`);
    const tDf = await timePlan(gpu, df.plan, df.tokens, df.params);
    log(`    ${fmtT(tDf)}`);
    log(`  codec alone...`);
    const tCodec = await timePlan(gpu, engine.codec.plan, engine.codec.audio, []);
    log(`    ${fmtT(tCodec)}`);
    log(`  engine (depthformer + codec, one submit) one frame at a time...`);
    const tEng = await timePlan(gpu, engine.plan, engine.codec.audio, df.params);
    log(`    ${fmtT(tEng)}`);

    log(`  engine streaming, 2 frames in flight...`);
    engine.reset();
    for (let k = 0; k < WARMUP; k++) await engine.nextFrame();
    engine.resetMetrics();
    const t0 = performance.now();
    for (let k = 0; k < FRAMES; k++) await engine.nextFrame();
    const wall = performance.now() - t0;
    const m = engine.metrics();
    const streaming = {inFlight: 2, msPerFrame: wall / FRAMES, realtimeFactor: FRAME_MS / (wall / FRAMES), wallMsTotal: wall};
    log(`    ${f(streaming.msPerFrame)} ms/frame -> ${streaming.realtimeFactor.toFixed(streaming.realtimeFactor < 0.1 ? 4 : 2)}x real time (engine metric ${f(m.msPerFrame)} ms)`);

    let gpuRes: VariantResult['gpu'] = null;
    if (gpu.features.timestampQuery) {
      log(`  per-segment GPU time (timestamp queries, one pass per segment)...`);
      engine.setProfiling(true);
      for (let k = 0; k < Math.min(WARMUP, 2); k++) await engine.nextFrame();
      engine.resetMetrics();
      for (let k = 0; k < FRAMES; k++) await engine.nextFrame();
      const g = engine.gpuTiming()!;
      engine.setProfiling(false);
      const segs = g.segments.filter((s: SegmentStat) => !s.label.startsWith('('));
      gpuRes = {
        mode: g.mode,
        depthformerMs: g.depthformerMs,
        codecMs: g.codecMs,
        totalMs: g.totalMs,
        realtimeFactor: FRAME_MS / g.totalMs,
        segments: segs.map((s) => ({label: s.label, meanMs: s.meanMs, minMs: s.minMs, maxMs: s.maxMs})),
      };
      log(`    GPU: depthformer ${f(g.depthformerMs)} ms + codec ${f(g.codecMs)} ms = ${f(g.totalMs)} ms/frame (sum of passes)`);
      const top = [...segs].sort((a, b) => b.meanMs - a.meanMs).slice(0, 12);
      log(`    top segments:`);
      for (const s of top) log(`      ${s.label.padEnd(36)} ${f(s.meanMs).padStart(8)} ms`);
    } else {
      log(`  (no 'timestamp-query' feature: per-segment GPU time unavailable)`);
    }
    return {
      variant,
      loadMs: i.loadMs,
      weightBytes: i.weightBytes,
      dispatches: {depthformer: i.depthformerDispatches, codec: i.codecDispatches, engine: i.dispatchesPerFrame},
      submitsPerFrame: 1,
      sequential: {depthformer: tDf, codec: tCodec, engine: tEng},
      streaming,
      gpu: gpuRes,
    };
  } finally {
    await engine.destroy();
  }
}

async function main(): Promise<void> {
  const result: Record<string, unknown> = {
    kind: 'mrt-web model benchmark',
    version: 1,
    date: new Date().toISOString(),
    userAgent: navigator.userAgent,
    frames: FRAMES,
    warmup: WARMUP,
  };
  try {
    const gpu = await createGpu();
    const a = gpu.adapterInfo;
    result.adapter = {vendor: a.vendor, architecture: a.architecture, device: a.device, description: a.description, isFallback: a.isFallback};
    result.adapterSummary = describeGpu(gpu);
    result.features = [...gpu.device.features].sort();
    const lim = gpu.limits as unknown as Record<string, number>;
    result.limits = Object.fromEntries(
      ['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize', 'maxComputeInvocationsPerWorkgroup', 'maxStorageBuffersPerShaderStage', 'maxComputeWorkgroupsPerDimension'].map((k) => [k, lim[k]]),
    );
    log(`adapter: ${describeGpu(gpu)}`);
    log(`frames ${FRAMES}, warm-up ${WARMUP}, variants ${VARIANTS.join(', ')}; real time = ${FRAME_MS} ms per frame`);
    const variants: VariantResult[] = [];
    for (const v of VARIANTS) {
      try {
        variants.push(await benchVariant(gpu, v));
      } catch (e) {
        log(`  ${v} FAILED: ${e instanceof Error ? e.message : e}`);
        variants.push({variant: v, error: String(e)} as VariantResult);
      }
    }
    result.variants = variants;
    summaryEl.innerHTML = summaryHtml(result, variants);
  } catch (e) {
    result.error = e instanceof Error ? `${e.message}` : String(e);
    log(`ERROR: ${result.error}`);
    summaryEl.textContent = `Benchmark failed: ${result.error}`;
  }
  jsonEl.value = JSON.stringify(result, null, 1);
  (window as unknown as {__mrtModelBench: unknown}).__mrtModelBench = result;
  document.getElementById('status')!.textContent = 'done';
}

function summaryHtml(r: Record<string, unknown>, vs: VariantResult[]): string {
  const a = r.adapter as {isFallback: boolean};
  const rows = vs
    .filter((v) => !v.error)
    .map((v) => {
      const rt = v.streaming.realtimeFactor;
      const cls = rt >= 1 ? 'good' : 'bad';
      return `<tr><td>${v.variant}</td><td>${f(v.sequential.depthformer.medianMs)}</td><td>${f(v.sequential.codec.medianMs)}</td>` +
        `<td>${f(v.sequential.engine.medianMs)}</td><td>${f(v.streaming.msPerFrame)}</td><td class="${cls}">${rt.toFixed(rt < 0.1 ? 4 : 2)}×</td>` +
        `<td>${v.gpu ? `${f(v.gpu.depthformerMs)} + ${f(v.gpu.codecMs)}` : 'n/a'}</td><td>${v.dispatches.engine}</td></tr>`;
    })
    .join('');
  const verdict = vs.some((v) => !v.error && v.streaming.realtimeFactor >= 1)
    ? '<p class="good"><strong>Real time on this machine</strong> (streaming ms/frame below 40).</p>'
    : '<p class="bad"><strong>Not real time on this machine</strong> (streaming ms/frame above 40).</p>';
  return `${a.isFallback ? '<p class="bad">Software adapter: these are CPU-emulation numbers, not GPU numbers.</p>' : ''}${verdict}
<table><thead><tr><th>weights</th><th>Depthformer ms</th><th>codec ms</th><th>engine ms</th><th>streaming ms/frame</th><th>real-time factor</th><th>GPU ms (DF + codec)</th><th>dispatches</th></tr></thead><tbody>${rows}</tbody></table>
<p class="muted">Depthformer / codec / engine: one frame at a time, submit to readback (median). Streaming: 2 frames in flight, wall time / frames. Real time needs &le; 40 ms per frame. GPU: timestamp queries, sum of per-segment passes.</p>`;
}

void main();
