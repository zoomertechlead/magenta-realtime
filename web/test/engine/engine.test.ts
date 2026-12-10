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
 * End-to-end: MagentaEngine (Depthformer + codec composed in one plan)
 * free-running against the composed NumPy golden models
 * (web/tools/e2e_make_testdata.py): conditioning set through the engine's
 * high-level controls, tokens must be identical, audio equal to float32
 * round-off. Covers a mid-stream conditioning + sampling change, reset(),
 * one submit per frame and no GPU object creation per frame.
 *
 *   default suite: e2e_short_f16 (5 frames + reset + 2 frames), e2e_short_f32
 *                  (5 frames); ~10-15 s per frame on SwiftShader
 *   --slow:        e2e_long_{f16,f32} (48 frames: past the 41-frame
 *                  attention horizon, 3 conditioning changes)
 */

import type {Bundle} from '../../src/bundle/bundle.js';
import {maxAbsDiff, snrDb} from '../../src/codec/debug.js';
import {MagentaEngine, SAMPLES_PER_FRAME, type EngineFrame, type WeightsVariant} from '../../src/engine/engine.js';
import {assert, expectEqual, loadModelBundle, loadTestBundle, test, type TestContext} from '../../src/testing/index.js';
import {countGpuCalls} from './gpu_calls.js';

/** Audio tolerance: the codec alone reaches ~110 dB on these weights. */
const MIN_SNR_DB = 90;

interface Golden {
  n: number;
  meta: {seed: number; variant: string; changes_at: number[]};
  style: Int32Array;
  notes: Int32Array;
  drums: Int32Array;
  cfg: Float32Array;
  temperature: Float32Array;
  topK: Int32Array;
  cond: Int32Array;
  tokens: Int32Array;
  audio: Float32Array;
}

async function readGolden(b: Bundle): Promise<Golden> {
  const names = ['style', 'notes', 'drums', 'cfg', 'temperature', 'top_k', 'cond', 'tokens', 'audio'];
  const m = await b.readTensors(names);
  return {
    n: b.info('tokens').shape[0],
    meta: b.meta as Golden['meta'],
    style: m.get('style') as Int32Array,
    notes: m.get('notes') as Int32Array,
    drums: m.get('drums') as Int32Array,
    cfg: m.get('cfg') as Float32Array,
    temperature: m.get('temperature') as Float32Array,
    topK: m.get('top_k') as Int32Array,
    cond: m.get('cond') as Int32Array,
    tokens: m.get('tokens') as Int32Array,
    audio: m.get('audio') as Float32Array,
  };
}

async function loadEngine(t: TestContext, variant: WeightsVariant, inFlight = 2): Promise<MagentaEngine> {
  // Skip (not fail) if the bundles were not exported.
  const urls = MagentaEngine.bundleUrls(variant);
  await loadModelBundle(urls.depthformer.replace('/models/', ''));
  await loadModelBundle(urls.codec.replace('/models/', ''));
  const t0 = performance.now();
  let last = 0;
  const e = await MagentaEngine.load(t.gpu, {variant, cache: false, inFlight, onProgress: (p) => (last = p.totalBytes)});
  t.log(`${variant}: loaded ${(last / 1048576).toFixed(0)} MiB + built in ${((performance.now() - t0) / 1000).toFixed(1)} s; ` +
    `${e.info.dispatchesPerFrame} dispatches/frame (depthformer ${e.info.depthformerDispatches}, codec ${e.info.codecDispatches}), ` +
    `${e.info.segments} segments, readback ${e.info.readbackBytesPerFrame} B/frame`);
  return e;
}

/** Drives the engine's controls from the golden schedule, frame-accurately. */
function schedule(e: MagentaEngine, g: Golden): void {
  e.onBeforeSubmit = (f) => {
    if (f >= g.n) return; // frames submitted ahead past the end: keep the last settings
    e.setStyle(g.style.subarray(f * 12, (f + 1) * 12));
    const notes = g.notes.subarray(f * 128, (f + 1) * 128);
    e.setNotes(notes.every((v) => v === -1) ? null : notes);
    e.setDrums(g.drums[f]);
    e.setCfg({musiccoca: g.cfg[3 * f], notes: g.cfg[3 * f + 1], drums: g.cfg[3 * f + 2]});
    e.setSampling({temperature: g.temperature[f], topK: g.topK[f], seed: g.meta.seed});
  };
}

interface RunResult {
  frames: EngineFrame[];
  conds: Int32Array[];
}

async function run(e: MagentaEngine, n: number): Promise<RunResult> {
  const frames: EngineFrame[] = [];
  const conds: Int32Array[] = [];
  const hook = e.onBeforeSubmit;
  e.onBeforeSubmit = (f) => {
    hook?.(f);
    // Snapshot after the controls are applied (setConditioning runs right after the hook).
    queueMicrotask(() => (conds[f] = Int32Array.from(e.condIds)));
  };
  for (let f = 0; f < n; f++) frames.push(await e.nextFrame());
  e.onBeforeSubmit = hook;
  return {frames, conds};
}

/** Compares a run with the golden vectors; returns a report line per check. */
function compare(r: RunResult, g: Golden, n: number, first = 0): string[] {
  const lines: string[] = [];
  const spf = SAMPLES_PER_FRAME * 2;
  for (let f = 0; f < n; f++) {
    const fr = r.frames[f];
    assert(fr.index === f, `frame ${f}: engine index ${fr.index}`);
    if (r.conds[f]) expectEqual(r.conds[f], g.cond.subarray((first + f) * 144, (first + f + 1) * 144), `frame ${f} conditioning ids`);
    expectEqual(fr.tokens!, g.tokens.subarray((first + f) * 12, (first + f + 1) * 12), `frame ${f} tokens`);
  }
  const got = new Float32Array(n * spf);
  r.frames.slice(0, n).forEach((fr, f) => got.set(fr.audio, f * spf));
  const ref = g.audio.subarray(first * spf, (first + n) * spf);
  if (first === 0) {
    assert(maxAbsDiff(got, ref, 0, spf) === 0 && r.frames[0].audio.every((x) => x === 0), 'frame 0 must be exact silence');
  }
  const s0 = first === 0 ? spf : 0;
  const snr = snrDb(got, ref, s0, n * spf);
  const mad = maxAbsDiff(got, ref, s0, n * spf);
  let peak = 0;
  for (let i = s0; i < ref.length; i++) peak = Math.max(peak, Math.abs(ref[i]));
  lines.push(`tokens identical for ${n} frames; audio frames ${first === 0 ? 1 : first}-${first + n - 1}: ` +
    `SNR ${snr.toFixed(1)} dB, max abs diff ${mad.toExponential(2)} (peak ${peak.toFixed(3)})`);
  for (let f = first === 0 ? 1 : 0; f < n; f++) {
    lines.push(`  frame ${first + f}: SNR ${snrDb(got, ref, f * spf, (f + 1) * spf).toFixed(1)} dB, max abs ${maxAbsDiff(got, ref, f * spf, (f + 1) * spf).toExponential(2)}`);
  }
  assert(snr >= MIN_SNR_DB, `audio SNR ${snr.toFixed(1)} dB < ${MIN_SNR_DB} dB`);
  return lines;
}

function frameMs(r: RunResult): string {
  return r.frames.map((f) => (f.readyAt - f.submittedAt).toFixed(0)).join(' ');
}

test('engine e2e f16: 5 frames free-running match golden (cond + sampling change at frame 3), one submit/frame, reset reproduces', async (t) => {
  const g = await readGolden(await loadTestBundle('e2e_short_f16'));
  const e = await loadEngine(t, 'f16');
  try {
    schedule(e, g);
    const N = g.n;
    const {result: r, counts} = await countGpuCalls(t.gpu.device, () => run(e, N));
    t.log(compare(r, g, N).join('\n'));
    t.log(`latency ms (submit -> mapped, SwiftShader): ${frameMs(r)}`);
    t.log(`GPU calls during ${N} nextFrame() calls: ${JSON.stringify(counts)}; frames submitted ${e.submittedFrames}, pending ${e.pendingFrames}`);
    // One submit per frame (and nothing else submitted) while streaming.
    assert(counts.submit === e.submittedFrames && e.submittedFrames === N + e.pendingFrames, `submits ${counts.submit} for ${e.submittedFrames} frames`);
    assert(counts.createBuffer === 0 && counts.createBindGroup === 0 && counts.createComputePipeline === 0 && counts.createShaderModule === 0,
      'GPU objects created while streaming');
    assert(counts.mapAsync === counts.submit, `one readback map per submit (${counts.mapAsync} maps)`);
    assert(counts.beginComputePass === counts.submit, `one compute pass per frame (${counts.beginComputePass} passes)`);
    // reset(): the stream restarts at frame 0 with identical output (the
    // frame submitted ahead before the reset is dropped).
    e.reset();
    const r2 = await run(e, 2);
    t.log(`after reset: ${compare(r2, g, 2)[0]}; discarded ${e.metrics().framesDiscarded} in-flight frame(s)`);
    for (let f = 0; f < 2; f++) expectEqual(r2.frames[f].audio, r.frames[f].audio, `frame ${f} audio after reset (bit-exact)`);
    assert(e.metrics().framesDiscarded >= 1, 'in-flight frame not discarded');
  } finally {
    await e.destroy();
  }
}, {timeout: 1_800_000});

test('engine e2e f32: 5 frames free-running match golden (cond + sampling change at frame 3), inFlight 1', async (t) => {
  const g = await readGolden(await loadTestBundle('e2e_short_f32'));
  const e = await loadEngine(t, 'f32', 1);
  try {
    schedule(e, g);
    const {result: r, counts} = await countGpuCalls(t.gpu.device, () => run(e, g.n));
    t.log(compare(r, g, g.n).join('\n'));
    t.log(`latency ms (SwiftShader): ${frameMs(r)}; GPU calls: ${JSON.stringify(counts)}`);
    assert(counts.submit === g.n && e.pendingFrames === 0, `expected ${g.n} submits, got ${counts.submit}`);
    assert(counts.mapAsync === g.n, `expected ${g.n} readback maps, got ${counts.mapAsync}`);
    assert(counts.createBuffer === 0 && counts.createBindGroup === 0, 'GPU objects created while streaming');
  } finally {
    await e.destroy();
  }
}, {timeout: 1_800_000});

for (const variant of ['f16', 'f32'] as const) {
  test.slow(`engine e2e ${variant} long: 48 frames free-running match golden (3 conditioning changes, > attention horizon)`, async (t) => {
    const g = await readGolden(await loadTestBundle(`e2e_long_${variant}`));
    const e = await loadEngine(t, variant);
    try {
      e.setProfiling(true);
      schedule(e, g);
      const r = await run(e, g.n);
      t.log(compare(r, g, g.n).join('\n'));
      t.log(`latency ms (SwiftShader): ${frameMs(r)}`);
      const m = e.metrics();
      t.log(`metrics: ${JSON.stringify(m)}`);
      const gt = e.gpuTiming();
      if (gt) t.log(`GPU (${gt.mode}): depthformer ${gt.depthformerMs.toFixed(1)} ms, codec ${gt.codecMs.toFixed(1)} ms, total ${gt.totalMs.toFixed(1)} ms per frame`);
    } finally {
      await e.destroy();
    }
  }, {timeout: 7_200_000});
}
