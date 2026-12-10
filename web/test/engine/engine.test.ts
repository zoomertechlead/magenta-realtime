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
 *                  (5 frames), e2e_short_q8 (5 frames: q8 Depthformer + f16
 *                  codec against the NumPy q8 reference); ~10-15 s per frame
 *                  on SwiftShader
 *   --slow:        e2e_long_{f16,f32,q8} (48 frames: past the 41-frame
 *                  attention horizon, 3 conditioning changes)
 */

import {MagentaEngine, type WeightsVariant} from '../../src/engine/engine.js';
import {assert, expectEqual, loadModelBundle, loadTestBundle, test, type TestContext} from '../../src/testing/index.js';
import {compare, readGolden, run, schedule, type RunResult} from './e2e.js';
import {countGpuCalls} from './gpu_calls.js';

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

test('engine e2e q8: 5 frames free-running match the NumPy q8 golden (cond + sampling change at frame 3), one submit/frame', async (t) => {
  const g = await readGolden(await loadTestBundle('e2e_short_q8'));
  const e = await loadEngine(t, 'q8');
  try {
    assert(e.info.depthformerWeights === 'q8' && e.info.pipeline === 'fused', `q8 engine: ${JSON.stringify(e.info)}`);
    assert(e.info.codecUrl.endsWith('/codec_f16'), `q8 pairs with the f16 codec, got ${e.info.codecUrl}`);
    t.log(`weight bytes read per frame: depthformer ${(e.info.depthformerBytesPerFrame / 1e6).toFixed(1)} MB ` +
      `(${(e.info.depthformerBytesPerFrameCondUnchanged / 1e6).toFixed(1)} MB with unchanged conditioning), codec ${(e.info.codecBytesPerFrame / 1e6).toFixed(1)} MB`);
    schedule(e, g);
    const N = g.n;
    const {result: r, counts} = await countGpuCalls(t.gpu.device, () => run(e, N));
    t.log(compare(r, g, N).join('\n'));
    t.log(`latency ms (submit -> mapped, SwiftShader): ${frameMs(r)}; GPU calls: ${JSON.stringify(counts)}`);
    assert(counts.submit === e.submittedFrames && e.submittedFrames === N + e.pendingFrames, `submits ${counts.submit} for ${e.submittedFrames} frames`);
    assert(counts.createBuffer === 0 && counts.createBindGroup === 0 && counts.createComputePipeline === 0 && counts.createShaderModule === 0,
      'GPU objects created while streaming');
    assert(counts.mapAsync === counts.submit, `one readback map per submit (${counts.mapAsync} maps)`);
    assert(counts.beginComputePass === counts.submit, `one compute pass per frame (${counts.beginComputePass} passes)`);
    assert(e.gpuErrors.count === 0, `GPU errors: ${JSON.stringify(e.gpuErrors.first)}`);
  } finally {
    await e.destroy();
  }
}, {timeout: 1_800_000});

for (const variant of ['f16', 'f32', 'q8'] as const) {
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
