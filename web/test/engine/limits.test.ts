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
 * Portability: the whole engine on a device created with
 * `createGpu({limits: 'minimal'})`, i.e. the WebGPU default limits plus only
 * ENGINE_REQUIRED_LIMITS (gpu/device.ts), instead of the adapter maxima the
 * shared test device gets. SwiftShader's maxima are larger than the
 * defaults (and than many real GPUs' maxima), so anything that only fits
 * because of them would pass every other test; here it fails.
 *
 * For every weights variant (f16, f32, q8; fused plan) and the f16
 * reference plan: load (all pipelines, bind groups and buffers), run the
 * first frames of the e2e golden schedule and compare them (tokens
 * identical, SNR >= 90 dB, frame 0 exact silence), with zero validation /
 * out-of-memory / internal errors on that device. Also checks that a codec
 * tile which only fits a larger workgroup-memory limit is rejected at load
 * (default tile used) rather than failing at dispatch.
 */

import {convGeometry, DEFAULT_CONV_LIMITS, convCandidates, tileError, type TileConfig} from '../../src/codec/conv.js';
import {Codec, type CodecMeta} from '../../src/codec/codec.js';
import {createTensor} from '../../src/gpu/buffers.js';
import {ENGINE_REQUIRED_LIMITS, WEBGPU_DEFAULT_LIMITS, createGpu, watchGpuErrors} from '../../src/gpu/device.js';
import {MagentaEngine, type WeightsVariant} from '../../src/engine/engine.js';
import {assert, loadModelBundle, loadTestBundle, skip, test} from '../../src/testing/index.js';
import {compare, readGolden, run, schedule} from './e2e.js';

const FRAMES = 2; // frame 0 (conditioning changed) + frame 1 (unchanged: the fused plan's skip path)

test('engine under minimal device limits: f16, f32, q8 (fused) and f16 (reference) load and run with zero GPU errors', async (t) => {
  const cases: Array<{variant: WeightsVariant; pipeline: 'fused' | 'reference'}> = [
    {variant: 'q8', pipeline: 'fused'},
    {variant: 'f16', pipeline: 'fused'},
    {variant: 'f16', pipeline: 'reference'},
    {variant: 'f32', pipeline: 'fused'},
  ];
  // Skip (not fail) if nothing was exported.
  const available: typeof cases = [];
  for (const c of cases) {
    const urls = MagentaEngine.bundleUrls(c.variant);
    try {
      await loadModelBundle(urls.depthformer.replace('/models/', ''));
      await loadModelBundle(urls.codec.replace('/models/', ''));
      await loadTestBundle(`e2e_short_${c.variant}`);
      available.push(c);
    } catch (e) {
      t.log(`${c.variant}/${c.pipeline}: ${e instanceof Error ? e.message : e}`);
    }
  }
  if (!available.length) skip('no bundles / e2e vectors');

  const gpu = await createGpu({limits: 'minimal'});
  const errors: string[] = [];
  const watch = watchGpuErrors(gpu, (e) => errors.push(`${e.kind}: ${e.message}`));
  try {
    // The device really has the defaults (nothing silently raised).
    const lim = gpu.limits as unknown as Record<string, number>;
    const raised = ENGINE_REQUIRED_LIMITS as Record<string, number>;
    for (const [k, v] of Object.entries(WEBGPU_DEFAULT_LIMITS)) {
      const want = raised[k] ?? v;
      assert(lim[k] === want, `minimal device: ${k} = ${lim[k]}, expected ${want}`);
    }
    t.log(`minimal device: raised ${JSON.stringify(raised)}; shared test device has e.g. maxComputeWorkgroupStorageSize ` +
      `${t.gpu.limits.maxComputeWorkgroupStorageSize}, maxStorageBuffersPerShaderStage ${t.gpu.limits.maxStorageBuffersPerShaderStage}, ` +
      `maxStorageBufferBindingSize ${t.gpu.limits.maxStorageBufferBindingSize}`);

    for (const c of available) {
      const g = await readGolden(await loadTestBundle(`e2e_short_${c.variant}`));
      const t0 = performance.now();
      const e = await MagentaEngine.load(gpu, {variant: c.variant, pipeline: c.pipeline, cache: false, inFlight: 1});
      try {
        const loadS = (performance.now() - t0) / 1000;
        schedule(e, g);
        const r = await run(e, FRAMES);
        await gpu.queue.onSubmittedWorkDone();
        t.log(`${c.variant}/${c.pipeline}: loaded in ${loadS.toFixed(1)} s, ${e.info.dispatchesPerFrame} dispatches/frame ` +
          `(Depthformer ${e.info.depthformerDispatches}, codec ${e.info.codecDispatches}); weights read/frame: Depthformer ` +
          `${(e.info.depthformerBytesPerFrame / 1e6).toFixed(1)} MB (${(e.info.depthformerBytesPerFrameCondUnchanged / 1e6).toFixed(1)} MB unchanged cond), ` +
          `codec ${(e.info.codecBytesPerFrame / 1e6).toFixed(1)} MB; ${compare(r, g, FRAMES)[0]}`);
        assert(e.gpuErrors.count === 0, `${c.variant}/${c.pipeline}: GPU errors ${JSON.stringify(e.gpuErrors.first)}`);

        if (c.variant === 'f16' && c.pipeline === 'fused') {
          // A codec tile that needs more workgroup memory than the default
          // limit: rejected when the codec is built (warning + default tile).
          const meta = e.codec.meta as CodecMeta;
          const layer = e.codec.convLayers.find((l) => {
            const geo = convGeometry(l.args);
            return convCandidates(geo, {limits: {maxWorkgroupStorage: 65536, maxThreads: 256}}).some((x) => tileError(geo, x, x.splitK ?? 1, DEFAULT_CONV_LIMITS));
          });
          assert(layer, 'no codec layer has a candidate tile beyond the default workgroup memory');
          const geo = convGeometry(layer.args);
          const big = convCandidates(geo, {limits: {maxWorkgroupStorage: 65536, maxThreads: 256}})
            .find((x) => tileError(geo, x, x.splitK ?? 1, DEFAULT_CONV_LIMITS)) as TileConfig;
          const tokens = createTensor(gpu, [meta.rvq.num_levels], 'u32', {label: 'limits/tokens'});
          const codec = await Codec.create(gpu, e.codec.weights, meta, {tokens, label: 'limits_codec', tuning: {version: 1, layers: {[layer.name]: big}}});
          try {
            const built = codec.convLayers.find((l) => l.name === layer.name)!;
            assert(!built.tuned, `${layer.name}: tile ${JSON.stringify(big)} should have been rejected (${tileError(geo, big, big.splitK ?? 1, DEFAULT_CONV_LIMITS)})`);
            codec.plan.run(gpu);
            await gpu.queue.onSubmittedWorkDone();
            t.log(`codec tile beyond the default limits for ${layer.name} (${tileError(geo, big, big.splitK ?? 1, DEFAULT_CONV_LIMITS)}) fell back to the default at build`);
          } finally {
            codec.destroy();
            tokens.buffer.destroy();
          }
        }
      } finally {
        await e.destroy();
      }
    }
    await gpu.queue.onSubmittedWorkDone();
    await new Promise((r) => setTimeout(r, 50)); // let uncaptured-error events arrive
    assert(errors.length === 0, `GPU errors on the minimal-limits device:\n${errors.join('\n')}`);
  } finally {
    watch.stop();
    gpu.device.destroy();
  }
}, {timeout: 3_600_000});
