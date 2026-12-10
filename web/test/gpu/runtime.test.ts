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

import {describeGpu} from '../../src/gpu/device.js';
import {test, assert} from '../../src/testing/index.js';

test('device: adapter, limits and features', async (t) => {
  t.log(describeGpu(t.gpu));
  assert(t.gpu.limits.maxStorageBufferBindingSize >= 128 * 1024 * 1024, 'storage binding >= 128 MiB');
  assert(t.gpu.limits.maxComputeWorkgroupStorageSize >= 16384, 'workgroup storage >= 16 KiB');
});

import {Plan} from '../../src/gpu/plan.js';
import {ParamBlock, ParamStruct} from '../../src/gpu/params.js';
import {StepRunner} from '../../src/gpu/runner.js';
import {regionOf, ReadbackRing} from '../../src/gpu/readback.js';
import {GpuProfiler, profileSegmentsWall} from '../../src/gpu/timing.js';
import {writeTensor} from '../../src/gpu/buffers.js';
import {buildDispatch} from '../../src/kernels/common.js';
import {elementwise} from '../../src/kernels/elementwise.js';
import {expectClose, expectEqual} from '../../src/testing/index.js';

test('pipeline cache: identical specs share one compiled pipeline', async (t) => {
  const code = `@group(0) @binding(0) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(1) fn main() { Y[0] = 42.0; }`;
  const before = t.gpu.pipelines.compiledCount;
  const [a, b] = await Promise.all([
    t.gpu.pipelines.get({label: 'x', code, bindings: ['rw']}),
    t.gpu.pipelines.get({label: 'y', code, bindings: ['rw']}),
  ]);
  assert(a === b, 'same CompiledPipeline object');
  assert(t.gpu.pipelines.compiledCount === before + 1, 'compiled once');
});

test('plan: segments, copies and clears are encoded in order', async (t) => {
  const a = t.tensor([1, 2, 3, 4]);
  const b = t.zeros([4]);
  const c = t.zeros([4]);
  const plan = new Plan('p')
    .segment('first')
    .add(await elementwise(t.gpu, {out: a, expr: 'o * 10.0'}))
    .copy(a, b)
    .segment('second')
    .add(await elementwise(t.gpu, {out: b, expr: 'o + 1.0'}))
    .copy(b, c, 8)
    .clear(a, 8);
  assert(plan.dispatchCount === 2);
  assert(JSON.stringify(plan.segmentLabels) === '["first","second"]', JSON.stringify(plan.segmentLabels));
  plan.run(t.gpu);
  expectClose(await t.readF32(a), [0, 0, 30, 40]);
  expectClose(await t.readF32(b), [11, 21, 31, 41]);
  expectClose(await t.readF32(c), [11, 21, 0, 0]);
});

test('ParamBlock: generated WGSL struct and dirty-flag uploads', async (t) => {
  const S = new ParamStruct('P', {gain: 'f32', count: 'u32', offset: 'i32'});
  assert(S.wgsl.includes('gain: f32,') && S.byteSize === 16, S.wgsl);
  const pb = new ParamBlock(t.gpu, S, {gain: 2, count: 3, offset: -1});
  t.defer(() => pb.buffer.destroy());
  const out = t.zeros([4]);
  const d = await buildDispatch(t.gpu, {
    label: 'param_probe',
    code: `${S.wgsl}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(1) fn main() { Y[0] = p.gain; Y[1] = f32(p.count); Y[2] = f32(p.offset); }`,
    bindings: ['uniform', 'rw'],
    resources: [pb.buffer, out.buffer],
    workgroups: [1],
  });
  const plan = new Plan().add(d);
  pb.flush();
  plan.run(t.gpu);
  expectClose((await t.readF32(out)).slice(0, 3), [2, 3, -1]);
  pb.set('gain', 0.5);
  pb.set('offset', 7);
  assert(pb.get('offset') === 7);
  pb.flush();
  plan.run(t.gpu);
  expectClose((await t.readF32(out)).slice(0, 3), [0.5, 3, 7]);
});

test('StepRunner: one submit + one readback per step, pipelined (several steps in flight)', async (t) => {
  const state = t.zeros([4]);
  const input = t.zeros([4]);
  const plan = new Plan().add(await elementwise(t.gpu, {out: state, inputs: {x: input}, expr: 'o + x'}));
  const runner = new StepRunner(t.gpu, {plan, readback: [regionOf(state)], slots: 3});
  t.defer(() => runner.destroy());
  // Submit 3 steps before reading any (the ring allows 3 in flight).
  const pend = [];
  for (let s = 1; s <= 3; s++) pend.push(await runner.submit(() => writeTensor(t.gpu, input, new Float32Array([s, 0, 0, 1]))));
  const seen: number[][] = [];
  for (const p of pend) {
    const slot = (await p.read())!;
    seen.push(Array.from(slot.f32(0)));
    slot.release();
  }
  expectEqual(seen.map((r) => r[0]), [1, 3, 6]);
  expectEqual(seen.map((r) => r[3]), [1, 2, 3]);
  // A 4th submit while all 3 slots are held must wait for a release.
  const held = [];
  for (let i = 0; i < 3; i++) held.push((await (await runner.submit()).read())!);
  let fourthSubmitted = false;
  const fourth = runner.submit().then((p) => {
    fourthSubmitted = true;
    return p;
  });
  await new Promise((r) => setTimeout(r, 50));
  assert(!fourthSubmitted, 'back-pressure: submit waits for a free slot');
  held[0].release();
  const p4 = await fourth;
  assert(fourthSubmitted);
  (await p4.read())!.release();
  held[1].release();
  held[2].release();
  assert(runner.stepIndex === 7);
});

test('ReadbackRing: several regions in one staging buffer', async (t) => {
  const a = t.tensor(new Uint32Array([1, 2, 3]));
  const b = t.tensor([0.5, 1.5]);
  const ring = new ReadbackRing(t.gpu, [regionOf(a), regionOf(b)], 1);
  t.defer(() => ring.destroy());
  const slot = await ring.acquire();
  const enc = t.gpu.device.createCommandEncoder();
  slot.record(enc);
  t.gpu.queue.submit([enc.finish()]);
  await slot.map();
  expectEqual(slot.u32(0), [1, 2, 3]);
  expectClose(slot.f32(1), [0.5, 1.5]);
  slot.release();
  assert(ring.tryAcquire() === slot);
});

test('GpuProfiler: per-segment timings (timestamp-query or wall fallback)', async (t) => {
  const x = t.zeros([1 << 16]);
  const plan = new Plan('frame')
    .segment('a')
    .add(await elementwise(t.gpu, {out: x, expr: 'o + 1.0'}))
    .segment('b')
    .add(await elementwise(t.gpu, {out: x, expr: 'o * 0.5'}));
  const prof = new GpuProfiler(t.gpu);
  t.defer(() => prof.destroy());
  const runner = new StepRunner(t.gpu, {plan, profiler: prof});
  for (let i = 0; i < 5; i++) await (await runner.submit()).read();
  const stats = prof.summary();
  t.log(`mode=${prof.mode}\n${prof.table()}`);
  if (prof.mode === 'timestamp') {
    assert(stats.some((s) => s.label === 'a') && stats.some((s) => s.label === 'b'), JSON.stringify(stats));
  } else {
    assert(stats.some((s) => s.label === '(step wall)'));
  }
  for (const s of stats) assert(s.count >= 1 && s.meanMs >= 0, JSON.stringify(s));
  const wall = await profileSegmentsWall(t.gpu, plan, 2);
  assert(wall.length === 2 && wall[0].count === 2);
  const x0 = await t.readF32(x);
  assert(Number.isFinite(x0[0]));
});
