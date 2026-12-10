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
 * Micro-benchmarks for the runtime (bench/index.html).
 *
 *   npm run bench                 headless Chromium, prints table + JSON
 *   npm run dev -> http://localhost:8080/bench/index.html   in a real browser
 *
 * URL params: ?quick=1 (fewer iterations), ?only=matvec,readback (sections).
 * Results are posted to window.__mrtBench (and the page) as JSON.
 *
 * Every number is wall time measured on the CPU around queue submission
 * (performance.now + onSubmittedWorkDone / mapAsync), so it includes driver
 * and scheduling overhead; matvec rows additionally report GPU timestamp
 * time when the adapter supports 'timestamp-query'.
 */

import {createTensor, type Tensor} from '../src/gpu/buffers.js';
import {createGpu, describeGpu, type Gpu} from '../src/gpu/device.js';
import {makeDispatch, Plan, type Dispatch} from '../src/gpu/plan.js';
import {regionOf} from '../src/gpu/readback.js';
import {StepRunner} from '../src/gpu/runner.js';
import {GpuProfiler} from '../src/gpu/timing.js';
import {matvec} from '../src/kernels/matvec.js';

interface Row {
  section: string;
  name: string;
  value: number;
  unit: string;
  note?: string;
}

const params = new URLSearchParams(location.search);
const QUICK = params.get('quick') === '1';
const ONLY = (params.get('only') ?? '').split(',').filter(Boolean);
const rows: Row[] = [];
const out = document.getElementById('out')!;

function emit(r: Row): void {
  rows.push(r);
  const v = r.value >= 100 ? r.value.toFixed(0) : r.value >= 1 ? r.value.toFixed(2) : r.value.toPrecision(3);
  out.textContent += `${r.section.padEnd(10)} ${r.name.padEnd(44)} ${v.padStart(10)} ${r.unit}${r.note ? `   (${r.note})` : ''}\n`;
}

async function timeIt(gpu: Gpu, fn: () => void, iters: number): Promise<number> {
  fn(); // warm-up
  await gpu.queue.onSubmittedWorkDone();
  const t0 = performance.now();
  for (let i = 0; i < iters; i++) fn();
  await gpu.queue.onSubmittedWorkDone();
  return (performance.now() - t0) / iters;
}

function submitPlan(gpu: Gpu, plan: Plan): void {
  const enc = gpu.device.createCommandEncoder();
  plan.encode(enc);
  gpu.queue.submit([enc.finish()]);
}

async function tinyDispatches(gpu: Gpu, n: number, buf: Tensor, distinctPipelines: boolean): Promise<Dispatch[]> {
  const mk = (k: number) =>
    gpu.pipelines.get({
      label: `bench/tiny${k}`,
      code: `@group(0) @binding(0) var<storage, read_write> b: array<u32>;
@compute @workgroup_size(1) fn main() { b[${k}] = b[${k}] + 1u; }`,
      bindings: ['rw'],
    });
  const p = [await mk(0), await mk(1)];
  const out: Dispatch[] = [];
  for (let i = 0; i < n; i++) {
    out.push(makeDispatch(gpu, distinctPipelines ? p[i & 1] : p[0], [buf.buffer], [1], `tiny${i}`));
  }
  return out;
}

async function benchDispatch(gpu: Gpu): Promise<void> {
  const S = 'dispatch';
  const buf = createTensor(gpu, [64], 'u32');
  const N = 1000;
  const iters = QUICK ? 3 : 10;
  for (const distinct of [false, true]) {
    const ds = await tinyDispatches(gpu, N, buf, distinct);
    const one = new Plan('one').add(ds[0]);
    const many = new Plan('many').add(...ds);
    const t1 = await timeIt(gpu, () => submitPlan(gpu, one), iters * 10);
    const tn = await timeIt(gpu, () => submitPlan(gpu, many), iters);
    const what = distinct ? 'alternating 2 pipelines' : 'same pipeline';
    emit({section: S, name: `per dispatch, ${N} in one pass (${what})`, value: ((tn - t1) / (N - 1)) * 1000, unit: 'us'});
    if (!distinct) emit({section: S, name: 'submit + wait, 1 dispatch', value: t1 * 1000, unit: 'us'});
  }
  // Encoding cost alone (CPU side, no wait).
  const ds = await tinyDispatches(gpu, N, buf, false);
  const plan = new Plan('enc').add(...ds);
  const t0 = performance.now();
  const encIters = QUICK ? 5 : 20;
  for (let i = 0; i < encIters; i++) {
    const enc = gpu.device.createCommandEncoder();
    plan.encode(enc);
    enc.finish();
  }
  emit({section: S, name: `CPU encode only, per dispatch (${N}/pass)`, value: ((performance.now() - t0) / encIters / N) * 1000, unit: 'us'});
  await gpu.queue.onSubmittedWorkDone();
  buf.buffer.destroy();
}

async function benchSubmits(gpu: Gpu): Promise<void> {
  const S = 'submit';
  const buf = createTensor(gpu, [64], 'u32');
  const N = 200;
  const iters = QUICK ? 2 : 5;
  const ds = await tinyDispatches(gpu, N, buf, false);
  const all = new Plan('all').add(...ds);
  const tOne = await timeIt(gpu, () => submitPlan(gpu, all), iters);
  const tMany = await timeIt(gpu, () => {
    for (const d of ds) {
      const enc = gpu.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(d.pipeline);
      pass.setBindGroup(0, d.bindGroup);
      pass.dispatchWorkgroups(1);
      pass.end();
      gpu.queue.submit([enc.finish()]);
    }
  }, iters);
  const tPasses = await timeIt(gpu, () => {
    const enc = gpu.device.createCommandEncoder();
    for (const d of ds) {
      const pass = enc.beginComputePass();
      pass.setPipeline(d.pipeline);
      pass.setBindGroup(0, d.bindGroup);
      pass.dispatchWorkgroups(1);
      pass.end();
    }
    gpu.queue.submit([enc.finish()]);
  }, iters);
  emit({section: S, name: `${N} dispatches: 1 pass, 1 submit`, value: tOne, unit: 'ms'});
  emit({section: S, name: `${N} dispatches: ${N} passes, 1 submit`, value: tPasses, unit: 'ms'});
  emit({section: S, name: `${N} dispatches: ${N} submits`, value: tMany, unit: 'ms'});
  buf.buffer.destroy();
}

interface MatShape {
  name: string;
  n: number; // outputs
  k: number; // inputs
}

async function benchMatvec(gpu: Gpu): Promise<void> {
  const S = 'matvec';
  const shapes: MatShape[] = [
    {name: 'temporal ffn1 4096x1024', n: 4096, k: 1024},
    {name: 'temporal ffn2 1024x4096', n: 1024, k: 4096},
    {name: 'temporal q/k/v/o 1024x1024', n: 1024, k: 1024},
    {name: 'depth ffn1 3072x768', n: 3072, k: 768},
    {name: 'depth logits (1 level) 1024x768', n: 1024, k: 768},
    {name: 'encoder-size 1024x256', n: 1024, k: 256},
  ];
  type Variant = {layout: 'oi' | 'io'; dtype: 'f32' | 'f16'; batch: number};
  const variants: Variant[] = [
    {layout: 'oi', dtype: 'f32', batch: 1},
    {layout: 'oi', dtype: 'f16', batch: 1},
    {layout: 'io', dtype: 'f32', batch: 1},
    {layout: 'oi', dtype: 'f32', batch: 4},
  ];
  const prof = gpu.features.timestampQuery ? new GpuProfiler(gpu, 4) : null;
  const reps = QUICK ? 4 : 10;
  const x = createTensor(gpu, [8 * 4096]);
  const y = createTensor(gpu, [8 * 4096]);
  for (const s of shapes) {
    for (const v of variants) {
      if (v.batch > 1 && s.n !== 4096) continue;
      if (v.layout === 'io' && s.n < 1024) continue;
      const shape = v.layout === 'oi' ? [s.n, s.k] : [s.k, s.n];
      const w = createTensor(gpu, shape, v.dtype);
      const d = await matvec(gpu, {weight: w, layout: v.layout, x, y, batch: v.batch});
      const plan = new Plan('mv');
      plan.segment('mv');
      for (let i = 0; i < reps; i++) plan.add(d);
      const ms = (await timeIt(gpu, () => submitPlan(gpu, plan), QUICK ? 2 : 4)) / reps;
      let gpuMs = NaN;
      if (prof) {
        prof.reset();
        for (let i = 0; i < 3; i++) {
          prof.beginFrame();
          const enc = gpu.device.createCommandEncoder();
          plan.encode(enc, prof);
          prof.resolve(enc);
          gpu.queue.submit([enc.finish()]);
          await prof.collect();
        }
        const st = prof.summary().find((r) => r.label === 'mv');
        if (st) gpuMs = st.minMs / reps;
      }
      const bytes = s.n * s.k * (v.dtype === 'f16' ? 2 : 4);
      emit({
        section: S,
        name: `${s.name} ${v.layout} ${v.dtype}${v.batch > 1 ? ` batch${v.batch}` : ''}`,
        value: ms * 1000,
        unit: 'us',
        note: `${(bytes / ms / 1e6).toFixed(2)} GB/s weights` + (Number.isFinite(gpuMs) ? `; timestamp ${(gpuMs * 1000).toFixed(0)} us` : ''),
      });
      w.buffer.destroy();
    }
  }
  prof?.destroy();
  x.buffer.destroy();
  y.buffer.destroy();
}

async function benchReadback(gpu: Gpu): Promise<void> {
  const S = 'readback';
  const iters = QUICK ? 10 : 50;
  for (const bytes of [16, 1920 * 2 * 4, 1 << 20]) {
    const src = createTensor(gpu, [bytes / 4]);
    const staging = gpu.device.createBuffer({size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
    const once = async () => {
      const enc = gpu.device.createCommandEncoder();
      enc.copyBufferToBuffer(src.buffer, 0, staging, 0, bytes);
      gpu.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      new Float32Array(staging.getMappedRange()).slice();
      staging.unmap();
    };
    await once();
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) await once();
    emit({section: S, name: `copy + mapAsync round trip, ${bytes} B`, value: ((performance.now() - t0) / iters) * 1000, unit: 'us'});
    staging.destroy();
    src.buffer.destroy();
  }
  // StepRunner loop: 1 tiny dispatch + 16 B readback per step.
  const buf = createTensor(gpu, [64], 'u32');
  const [d] = await tinyDispatches(gpu, 1, buf, false);
  const plan = new Plan('step').add(d);
  const runner = new StepRunner(gpu, {plan, readback: [regionOf(buf, 4)], slots: 3});
  const steps = QUICK ? 30 : 200;
  (await runner.step())!.release();
  let t0 = performance.now();
  for (let i = 0; i < steps; i++) (await runner.step())!.release();
  emit({section: S, name: 'StepRunner step, await each readback', value: ((performance.now() - t0) / steps) * 1000, unit: 'us'});
  t0 = performance.now();
  const inflight: Promise<void>[] = [];
  for (let i = 0; i < steps; i++) {
    const p = await runner.submit();
    inflight.push(p.read().then((s) => s!.release()));
  }
  await Promise.all(inflight);
  emit({section: S, name: 'StepRunner step, pipelined (3 slots)', value: ((performance.now() - t0) / steps) * 1000, unit: 'us'});
  runner.destroy();
  buf.buffer.destroy();
}

async function main(): Promise<void> {
  const gpu = await createGpu();
  const adapter = describeGpu(gpu);
  const software = gpu.adapterInfo.isFallback || /swiftshader|llvmpipe|software/i.test(adapter);
  out.textContent = `adapter: ${adapter}\n${software ? 'SOFTWARE ADAPTER: numbers are CPU-emulation timings, only useful as relative signals\n' : ''}\n`;
  const sections: Array<[string, (g: Gpu) => Promise<void>]> = [
    ['dispatch', benchDispatch],
    ['submit', benchSubmits],
    ['matvec', benchMatvec],
    ['readback', benchReadback],
  ];
  gpu.device.addEventListener('uncapturederror', (e) => {
    out.textContent += `GPU ERROR: ${(e as GPUUncapturedErrorEvent).error.message}\n`;
  });
  for (const [name, fn] of sections) {
    if (ONLY.length && !ONLY.includes(name)) continue;
    await fn(gpu);
  }
  const result = {adapter, software, quick: QUICK, userAgent: navigator.userAgent, rows};
  out.textContent += `\n${JSON.stringify(result)}\n`;
  (window as unknown as {__mrtBench: unknown}).__mrtBench = result;
}

main().catch((e) => {
  out.textContent += `\nFAILED: ${e instanceof Error ? e.stack ?? e.message : String(e)}\n`;
  (window as unknown as {__mrtBench: unknown}).__mrtBench = {error: String(e)};
});
