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
 * The WebGPU Depthformer against the golden NumPy model
 * (web/tools/depthformer_golden.py) on `testdata/depthformer_short`:
 * teacher-forced frames, frame-0 per-layer activations, state reset.
 * Long / free-running / f16 runs are in depthformer_slow.test.ts.
 */

import {Plan} from '../../src/gpu/plan.js';
import {regionOf} from '../../src/gpu/readback.js';
import {StepRunner} from '../../src/gpu/runner.js';
import {copy2d} from '../../src/kernels/state.js';
import {assert, expectClose, expectEqual, loadTestBundle, test} from '../../src/testing/index.js';
import {TOL, getDepthformer, maxAbs, maxAbsDiff, resetEngine, runFrames} from './common.js';


test('depthformer: frame-0 per-layer activations match golden (trace plan, teacher-forced)', async (t) => {
  const tb = await loadTestBundle('depthformer_short');
  const df = await getDepthformer(t, 'f32');
  assert(df.tracePlan, 'trace plan');
  resetEngine(df);
  const names = tb.names().filter((n) => n.startsWith('frame0.') && !n.endsWith('_probs'));
  const m = await tb.readTensors(['cond', 'forced', 'temporal_in', ...names]);
  const cond = m.get('cond') as Int32Array;
  const forced = m.get('forced') as Int32Array;
  const nc = cond.length / 6;
  df.setConditioning(cond.subarray(0, nc));
  df.setForced(forced.subarray(0, 12));
  const runner = new StepRunner(t.gpu, {plan: df.tracePlan, params: df.params, readback: [regionOf(df.tokens)], slots: 1});
  t.defer(() => runner.destroy());
  (await runner.step())!.release();
  const rows: string[] = [];
  const check = async (golden: string, tap: string, tol: number) => {
    const g = m.get(golden) as Float32Array;
    const got = await t.readF32(df.debug.trace.get(tap)!);
    const d = maxAbsDiff(got, g.subarray(0, got.length));
    rows.push(`${tap}: max abs diff ${d.toExponential(2)} (max |ref| ${maxAbs(g).toFixed(2)})`);
    expectClose(got, g.subarray(0, got.length), {atol: tol, rtol: 1e-5, label: tap});
  };
  await check('temporal_in', 'temporal_in', 1e-5);
  for (const n of names) {
    const tap = n.slice('frame0.'.length);
    await check(n, tap, tap.startsWith('tmp.') ? TOL.temporal : TOL.logits);
  }
  t.log(rows.join('\n'));
}, {timeout: 600_000});

test('depthformer: depthformer_short teacher-forced, 6 frames: encoder, temporal output, logits match golden', async (t) => {
  const tb = await loadTestBundle('depthformer_short');
  const df = await getDepthformer(t, 'f32');
  resetEngine(df);
  const m = await tb.readTensors(['cond', 'forced', 'enc', 'temporal_out', 'logits']);
  const cond = m.get('cond') as Int32Array;
  const forced = m.get('forced') as Int32Array;
  const enc = m.get('enc') as Float32Array;
  const tout = m.get('temporal_out') as Float32Array;
  const logits = m.get('logits') as Float32Array;
  const F = tb.info('cond').shape[0];
  const nc = tb.info('cond').shape[1];
  const NL = df.meta.target.num_levels;
  const CB = df.meta.target.codebook_size;
  const lines: string[] = [];
  const worst = {enc: 0, temporal: 0, logits: 0};
  const ms = await runFrames(t, df, F, (f) => {
    df.setConditioning(cond.subarray(f * nc, (f + 1) * nc));
    df.setForced(forced.subarray(f * NL, (f + 1) * NL));
  }, (f, out) => {
    const ge = enc.subarray(f * 256, (f + 1) * 256);
    const gt = tout.subarray(f * 1024, (f + 1) * 1024);
    const gl = logits.subarray(f * NL * CB, (f + 1) * NL * CB);
    const de = maxAbsDiff(out.enc, ge);
    const dt = maxAbsDiff(out.temporalOut, gt);
    const dl = maxAbsDiff(out.logits, gl);
    worst.enc = Math.max(worst.enc, de);
    worst.temporal = Math.max(worst.temporal, dt);
    worst.logits = Math.max(worst.logits, dl);
    lines.push(`frame ${f}: enc ${de.toExponential(2)}  temporal_out ${dt.toExponential(2)} (max |ref| ${maxAbs(gt).toFixed(1)})  logits ${dl.toExponential(2)} (max |ref| ${maxAbs(gl).toFixed(1)})`);
    expectClose(out.enc, ge, {atol: TOL.enc, rtol: 1e-5, label: `frame ${f} enc`});
    expectClose(out.temporalOut, gt, {atol: TOL.temporal, rtol: 1e-5, label: `frame ${f} temporal_out`});
    expectClose(out.logits, gl, {atol: TOL.logits, rtol: 1e-5, label: `frame ${f} logits`, shape: [NL, CB]});
    const ft = forced.subarray(f * NL, (f + 1) * NL);
    expectEqual(out.tokens, ft, `frame ${f} tokens (forced)`);
    expectEqual(out.codec, Array.from(ft, (x, k) => x - df.meta.target.num_reserved - k * CB), `frame ${f} codec indices`);
  });
  t.log(lines.join('\n'));
  t.log(`worst: enc ${worst.enc.toExponential(2)}, temporal_out ${worst.temporal.toExponential(2)}, logits ${worst.logits.toExponential(2)}`);
  t.log(`frame wall ms (SwiftShader): ${ms.map((x) => x.toFixed(0)).join(' ')}`);
}, {timeout: 600_000});

test('depthformer: q8 bundle, 3 frames teacher-forced match the NumPy q8 reference (float32 tolerances)', async (t) => {
  const tb = await loadTestBundle('depthformer_q8');
  const df = await getDepthformer(t, 'q8');
  resetEngine(df);
  const m = await tb.readTensors(['cond', 'forced', 'enc', 'temporal_out', 'logits']);
  const cond = m.get('cond') as Int32Array;
  const forced = m.get('forced') as Int32Array;
  const nc = tb.info('cond').shape[1];
  const NL = df.meta.target.num_levels;
  const CB = df.meta.target.codebook_size;
  const lines: string[] = [];
  await runFrames(t, df, 3, (f) => {
    df.setConditioning(cond.subarray(f * nc, (f + 1) * nc));
    df.setForced(forced.subarray(f * NL, (f + 1) * NL));
  }, (f, out) => {
    const ge = (m.get('enc') as Float32Array).subarray(f * 256, (f + 1) * 256);
    const gt = (m.get('temporal_out') as Float32Array).subarray(f * 1024, (f + 1) * 1024);
    const gl = (m.get('logits') as Float32Array).subarray(f * NL * CB, (f + 1) * NL * CB);
    lines.push(`frame ${f}: enc ${maxAbsDiff(out.enc, ge).toExponential(2)}  temporal_out ${maxAbsDiff(out.temporalOut, gt).toExponential(2)}  logits ${maxAbsDiff(out.logits, gl).toExponential(2)}`);
    expectClose(out.enc, ge, {atol: TOL.enc, rtol: 1e-5, label: `frame ${f} enc`});
    expectClose(out.temporalOut, gt, {atol: TOL.temporal, rtol: 1e-5, label: `frame ${f} temporal_out`});
    expectClose(out.logits, gl, {atol: TOL.logits, rtol: 1e-5, label: `frame ${f} logits`, shape: [NL, CB]});
    expectEqual(out.tokens, forced.subarray(f * NL, (f + 1) * NL), `frame ${f} tokens (forced)`);
  });
  t.log(lines.join('\n'));
  t.log(`q8 stats: ${JSON.stringify(df.stats)}`);
}, {timeout: 900_000});

/** Counts GPU object creation and queue writes while `fn` runs. */
async function countGpuCalls<T>(device: GPUDevice, fn: () => Promise<T>) {
  const counts = {createBuffer: 0, createBindGroup: 0, createComputePipeline: 0, createShaderModule: 0, beginComputePass: 0, submit: 0, writeBufferBytes: 0};
  const dev = device as unknown as Record<string, unknown>;
  const q = device.queue as unknown as Record<string, unknown>;
  const restore: Array<() => void> = [];
  const wrap = (obj: Record<string, unknown>, name: string, onCall: (args: unknown[]) => void) => {
    const orig = obj[name] as (...a: unknown[]) => unknown;
    obj[name] = function (this: unknown, ...args: unknown[]) {
      onCall(args);
      return orig.apply(this, args);
    };
    restore.push(() => delete obj[name]);
  };
  for (const n of ['createBuffer', 'createBindGroup', 'createComputePipeline', 'createComputePipelineAsync', 'createShaderModule'] as const) {
    wrap(dev, n, () => (counts[n === 'createComputePipelineAsync' ? 'createComputePipeline' : n] += 1));
  }
  wrap(q, 'submit', () => counts.submit++);
  wrap(q, 'writeBuffer', (a) => {
    const data = a[2] as ArrayBuffer | ArrayBufferView;
    counts.writeBufferBytes += (a[4] as number | undefined) ?? data.byteLength;
  });
  const proto = GPUCommandEncoder.prototype as unknown as Record<string, unknown>;
  const origPass = proto.beginComputePass as (...a: unknown[]) => unknown;
  proto.beginComputePass = function (this: unknown, ...args: unknown[]) {
    counts.beginComputePass++;
    return origPass.apply(this, args);
  };
  restore.push(() => (proto.beginComputePass = origPass));
  try {
    const result = await fn();
    return {result, counts};
  } finally {
    for (const r of restore.reverse()) r();
  }
}

test('depthformer: free-running from reset, composed plan, reset() reproduces tokens; no per-frame GPU allocations', async (t) => {
  const sb = await loadTestBundle('depthformer_sampled');
  const meta = sb.meta as {seed: number; temperature: number; top_k: number};
  const m = await sb.readTensors(['cond', 'tokens']);
  const cond = m.get('cond') as Int32Array;
  const golden = m.get('tokens') as Int32Array;
  const df = await getDepthformer(t, 'f32');
  const NL = df.meta.target.num_levels;
  const nc = df.meta.conditioning.num_tokens;
  const N = 2;
  // The integration contract: compose df.plan into an outer plan with a
  // consumer that reads codecTokens on the GPU (here: a copy into `sink`).
  const sink = t.zeros([NL], 'u32');
  const outer = new Plan('engine').add(df.plan).add(await copy2d(t.gpu, {label: 'consumer', src: df.codecTokens, dst: sink, rows: 1, cols: NL}));
  const runner = new StepRunner(t.gpu, {plan: outer, params: df.params, readback: [regionOf(df.tokens), regionOf(sink)], slots: 2});
  t.defer(() => runner.destroy());
  const run = async () => {
    const toks: number[][] = [];
    for (let f = 0; f < N; f++) {
      const slot = (await runner.step(() => df.setConditioning(cond.subarray(f * nc, (f + 1) * nc))))!;
      const tk = Array.from(slot.u32(0));
      const sk = Array.from(slot.u32(1));
      slot.release();
      expectEqual(sk, tk.map((x, k) => x - df.meta.target.num_reserved - k * df.meta.target.codebook_size), `frame ${f} codec indices seen by the consumer`);
      for (const c of sk) assert(c < df.meta.target.codebook_size, `codec index ${c} out of range`);
      toks.push(tk);
    }
    return toks;
  };
  resetEngine(df, {temperature: meta.temperature, topK: meta.top_k, seed: meta.seed});
  (await runner.step(() => df.setConditioning(cond.subarray(0, nc))))!.release(); // warm-up frame (then reset)
  df.reset();
  const {result: a, counts} = await countGpuCalls(t.gpu.device, run);
  df.reset();
  const b = await run();
  for (let f = 0; f < N; f++) {
    expectEqual(a[f], b[f], `frame ${f} tokens after reset`);
    expectEqual(a[f], golden.subarray(f * NL, (f + 1) * NL), `frame ${f} tokens vs golden hash-sampled free run`);
  }
  t.log(`tokens frames 0..${N - 1}: ${a.map((x) => x.join(',')).join(' | ')}`);
  t.log(`during ${N} frames: ${JSON.stringify(counts)}`);
  assert(counts.createBuffer === 0 && counts.createBindGroup === 0 && counts.createComputePipeline === 0 && counts.createShaderModule === 0, 'GPU objects created per frame');
  assert(counts.submit === N, `expected ${N} submits, got ${counts.submit}`);
  assert(counts.beginComputePass === N, `expected one compute pass per frame, got ${counts.beginComputePass}`);
  t.log(`plan: ${df.stats.dispatches} dispatches, ${df.stats.segments} segments; ${JSON.stringify(df.stats)}`);
}, {timeout: 600_000});
