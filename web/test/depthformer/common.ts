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
 * Shared helpers for the Depthformer model tests: one engine per weight
 * bundle and device, built once per test run (uploading 852 MB per test
 * would dominate), and a teacher-forced / free-running frame loop with one
 * submit and one readback per frame.
 */

import {Depthformer, type DepthformerOptions} from '../../src/depthformer/depthformer.js';
import type {Tensor} from '../../src/gpu/buffers.js';
import {regionOf} from '../../src/gpu/readback.js';
import {StepRunner} from '../../src/gpu/runner.js';
import type {Plan} from '../../src/gpu/plan.js';
import {loadModelBundle, type TestContext} from '../../src/testing/index.js';

export type WeightsKind = 'f32' | 'f16' | 'q8';

const BUNDLES: Record<WeightsKind, string> = {
  f32: 'mrt2_small/depthformer',
  f16: 'mrt2_small/depthformer_f16',
  q8: 'mrt2_small/depthformer_q8',
};

/**
 * f32 tolerances (max abs): float32 round-off. For scale, golden vs float32
 * JAX was 2.4e-6 (enc), 5.8e-5 (temporal_out, |x| <= 135), 6.2e-5 (logits).
 */
export const TOL = {enc: 2e-5, temporal: 5e-4, logits: 3e-4};

const engines = new Map<string, {device: GPUDevice; df: Promise<Depthformer>}>();
/** Engines kept alive at once (each holds 0.3-1 GB of SwiftShader memory). */
const MAX_ENGINES = 2;

/**
 * The engine for `kind` on the test device (trace plan included), built with
 * `opts` (pipeline / tuning variants are cached separately). Reset it before
 * use.
 */
export async function getDepthformer(t: TestContext, kind: WeightsKind, opts: DepthformerOptions = {}): Promise<Depthformer> {
  const key = `${kind} ${JSON.stringify(opts)}`;
  const hit = engines.get(key);
  if (hit && hit.device === t.gpu.device) return hit.df;
  if (hit) engines.delete(key);
  while (engines.size >= MAX_ENGINES) {
    const [k, old] = engines.entries().next().value!;
    engines.delete(k);
    old.df.then((e) => e.destroy(), () => {});
  }
  const bundle = await loadModelBundle(BUNDLES[kind]);
  const t0 = performance.now();
  const df = Depthformer.fromBundle(t.gpu, bundle, {trace: true, ...opts});
  engines.set(key, {device: t.gpu.device, df});
  df.catch(() => engines.delete(key));
  const e = await df;
  t.log(`${key} engine built in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  return e;
}

/** Puts the engine into a known state. */
export function resetEngine(df: Depthformer, sampling: {temperature: number; topK: number; seed: number} = {temperature: 1.3, topK: 40, seed: 0}): void {
  df.reset();
  df.setForced(null);
  df.setSampling(sampling);
}

export interface FrameOut {
  tokens: Uint32Array;
  codec: Uint32Array;
  enc: Float32Array;
  temporalOut: Float32Array;
  logits: Float32Array;
}

/**
 * Runs frames through one StepRunner (one submit + one readback each).
 * `before(f)` sets per-frame inputs; `after(f, out)` checks outputs.
 */
export async function runFrames(
  t: TestContext,
  df: Depthformer,
  n: number,
  before: (f: number) => void,
  after: (f: number, out: FrameOut) => void | Promise<void>,
  opts: {plan?: Plan; extra?: Tensor[]} = {},
): Promise<number[]> {
  const runner = new StepRunner(t.gpu, {
    plan: opts.plan ?? df.plan,
    params: df.params,
    readback: [regionOf(df.tokens), regionOf(df.codecTokens), regionOf(df.debug.enc), regionOf(df.debug.temporalOut), regionOf(df.debug.logits)],
    slots: 1,
  });
  const ms: number[] = [];
  try {
    for (let f = 0; f < n; f++) {
      const t0 = performance.now();
      const slot = (await runner.step(() => before(f)))!;
      ms.push(performance.now() - t0);
      const out: FrameOut = {
        tokens: Uint32Array.from(slot.u32(0)),
        codec: Uint32Array.from(slot.u32(1)),
        enc: Float32Array.from(slot.f32(2)),
        temporalOut: Float32Array.from(slot.f32(3)),
        logits: Float32Array.from(slot.f32(4)),
      };
      slot.release();
      await after(f, out);
    }
  } finally {
    runner.destroy();
  }
  return ms;
}

export function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (!(d <= m)) m = Number.isNaN(d) ? Infinity : d;
  }
  return m;
}

export function maxAbs(a: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]));
  return m;
}

export function argmaxAgreement(a: Float32Array, b: Float32Array, rows: number, cols: number): number {
  let agree = 0;
  for (let r = 0; r < rows; r++) {
    let ia = 0;
    let ib = 0;
    for (let c = 1; c < cols; c++) {
      if (a[r * cols + c] > a[r * cols + ia]) ia = c;
      if (b[r * cols + c] > b[r * cols + ib]) ib = c;
    }
    if (ia === ib) agree++;
  }
  return agree;
}
