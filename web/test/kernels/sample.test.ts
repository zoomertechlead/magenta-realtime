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

import {argmax, createSamplingParams, sample} from '../../src/kernels/sample.js';
import {CounterSet} from '../../src/kernels/state.js';
import {Plan} from '../../src/gpu/plan.js';
import {assert, randArray, runPlan, sampleRef, test} from '../../src/testing/index.js';

test('sample: argmax (ties -> lowest index), range offsets, outAdd', async (t) => {
  const logits = randArray(2000, 1, -5, 5);
  logits[1500] = 9;
  logits[1700] = 9; // tie: lowest index wins
  logits[100] = 20; // outside the range
  const tok = t.zeros([4], 'u32');
  const lt = t.tensor(logits);
  await runPlan(
    t.gpu,
    new Plan().add(
      await argmax(t.gpu, {logits: lt, start: 1030, count: 960, tokens: tok, outIndex: 1}),
      await argmax(t.gpu, {logits: lt, start: 1030, count: 960, tokens: tok, outIndex: 2, outAdd: -1030}),
      await argmax(t.gpu, {logits: lt, count: 1, tokens: tok, outIndex: 3}),
    ),
  );
  const r = await t.readU32(tok);
  assert(r[1] === 1500 && r[2] === 470 && r[3] === 0, `got ${Array.from(r)}`);
});

test('sample: Gumbel-max matches the CPU reference (temperature, top-k, soft cap, CFG, counter)', async (t) => {
  const counters = new CounterSet(t.gpu, ['frame']);
  t.defer(() => counters.state.buffer.destroy());
  const configs = [
    {count: 1024, temperature: 1, topK: 1024, softCap: 30},
    {count: 50, temperature: 1, topK: 0, softCap: 0}, // golden: top_k <= 0 acts as k = 1
    {count: 1024, temperature: 1.3, topK: 40, softCap: 30},
    {count: 1000, temperature: 0.7, topK: 1, softCap: 0},
    {count: 300, temperature: 2, topK: 299, softCap: 0},
    {count: 4097, temperature: 1, topK: 17, softCap: 0},
    {count: 37, temperature: 1, topK: 37, softCap: 0, cfg: 1.5},
  ];
  let seed = 10;
  let checked = 0;
  for (const cfgc of configs) {
    const logits = randArray(cfgc.count, seed++, -8, 8);
    const uncond = randArray(cfgc.count, seed++, -8, 8);
    const params = createSamplingParams(t.gpu, {temperature: cfgc.temperature, topK: cfgc.topK, seed: 1234, cfgScale: cfgc.cfg ?? 0});
    t.defer(() => params.buffer.destroy());
    const tok = t.zeros([1], 'u32');
    const d = await sample(t.gpu, {
      logits: t.tensor(logits),
      uncond: cfgc.cfg ? t.tensor(uncond) : undefined,
      softCap: cfgc.softCap || undefined,
      params,
      counter: counters.counter('frame'),
      salt: 3,
      tokens: tok,
    });
    for (const frame of [0, 1, 77]) {
      for (const s of [1234, 99]) {
        counters.reset({frame});
        params.set('seed', s);
        params.flush();
        await runPlan(t.gpu, new Plan().add(d));
        const got = (await t.readU32(tok))[0];
        const ref = sampleRef({
          logits,
          uncond: cfgc.cfg ? uncond : undefined,
          cfgScale: cfgc.cfg,
          softCap: cfgc.softCap,
          temperature: cfgc.temperature,
          topK: cfgc.topK,
          seed: s,
          step: frame,
          salt: 3,
        });
        // f32 (GPU) vs f64 (CPU) noise: accept a different winner only on a near-tie.
        const ok = got === ref.index || Math.abs(ref.scores[got] - ref.scores[ref.index]) < 1e-4;
        assert(ok, `count=${cfgc.count} T=${cfgc.temperature} k=${cfgc.topK} frame=${frame} seed=${s}: got ${got}, ref ${ref.index} (margin ${ref.margin})`);
        if (cfgc.topK > 0) {
          const sorted = Array.from(logits).map((x) => (cfgc.softCap ? cfgc.softCap * Math.tanh(x / cfgc.softCap) : x)).sort((a, b) => b - a);
          const l = cfgc.softCap ? cfgc.softCap * Math.tanh(logits[got] / cfgc.softCap) : logits[got];
          if (!cfgc.cfg) assert(l >= sorted[cfgc.topK - 1] - 1e-5, 'sampled token outside top-k');
        }
        checked++;
      }
    }
  }
  t.log(`${checked} samples matched`);
});

test('sample: empirical distribution follows softmax(l / T)', async (t) => {
  const logits = new Float32Array([0, 1, 2, -1, 0.5]);
  const T = 0.8;
  const params = createSamplingParams(t.gpu, {temperature: T, topK: 5, seed: 7});
  t.defer(() => params.buffer.destroy());
  const N = 4000;
  // One dispatch per draw, each with a different static RNG step.
  const tok = t.zeros([N], 'u32');
  const lt = t.tensor(logits);
  const plan = new Plan();
  for (let i = 0; i < N; i++) plan.add(await sample(t.gpu, {logits: lt, params, stepAdd: i, tokens: tok, outIndex: i}));
  params.flush();
  await runPlan(t.gpu, plan);
  const r = await t.readU32(tok);
  const counts = new Array(5).fill(0);
  for (const x of r) counts[x]++;
  const z = Array.from(logits).reduce((a, l) => a + Math.exp(l / T), 0);
  for (let i = 0; i < 5; i++) {
    const p = Math.exp(logits[i] / T) / z;
    const sd = Math.sqrt((p * (1 - p)) / N);
    assert(Math.abs(counts[i] / N - p) < 5 * sd + 1e-3, `token ${i}: freq ${counts[i] / N}, expected ${p.toFixed(4)}`);
  }
  t.log(`counts ${counts}`);
});
