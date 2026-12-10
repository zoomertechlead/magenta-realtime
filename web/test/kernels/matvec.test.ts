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

import {matvec} from '../../src/kernels/matvec.js';
import {CounterSet} from '../../src/kernels/state.js';
import {f32ToF16, f16ToF32} from '../../src/bundle/f16.js';
import {transpose2d} from '../../src/bundle/bundle.js';
import {Plan} from '../../src/gpu/plan.js';
import {subview} from '../../src/gpu/buffers.js';
import type {Activation} from '../../src/kernels/common.js';
import {expectClose, matvecRef, randArray, runPlan, test, assert} from '../../src/testing/index.js';

const CASES: Array<{N: number; K: number; B?: number; act?: Activation; bias?: boolean}> = [
  {N: 1, K: 1},
  {N: 7, K: 13},
  {N: 33, K: 4, bias: true},
  {N: 64, K: 100, act: 'gelu', bias: true},
  {N: 257, K: 260, B: 3, act: 'relu'},
  {N: 130, K: 515, B: 2, bias: true, act: 'elu'},
  {N: 256, K: 1024, B: 1, act: 'silu'},
  {N: 5, K: 6, B: 8, bias: true, act: 'tanh'},
];

for (const layout of ['oi', 'io'] as const) {
  for (const wd of ['f32', 'f16'] as const) {
    test(`matvec ${layout} ${wd}: awkward sizes, batch, bias, activations`, async (t) => {
      let seed = 1;
      for (const c of CASES) {
        const B = c.B ?? 1;
        const act = c.act ?? 'none';
        let Wf = randArray(c.N * c.K, seed++, -0.5, 0.5); // logical [N][K]
        if (wd === 'f16') Wf = f16ToF32(f32ToF16(Wf)); // reference sees rounded weights
        const Wstore = layout === 'oi' ? Wf : transpose2d(Wf, c.N, c.K); // io: [K][N]
        const x = randArray(B * c.K, seed++);
        const bias = c.bias ? randArray(c.N, seed++) : undefined;
        const Wt =
          wd === 'f32'
            ? t.tensor(Wstore, layout === 'oi' ? [c.N, c.K] : [c.K, c.N])
            : t.tensor(f32ToF16(Wstore), layout === 'oi' ? [c.N, c.K] : [c.K, c.N], 'f16');
        const xt = t.tensor(x, [B, c.K]);
        const yt = t.zeros([B, c.N]);
        const d = await matvec(t.gpu, {
          weight: Wt,
          layout,
          x: xt,
          y: yt,
          batch: B,
          bias: bias ? t.tensor(bias) : undefined,
          activation: act,
        });
        await runPlan(t.gpu, new Plan().add(d));
        const expected = matvecRef(Wf, 'oi', c.N, c.K, x, B, bias, act);
        expectClose(await t.readF32(yt), expected, {atol: 2e-5, rtol: 2e-4, label: `N=${c.N} K=${c.K} B=${B}`});
      }
    });
  }
}

test('matvec: unaligned view offsets use the scalar path, outRange, accumulate', async (t) => {
  const N = 40;
  const K = 24;
  const W = randArray(N * K, 11);
  // Weight lives at element offset 3 inside a bigger buffer (not 4-aligned).
  const big = new Float32Array(N * K + 10);
  big.set(W, 3);
  const bigT = t.tensor(big);
  const Wv = subview(bigT, 3, [N, K]);
  const x = randArray(K, 12);
  const xt = t.tensor(x);
  const y0 = randArray(16, 13);
  const yt = t.tensor(y0);
  // Outputs 10..25 accumulated into y.
  const d = await matvec(t.gpu, {weight: Wv, layout: 'oi', x: xt, y: yt, outRange: {start: 10, count: 16}, accumulate: true});
  await runPlan(t.gpu, new Plan().add(d));
  const full = matvecRef(W, 'oi', N, K, x);
  const exp = y0.map((v, i) => v + full[10 + i]);
  expectClose(await t.readF32(yt), exp, {atol: 1e-5});
  // io layout with an output range (column slice, ldw = full N).
  const Wio = transpose2d(W, N, K);
  const wio = t.tensor(Wio, [K, N]);
  const y2 = t.zeros([7]);
  const d2 = await matvec(t.gpu, {weight: wio, layout: 'io', x: xt, y: y2, outRange: {start: 5, count: 7}});
  await runPlan(t.gpu, new Plan().add(d2));
  expectClose(await t.readF32(y2), full.slice(5, 12), {atol: 1e-5});
});

test('matvec: yRing writes into the slot chosen by a GPU counter', async (t) => {
  const N = 12;
  const K = 8;
  const cap = 3;
  const W = randArray(N * K, 21);
  const counters = new CounterSet(t.gpu, ['pos']);
  t.defer(() => counters.state.buffer.destroy());
  counters.reset({pos: 4}); // slot (4 + 1) % 3 = 2
  const ring = t.zeros([cap, N]);
  const x = randArray(K, 22);
  const d = await matvec(t.gpu, {
    weight: t.tensor(W, [N, K]),
    layout: 'oi',
    x: t.tensor(x),
    y: ring,
    yRing: {counter: counters.counter('pos'), capacity: cap, slotStride: N, staticPos: 1},
  });
  await runPlan(t.gpu, new Plan().add(d));
  const r = await t.readF32(ring);
  const exp = new Float32Array(cap * N);
  exp.set(matvecRef(W, 'oi', N, K, x), 2 * N);
  expectClose(r, exp, {atol: 1e-5});
  assert(r[0] === 0 && r[N] === 0, 'other slots untouched');
});

test('matvec: model-size 4096x1024 and 1024x4096 (oi, f32)', async (t) => {
  for (const [N, K] of [
    [4096, 1024],
    [1024, 4096],
  ]) {
    const W = randArray(N * K, N + K, -0.05, 0.05);
    const x = randArray(K, 7);
    const yt = t.zeros([N]);
    const d = await matvec(t.gpu, {weight: t.tensor(W, [N, K]), layout: 'oi', x: t.tensor(x), y: yt});
    await runPlan(t.gpu, new Plan().add(d));
    expectClose(await t.readF32(yt), matvecRef(W, 'oi', N, K, x), {atol: 1e-4, rtol: 1e-3, label: `${N}x${K}`});
  }
});
