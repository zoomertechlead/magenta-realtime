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

import {inverseStftWindow, irfftBasis, overlapAdd, upsample2d, hannWindow} from '../../src/kernels/audio.js';
import {matvec} from '../../src/kernels/matvec.js';
import {CounterSet, advanceCounters} from '../../src/kernels/state.js';
import {Plan} from '../../src/gpu/plan.js';
import {writeTensor} from '../../src/gpu/buffers.js';
import {expectClose, irfftRef, overlapAddRef, randArray, runPlan, test} from '../../src/testing/index.js';

test('overlapAdd: streaming (carried tail, parity double-buffer) == offline overlap-add', async (t) => {
  for (const [C, F, L, S, interleave] of [
    [2, 4, 960, 480, true],
    [1, 3, 10, 3, false],
    [3, 1, 8, 8, false],
    [2, 2, 7, 2, true],
  ] as Array<[number, number, number, number, boolean]>) {
    const steps = 5;
    const win = randArray(L, 1, 0, 1);
    const all = randArray(C * steps * F * L, 2); // [C][steps*F][L]
    const counters = new CounterSet(t.gpu, ['step']);
    t.defer(() => counters.state.buffer.destroy());
    const frames = t.zeros([C, F, L]);
    const out = t.zeros([C * F * S]);
    const state = t.zeros([2 * C * Math.max(L - S, 1)]);
    const plan = new Plan().add(
      await overlapAdd(t.gpu, {frames, window: t.tensor(win), out, state, counter: counters.counter('step'), channels: C, numFrames: F, frameLength: L, frameStep: S, interleave}),
      await advanceCounters(t.gpu, [counters.counter('step')]),
    );
    const got: Float32Array[] = [];
    for (let s = 0; s < steps; s++) {
      const chunk = new Float32Array(C * F * L);
      for (let c = 0; c < C; c++) chunk.set(all.subarray((c * steps * F + s * F) * L, (c * steps * F + s * F + F) * L), c * F * L);
      writeTensor(t.gpu, frames, chunk);
      await runPlan(t.gpu, plan);
      got.push(await t.readF32(out));
    }
    for (let c = 0; c < C; c++) {
      const ref = overlapAddRef(all.subarray(c * steps * F * L, (c + 1) * steps * F * L), steps * F, L, S, win);
      const stream = new Float32Array(steps * F * S);
      for (let s = 0; s < steps; s++) {
        for (let i = 0; i < F * S; i++) stream[s * F * S + i] = interleave ? got[s][i * C + c] : got[s][c * F * S + i];
      }
      expectClose(stream, ref.subarray(0, steps * F * S), {atol: 1e-5, label: `C=${C} F=${F} L=${L} S=${S} ch${c}`});
    }
  }
});

test('irfftBasis via matvec == direct inverse real DFT; inverse STFT window', async (t) => {
  for (const [N, L] of [
    [960, 960],
    [16, 16],
    [15, 15],
    [16, 12],
  ]) {
    const nb = Math.floor(N / 2) + 1;
    const B = 3;
    const spec = randArray(B * 2 * nb, N);
    const y = t.zeros([B, L]);
    await runPlan(t.gpu, new Plan().add(await matvec(t.gpu, {weight: t.tensor(irfftBasis(N, L), [L, 2 * nb]), layout: 'oi', x: t.tensor(spec), y, batch: B})));
    const got = await t.readF32(y);
    for (let b = 0; b < B; b++) {
      const re = spec.subarray(b * 2 * nb, b * 2 * nb + nb);
      const im = spec.subarray(b * 2 * nb + nb, (b + 1) * 2 * nb);
      expectClose(got.subarray(b * L, (b + 1) * L), irfftRef(re, im, N).subarray(0, L), {atol: 2e-5, label: `N=${N} L=${L} b=${b}`});
    }
  }
  // inverseStftWindow is defined by perfect reconstruction: for every sample,
  // sum over overlapping frames of forward_window * inverse_window == 1.
  const L = 960;
  const S = 480;
  const fw = hannWindow(L);
  const iw = inverseStftWindow(L, S);
  for (const i of [0, 1, 100, 479]) {
    let s = 0;
    for (let k = 0; i + k * S < L; k++) s += fw[i + k * S] * iw[i + k * S];
    expectClose([s], [1], {atol: 1e-5, label: `COLA at ${i}`});
  }
});

test('upsample2d: nearest, accumulate', async (t) => {
  const [H, W, C] = [3, 5, 4];
  const x = randArray(H * W * C, 1);
  const y0 = randArray(H * 2 * W * 3 * C, 2);
  const y = t.tensor(y0);
  await runPlan(t.gpu, new Plan().add(await upsample2d(t.gpu, {x: t.tensor(x), out: y, shape: [H, W, C], rate: [2, 3], accumulate: true})));
  const exp = Float32Array.from(y0);
  for (let oy = 0; oy < H * 2; oy++)
    for (let ox = 0; ox < W * 3; ox++)
      for (let c = 0; c < C; c++) exp[(oy * W * 3 + ox) * C + c] += x[(Math.floor(oy / 2) * W + Math.floor(ox / 3)) * C + c];
  expectClose(await t.readF32(y), exp, {atol: 1e-6});
});
