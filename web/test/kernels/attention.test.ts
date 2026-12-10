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

import {attention, perDimScale} from '../../src/kernels/attention.js';
import {CounterSet} from '../../src/kernels/state.js';
import {Plan} from '../../src/gpu/plan.js';
import {attentionRef, expectClose, randArray, runPlan, test} from '../../src/testing/index.js';

interface Case {
  H: number;
  Hkv?: number;
  D: number;
  cap: number;
  n: number; // valid slots
  sink?: boolean;
  perDim?: boolean;
  softCap?: number;
  batch?: number;
  useCounter?: boolean;
}

const CASES: Case[] = [
  {H: 1, D: 1, cap: 1, n: 1},
  {H: 8, D: 128, cap: 42, n: 42, sink: true, perDim: true, useCounter: true}, // temporal self/cross (full ring)
  {H: 8, D: 128, cap: 42, n: 5, sink: true, perDim: true, useCounter: true}, // warm-up (partially filled)
  {H: 6, D: 128, cap: 13, n: 7, perDim: true}, // depth decoder level 6
  {H: 8, D: 32, cap: 42, n: 0, sink: true}, // nothing valid but the sink
  {H: 4, Hkv: 2, D: 20, cap: 70, n: 70, softCap: 5}, // GQA, cap > 64 threads, soft cap
  {H: 3, D: 7, cap: 9, n: 4, batch: 3, sink: true}, // batch (CFG)
  {H: 2, D: 16, cap: 5, n: 0}, // fully masked, no sink -> zeros
];

test('attention: single query over KV ring (sinks, per-dim scale, GQA, soft cap, batch, masking)', async (t) => {
  let seed = 100;
  for (const c of CASES) {
    const Hkv = c.Hkv ?? c.H;
    const B = c.batch ?? 1;
    const row = Hkv * c.D;
    const q = randArray(B * c.H * c.D, seed++, -2, 2);
    const k = randArray(B * c.cap * row, seed++, -1, 1);
    const v = randArray(B * c.cap * row, seed++, -1, 1);
    const pds = randArray(c.D, seed++, -1, 1);
    const sk = randArray(row, seed++);
    const sv = randArray(row, seed++);
    const out = t.zeros([B, c.H * c.D]);
    let counter;
    if (c.useCounter) {
      const cs = new CounterSet(t.gpu, ['step']);
      t.defer(() => cs.state.buffer.destroy());
      cs.reset({step: c.n - 1}); // pre-advance counter; validAdd = 1
      counter = cs.counter('step');
    }
    const qs = perDimScale(pds);
    const d = await attention(t.gpu, {
      q: t.tensor(q),
      k: t.tensor(k),
      v: t.tensor(v),
      out,
      numHeads: c.H,
      numKvHeads: Hkv,
      headDim: c.D,
      capacity: c.cap,
      counter,
      validAdd: c.useCounter ? 1 : c.n,
      qScale: c.perDim ? t.tensor(qs) : undefined,
      sink: c.sink ? {k: t.tensor(sk), v: t.tensor(sv)} : undefined,
      softCap: c.softCap,
      zeroFullyMasked: !c.sink,
      batch: B,
    });
    await runPlan(t.gpu, new Plan().add(d));
    const got = await t.readF32(out);
    for (let b = 0; b < B; b++) {
      const keys = [];
      const vals = [];
      for (let j = 0; j < c.n; j++) {
        const o = (b * c.cap + j) * row;
        keys.push(k.subarray(o, o + row));
        vals.push(v.subarray(o, o + row));
      }
      const exp = attentionRef({
        q: q.subarray(b * c.H * c.D, (b + 1) * c.H * c.D),
        keys,
        values: vals,
        H: c.H,
        Hkv,
        D: c.D,
        qScale: c.perDim ? qs : undefined,
        sinkK: c.sink ? sk : undefined,
        sinkV: c.sink ? sv : undefined,
        softCap: c.softCap,
      });
      expectClose(got.subarray(b * c.H * c.D, (b + 1) * c.H * c.D), exp, {
        atol: 2e-5,
        rtol: 1e-4,
        label: `H=${c.H} D=${c.D} cap=${c.cap} n=${c.n} b=${b}`,
      });
    }
  }
});
