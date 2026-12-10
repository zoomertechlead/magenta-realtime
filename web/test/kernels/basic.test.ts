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

/** Tests for elementwise, norm, embed and state kernels. */

import {elementwise, add, addInPlace, scale, fill} from '../../src/kernels/elementwise.js';
import {norm, normResidual} from '../../src/kernels/norm.js';
import {embed} from '../../src/kernels/embed.js';
import {CounterSet, advanceCounters, copy2d, ringWrite} from '../../src/kernels/state.js';
import {f16ToF32, f32ToF16} from '../../src/bundle/f16.js';
import {Plan} from '../../src/gpu/plan.js';
import {
  act,
  assert,
  embedRef,
  expectClose,
  expectEqual,
  layerNormRef,
  randArray,
  randInts,
  rmsNormRef,
  runPlan,
  test,
} from '../../src/testing/index.js';

test('elementwise: expression, broadcast (div/mod), consts, in-place, u32 output', async (t) => {
  const n = 1000; // not a multiple of the workgroup size
  const a = randArray(n, 1);
  const b = randArray(10, 2); // broadcast along rows of 10
  const c = randArray(100, 3); // broadcast along columns: index i / 10
  const out = t.zeros([n]);
  const d = await elementwise(t.gpu, {
    out,
    inputs: {a: t.tensor(a), b: {t: t.tensor(b), mod: 10}, c: {t: t.tensor(c), div: 10}},
    consts: {s: 0.5},
    expr: 's * act_gelu(a + b) - c',
  });
  await runPlan(t.gpu, new Plan().add(d));
  const exp = Float32Array.from(a, (v, i) => 0.5 * act('gelu', v + b[i % 10]) - c[Math.floor(i / 10)]);
  expectClose(await t.readF32(out), exp, {atol: 1e-5});

  // In-place residual: o + a, and helpers.
  const r0 = randArray(n, 4);
  const res = t.tensor(r0);
  const x = t.tensor(a);
  const y2 = t.zeros([n]);
  const y3 = t.zeros([n]);
  const y4 = t.zeros([n]);
  await runPlan(
    t.gpu,
    new Plan().add(
      await addInPlace(t.gpu, res, x),
      await add(t.gpu, y2, x, x),
      await scale(t.gpu, y3, x, -2),
      await fill(t.gpu, y4, 7.25),
    ),
  );
  expectClose(await t.readF32(res), r0.map((v, i) => v + a[i]), {atol: 1e-6});
  expectClose(await t.readF32(y2), a.map((v) => 2 * v), {atol: 1e-6});
  expectClose(await t.readF32(y3), a.map((v) => -2 * v), {atol: 1e-6});
  expectClose(await t.readF32(y4), new Float32Array(n).fill(7.25));

  // Integer output (e.g. token arithmetic).
  const ids = t.tensor(new Uint32Array([5, 6, 7]));
  const outU = t.zeros([3], 'u32');
  await runPlan(t.gpu, new Plan().add(await elementwise(t.gpu, {out: outU, inputs: {a: ids}, expr: 'a * 2.0 + 1.0'})));
  expectEqual(await t.readU32(outU), [11, 13, 15]);
});

test('elementwise: a large grid folds into 2-D dispatch', async (t) => {
  // > 65535 workgroups of 256 -> exercises the y-fold path.
  const n = 65536 * 256 + 300;
  const out = t.zeros([n]);
  await runPlan(t.gpu, new Plan().add(await elementwise(t.gpu, {out, expr: 'f32(i % 1000u)'})));
  const r = await t.readF32(out);
  for (const i of [0, 999, 1000, n - 1, 65535 * 256 + 17]) assert(r[i] === i % 1000, `index ${i}: ${r[i]}`);
});

test('norm: rms / layer, scale, bias, rows, odd dims', async (t) => {
  for (const D of [1, 3, 256, 257, 1024, 3000]) {
    const rows = D > 1000 ? 2 : 3;
    const x = randArray(rows * D, D, -3, 3);
    const s = randArray(D, D + 1);
    const b = randArray(D, D + 2);
    const y1 = t.zeros([rows, D]);
    const y2 = t.zeros([rows, D]);
    const xt = t.tensor(x);
    await runPlan(
      t.gpu,
      new Plan().add(
        await norm(t.gpu, {x: xt, out: y1, dim: D, rows, norm: {kind: 'rms', scale: t.tensor(s)}}),
        await norm(t.gpu, {x: xt, out: y2, dim: D, rows, norm: {kind: 'layer', scale: t.tensor(s), bias: t.tensor(b), eps: 1e-5}}),
      ),
    );
    expectClose(await t.readF32(y1), rmsNormRef(x, D, s), {atol: 1e-5, rtol: 1e-4, label: `rms D=${D}`});
    const lnTol = D === 1 ? {atol: 1e-3} : {atol: 2e-5, rtol: 1e-4};
    expectClose(await t.readF32(y2), layerNormRef(x, D, s, b, 1e-5), {...lnTol, label: `layer D=${D}`});
  }
});

test('norm: fused residual (primer_hybrid boundary) residual += post(x); out = pre(residual)', async (t) => {
  const D = 768;
  const x = randArray(D, 1, -2, 2);
  const r0 = randArray(D, 2, -2, 2);
  const sPost = randArray(D, 3);
  const sPre = randArray(D, 4);
  const res = t.tensor(r0);
  const out = t.zeros([D]);
  await runPlan(
    t.gpu,
    new Plan().add(
      await normResidual(t.gpu, {
        x: t.tensor(x),
        residual: res,
        out,
        dim: D,
        norm: {kind: 'rms', scale: t.tensor(sPost)},
        norm2: {kind: 'rms', scale: t.tensor(sPre)},
      }),
    ),
  );
  const post = rmsNormRef(x, D, sPost);
  const r1 = r0.map((v, i) => v + post[i]);
  expectClose(await t.readF32(res), r1, {atol: 1e-5});
  expectClose(await t.readF32(out), rmsNormRef(r1, D, sPre), {atol: 1e-5, rtol: 1e-4});
  // kind 'none' + residual only: plain add, no out.
  const res2 = t.tensor(r0);
  await runPlan(t.gpu, new Plan().add(await normResidual(t.gpu, {x: t.tensor(x), residual: res2, dim: D, norm: {kind: 'none'}})));
  expectClose(await t.readF32(res2), r0.map((v, i) => v + x[i]), {atol: 1e-6});
});

test('embed: gather-sum with offsets, reserved ids, scale, rows, f16 table, out-of-range ids', async (t) => {
  const V = 300;
  const D = 37;
  const table = randArray(V * D, 5);
  const C = 4;
  const R = 3;
  const ids = randInts(R * C, 6, 0, 60);
  ids[1] = 2; // reserved (not offset)
  ids[5] = 10_000; // out of range -> contributes 0
  const offsets = [0, 60, 120, 180];
  for (const dt of ['f32', 'f16'] as const) {
    const tab = dt === 'f32' ? t.tensor(table, [V, D]) : t.tensor(f32ToF16(table), [V, D], 'f16');
    const ref = dt === 'f32' ? table : f16ToF32(f32ToF16(table));
    const out = t.zeros([R, D]);
    await runPlan(
      t.gpu,
      new Plan().add(
        await embed(t.gpu, {table: tab, ids: t.tensor(ids), out, channels: C, rows: R, channelOffsets: offsets, reservedBelow: 6, scale: 0.25}),
      ),
    );
    expectClose(await t.readF32(out), embedRef(ref, D, ids, C, {offsets, reservedBelow: 6, scale: 0.25}), {atol: 1e-5, label: dt});
  }
  // i32 ids, single row, accumulate.
  const out2 = t.tensor(randArray(D, 9));
  const before = await t.readF32(out2);
  await runPlan(t.gpu, new Plan().add(await embed(t.gpu, {table: t.tensor(table, [V, D]), ids: t.tensor(new Int32Array([7]), [1], 'i32'), out: out2, accumulate: true, scale: 2})));
  expectClose(await t.readF32(out2), before.map((v, d) => v + 2 * table[7 * D + d]), {atol: 1e-6});
});

test('state: counters, ringWrite (1 and 2 pairs), copy2d', async (t) => {
  const counters = new CounterSet(t.gpu, ['a', 'b', 'c']);
  t.defer(() => counters.state.buffer.destroy());
  counters.reset({a: 5, c: 1});
  const width = 10;
  const cap = 4;
  const k = randArray(width, 1);
  const v = randArray(width, 2);
  const kr = t.zeros([cap, width]);
  const vr = t.zeros([cap, width]);
  const plan = new Plan().add(
    await ringWrite(t.gpu, {pairs: [{src: t.tensor(k), ring: kr}, {src: t.tensor(v), ring: vr}], width, capacity: cap, counter: counters.counter('a')}),
    await advanceCounters(t.gpu, [counters.counter('a'), counters.counter('c')], 2),
  );
  await runPlan(t.gpu, plan); // writes slot 5 % 4 = 1, then a=7, c=3
  await runPlan(t.gpu, plan); // writes slot 7 % 4 = 3, then a=9, c=5
  const kk = await t.readF32(kr);
  expectClose(kk.slice(width, 2 * width), k);
  expectClose(kk.slice(3 * width, 4 * width), k);
  expectClose(kk.slice(0, width), new Float32Array(width));
  expectClose((await t.readF32(vr)).slice(3 * width), v);
  expectEqual((await t.readU32(counters.state)).slice(0, 3), [9, 0, 5]);
  // Single pair, static position.
  const r1 = t.zeros([cap, width]);
  await runPlan(t.gpu, new Plan().add(await ringWrite(t.gpu, {pairs: [{src: t.tensor(k), ring: r1}], width, capacity: cap, staticPos: 6})));
  expectClose((await t.readF32(r1)).slice(2 * width, 3 * width), k);
  // copy2d: strided block, accumulate.
  const src = randArray(5 * 9, 3);
  const dst0 = randArray(4 * 7, 4);
  const dst = t.tensor(dst0);
  await runPlan(t.gpu, new Plan().add(await copy2d(t.gpu, {src: t.tensor(src), dst, rows: 3, cols: 4, srcStride: 9, dstStride: 7, accumulate: true})));
  const exp = Float32Array.from(dst0);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) exp[r * 7 + c] += src[r * 9 + c];
  expectClose(await t.readF32(dst), exp, {atol: 1e-6});
});
