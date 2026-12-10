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

import {conv2d, convShapes, transposeConvPadding} from '../../src/kernels/conv2d.js';
import {f16ToF32, f32ToF16} from '../../src/bundle/f16.js';
import {openBundle} from '../../src/bundle/bundle.js';
import {Plan} from '../../src/gpu/plan.js';
import type {Activation} from '../../src/kernels/common.js';
import {assert, conv2dRef, expectClose, randArray, runPlan, skip, test} from '../../src/testing/index.js';

interface Case {
  H: number;
  W: number;
  Cin: number;
  Cout: number;
  KH: number;
  KW: number;
  strides?: [number, number];
  padding?: [[number, number], [number, number]];
  lhs?: [number, number];
  rhs?: [number, number];
  inAct?: Activation;
  act?: Activation;
  bias?: boolean;
}

const CASES: Case[] = [
  {H: 1, W: 1, Cin: 1, Cout: 1, KH: 1, KW: 1},
  {H: 5, W: 7, Cin: 3, Cout: 8, KH: 3, KW: 3, padding: [[2, 0], [1, 1]], bias: true, inAct: 'elu'}, // streaming 3x3
  {H: 4, W: 6, Cin: 5, Cout: 6, KH: 3, KW: 3, strides: [2, 1], padding: [[1, 1], [1, 1]], act: 'elu'},
  {H: 3, W: 5, Cin: 4, Cout: 4, KH: 4, KW: 3, lhs: [2, 1], padding: [[3, 3], [1, 1]], bias: true}, // transposed-style
  {H: 2, W: 3, Cin: 6, Cout: 5, KH: 3, KW: 6, lhs: [1, 3], padding: [[2, 2], [3, 2]]}, // Cout % 4 != 0
  {H: 6, W: 9, Cin: 2, Cout: 2, KH: 7, KW: 7, padding: [[6, 0], [3, 3]], rhs: [1, 1], inAct: 'elu', bias: true}, // last conv
  {H: 5, W: 5, Cin: 3, Cout: 4, KH: 2, KW: 2, rhs: [2, 2], padding: [[1, 1], [1, 1]]}, // dilated kernel
  {H: 1, W: 5, Cin: 256, Cout: 512, KH: 1, KW: 1, bias: true}, // 1x1 projection
];

test('conv2d: conv_general_dilated semantics vs CPU reference (strides, padding, lhs/rhs dilation, activations)', async (t) => {
  let seed = 1;
  for (const c of CASES) {
    for (const wd of ['f32', 'f16'] as const) {
      const x = randArray(c.H * c.W * c.Cin, seed++);
      let w = randArray(c.KH * c.KW * c.Cin * c.Cout, seed++, -0.5, 0.5);
      if (wd === 'f16') w = f16ToF32(f32ToF16(w));
      const bias = c.bias ? randArray(c.Cout, seed++) : undefined;
      const ref = conv2dRef({
        x, H: c.H, W: c.W, Cin: c.Cin, w, KH: c.KH, KW: c.KW, Cout: c.Cout, bias,
        strides: c.strides, padding: c.padding, lhsDilation: c.lhs, rhsDilation: c.rhs,
        inputActivation: c.inAct, activation: c.act,
      });
      const args = {
        x: t.tensor(x, [c.H, c.W, c.Cin]),
        weight: wd === 'f32' ? t.tensor(w, [c.KH, c.KW, c.Cin, c.Cout]) : t.tensor(f32ToF16(w), [c.KH, c.KW, c.Cin, c.Cout], 'f16'),
        bias: bias ? t.tensor(bias) : undefined,
        out: t.zeros([ref.Ho, ref.Wo, c.Cout]),
        strides: c.strides,
        padding: c.padding,
        lhsDilation: c.lhs,
        rhsDilation: c.rhs,
        inputActivation: c.inAct,
        activation: c.act,
      };
      const s = convShapes(args);
      assert(s.Ho === ref.Ho && s.Wo === ref.Wo, 'shape mismatch');
      await runPlan(t.gpu, new Plan().add(await conv2d(t.gpu, args)));
      expectClose(await t.readF32(args.out), ref.y, {atol: 1e-4, rtol: 1e-4, label: `${JSON.stringify(c)} ${wd}`, shape: [ref.Ho, ref.Wo, c.Cout]});
    }
  }
});

test('conv2d: accumulate adds into the output', async (t) => {
  const x = randArray(2 * 3 * 4, 1);
  const w = randArray(3 * 3 * 4 * 4, 2);
  const y0 = randArray(2 * 3 * 4, 3);
  const out = t.tensor(y0, [2, 3, 4]);
  await runPlan(t.gpu, new Plan().add(await conv2d(t.gpu, {
    x: t.tensor(x, [2, 3, 4]), weight: t.tensor(w, [3, 3, 4, 4]), out, padding: [[2, 0], [1, 1]], accumulate: true,
  })));
  const ref = conv2dRef({x, H: 2, W: 3, Cin: 4, w, KH: 3, KW: 3, Cout: 4, padding: [[2, 0], [1, 1]]});
  expectClose(await t.readF32(out), ref.y.map((v, i) => v + y0[i]), {atol: 1e-5});
});

test('conv2d: matches sequence_layers Conv2D / Conv2DTranspose (JAX golden fixture)', async (t) => {
  let b;
  try {
    b = await openBundle('/dist/fixtures/jax_conv');
  } catch {
    skip('dist/fixtures/jax_conv missing (needs ../.venv with jax; see scripts/fixtures.mjs)');
  }
  const cases = (b.meta as {cases: Array<Record<string, any>>}).cases;
  const data = await b.readTensors();
  for (const c of cases) {
    const isT = c.lhs_dilation[0] > 1 || c.lhs_dilation[1] > 1;
    if (isT) {
      // Our port of transpose_conv_explicit_padding must agree with JAX's.
      const p0 = transposeConvPadding(c.kernel[0], c.lhs_dilation[0], 1, 'causal');
      const p1 = transposeConvPadding(c.kernel[1], c.lhs_dilation[1], 1, 'same');
      assert(JSON.stringify([p0, p1]) === JSON.stringify(c.padding), `${c.name}: padding ${JSON.stringify([p0, p1])} vs ${JSON.stringify(c.padding)}`);
    }
    const [Ho, Wo, Co] = c.out_shape;
    const out = t.zeros([Ho, Wo, Co]);
    await runPlan(t.gpu, new Plan().add(await conv2d(t.gpu, {
      x: t.tensor(data.get(`${c.name}/x`) as Float32Array, [c.T, c.F, c.cin]),
      weight: t.tensor(data.get(`${c.name}/kernel`) as Float32Array, [c.kernel[0], c.kernel[1], c.cin, c.cout]),
      bias: t.tensor(data.get(`${c.name}/bias`) as Float32Array),
      out,
      strides: c.strides,
      padding: c.padding,
      lhsDilation: c.lhs_dilation,
    })));
    expectClose(await t.readF32(out), data.get(`${c.name}/y`) as Float32Array, {atol: 1e-4, rtol: 1e-4, label: c.name, shape: c.out_shape});
  }
  t.log(`${cases.length} sequence_layers cases matched`);
});
