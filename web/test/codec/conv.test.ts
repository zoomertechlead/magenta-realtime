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
 * streamConv (src/codec/conv.ts) against the golden per-layer functions
 * (codec_golden.conv2d_causal / conv2d_transpose_causal, ported in
 * src/codec/debug.ts), streamed over several steps so that the ring buffers
 * wrap: plain convs, every transposed-conv stride/kernel of the codec,
 * f16 weights, split-K, channel split into groups, fused upsampled residual,
 * Cout = 2, and the int16 / iSTFT output kernels.
 */

import {f16ToF32, f32ToF16} from '../../src/bundle/f16.js';
import {writeTensor, type Tensor} from '../../src/gpu/buffers.js';
import {Plan} from '../../src/gpu/plan.js';
import {CounterSet, advanceCounters} from '../../src/kernels/state.js';
import {conv2dCausalRef, convTransposeCausalRef, eluRef} from '../../src/codec/debug.js';
import {ringElements, ringSlot, streamConv, streamConvMacs, type RingView, type TileConfig} from '../../src/codec/conv.js';
import {floatToInt16, floatToInt16Packed, istftSynthesis, overlapAddInterleaved} from '../../src/codec/istft.js';
import {assert, expectClose, expectEqual, randArray, runPlan, test, type TestContext} from '../../src/testing/index.js';

interface Case {
  G: number;
  T: number;
  F: number;
  Cin: number;
  Cout: number;
  kt: number;
  kf: number;
  st: number;
  sf: number;
  pf: number;
  elu: boolean;
  f16?: boolean;
  splitK?: number;
  /** Output channels per output group (channel split). Default Cout. */
  csplit?: number;
  /** Fused residual with this upsampling. */
  residual?: [number, number];
  /** Extra ring slots beyond the minimum. */
  extraSlots?: number;
  tile?: TileConfig;
  steps?: number;
  seed: number;
}

function toRing(v: RingView, data: Float32Array, step: number, ring: Float32Array): void {
  // data [G, T, F, C] for this step -> ring slots.
  const fc = v.freq * v.channels;
  for (let g = 0; g < v.groups; g++) {
    for (let t = 0; t < v.frames; t++) {
      const slot = ringSlot(v, step, t);
      ring.set(data.subarray((g * v.frames + t) * fc, (g * v.frames + t + 1) * fc), (g * v.slots + slot) * fc);
    }
  }
}

function fromRing(v: RingView, ring: Float32Array, step: number): Float32Array {
  const fc = v.freq * v.channels;
  const out = new Float32Array(v.groups * v.frames * fc);
  for (let g = 0; g < v.groups; g++) {
    for (let t = 0; t < v.frames; t++) {
      const slot = ringSlot(v, step, t);
      out.set(ring.subarray((g * v.slots + slot) * fc, (g * v.slots + slot + 1) * fc), (g * v.frames + t) * fc);
    }
  }
  return out;
}

async function runCase(t: TestContext, c: Case): Promise<void> {
  const gpu = t.gpu;
  const {G, T, F, Cin, Cout, kt, kf, st, sf, pf} = c;
  const H = Math.floor((kt - 1) / st);
  const To = T * st;
  const Fo = F * sf;
  const csplit = c.csplit ?? Cout;
  const steps = c.steps ?? 4;
  const extra = c.extraSlots ?? 0;
  let wF: Float32Array = randArray(kt * kf * Cin * Cout, c.seed, -1, 1).map((v) => v / Math.sqrt(kt * kf * Cin / (st * sf)));
  let w: Tensor;
  if (c.f16) {
    const h = f32ToF16(wF);
    wF = Float32Array.from(f16ToF32(h));
    w = t.tensor(h, [kt, kf, Cin, Cout], 'f16');
  } else {
    w = t.tensor(wF, [kt, kf, Cin, Cout]);
  }
  const bF = randArray(Cout, c.seed + 1, -0.5, 0.5);
  const bias = t.tensor(bF);
  const xv: Omit<RingView, 't'> = {groups: G, slots: H + T + extra, frames: T, freq: F, channels: Cin};
  const x: RingView = {...xv, t: t.zeros([ringElements(xv)])};
  const yv: Omit<RingView, 't'> = {groups: (G * Cout) / csplit, slots: To + extra, frames: To, freq: Fo, channels: csplit};
  const y: RingView = {...yv, t: t.zeros([ringElements(yv)])};
  let res: RingView | undefined;
  if (c.residual) {
    const rv: Omit<RingView, 't'> = {groups: G, slots: To / c.residual[0] + extra, frames: To / c.residual[0], freq: Fo / c.residual[1], channels: Cout};
    res = {...rv, t: t.zeros([ringElements(rv)])};
  }
  const counters = new CounterSet(gpu, ['step']);
  t.defer(() => counters.state.buffer.destroy());
  const step = counters.counter('step');
  const scratch = t.zeros([1 << 20]);
  const built = await streamConv(gpu, {
    label: 'test_conv', x, elu: c.elu, weight: w, bias, stride: [st, sf], padF: pf, y,
    residual: res && c.residual ? {src: res, upsample: c.residual} : undefined,
    counter: step, scratch, splitK: c.splitK, tile: c.tile,
  });
  if (c.splitK) assert(built.splitK === c.splitK, 'splitK honoured');
  const plan = new Plan('t').add(built.dispatches).add(await advanceCounters(gpu, [step]));

  const xRing = new Float32Array(ringElements(xv));
  const rRing = res ? new Float32Array(ringElements(res)) : null;
  let hist = new Float32Array(G * (kt - 1) * F * Cin);
  let carry = new Float32Array(G * (kt - st) * Fo * Cout);
  const isConv = st === 1 && sf === 1 && pf === (kf - 1) >> 1;
  for (let s = 0; s < steps; s++) {
    const xs = randArray(G * T * F * Cin, c.seed + 10 + s, -2, 2);
    toRing(x, xs, s, xRing);
    writeTensor(gpu, x.t, xRing);
    let rs: Float32Array | null = null;
    if (res && rRing) {
      rs = randArray(G * res.frames * res.freq * Cout, c.seed + 100 + s);
      toRing(res, rs, s, rRing);
      writeTensor(gpu, res.t, rRing);
    }
    await runPlan(gpu, plan);
    const xa = c.elu ? eluRef(xs) : xs;
    let ref: Float32Array;
    const shape = {G, T, F, Cin, Cout, kt, kf};
    if (isConv && s % 2 === 0) {
      const r = conv2dCausalRef(shape, xa, hist, wF, bF);
      ref = r.y;
      hist = r.hist;
      // keep the transposed-conv carry in sync too (both refs must agree)
      carry = convTransposeCausalRef({...shape, st, sf, pf}, xa, carry, wF, bF).carry;
    } else {
      const r = convTransposeCausalRef({...shape, st, sf, pf}, xa, carry, wF, bF);
      ref = r.y;
      carry = r.carry;
      if (isConv) hist = conv2dCausalRef(shape, xa, hist, wF, bF).hist;
    }
    if (rs && c.residual) {
      const [ut, uf] = c.residual;
      for (let g = 0; g < G; g++) for (let ot = 0; ot < To; ot++) for (let of = 0; of < Fo; of++) for (let co = 0; co < Cout; co++) {
        ref[((g * To + ot) * Fo + of) * Cout + co] += rs[((g * (To / ut) + Math.floor(ot / ut)) * (Fo / uf) + Math.floor(of / uf)) * Cout + co];
      }
    }
    // Undo the channel split: y groups (g * Cout/csplit + co/csplit).
    const got = fromRing(y, await t.readF32(y.t), s);
    const gotC = new Float32Array(G * To * Fo * Cout);
    const k = Cout / csplit;
    for (let gy = 0; gy < y.groups; gy++) {
      const g = Math.floor(gy / k);
      const cOff = (gy % k) * csplit;
      for (let ot = 0; ot < To; ot++) for (let of = 0; of < Fo; of++) for (let cc = 0; cc < csplit; cc++) {
        gotC[((g * To + ot) * Fo + of) * Cout + cOff + cc] = got[((gy * To + ot) * Fo + of) * csplit + cc];
      }
    }
    expectClose(gotC, ref, {atol: 2e-5, rtol: 2e-4, label: `step ${s}`, shape: [G, To, Fo, Cout]});
  }
  t.log(`G${G} T${T} F${F} ${Cin}->${Cout} k${kt}x${kf} s${st}x${sf} pf${pf}: splitK ${built.splitK}, ${built.dispatches.length} dispatches, ${streamConvMacs({x, weight: w, stride: [st, sf], padF: pf})} MAC`);
}

const cases: Array<[string, Case]> = [
  ['conv 3x3 (block conv)', {G: 2, T: 4, F: 10, Cin: 32, Cout: 64, kt: 3, kf: 3, st: 1, sf: 1, pf: 1, elu: true, seed: 1}],
  ['conv 3x3 T=1 history wraps (iru), split-K 4, extra slots', {G: 1, T: 1, F: 5, Cin: 128, Cout: 64, kt: 3, kf: 3, st: 1, sf: 1, pf: 1, elu: true, splitK: 4, extraSlots: 2, steps: 5, seed: 2}],
  ['convT k3x4 s1x2 f16 + residual', {G: 2, T: 4, F: 6, Cin: 16, Cout: 64, kt: 3, kf: 4, st: 1, sf: 2, pf: 2, elu: true, f16: true, residual: [1, 2], seed: 3}],
  ['convT k4x4 s2x2 split-K 2', {G: 2, T: 2, F: 5, Cin: 64, Cout: 128, kt: 4, kf: 4, st: 2, sf: 2, pf: 2, elu: true, splitK: 2, seed: 4}],
  ['convT k4x3 s2x1 channel split (block0)', {G: 1, T: 1, F: 5, Cin: 32, Cout: 128, kt: 4, kf: 3, st: 2, sf: 1, pf: 1, elu: true, csplit: 64, seed: 5}],
  ['convT k3x6 s1x3', {G: 2, T: 4, F: 7, Cin: 16, Cout: 64, kt: 3, kf: 6, st: 1, sf: 3, pf: 4, elu: true, seed: 6}],
  ['conv 7x7 Cout=2 (output conv) f16', {G: 2, T: 4, F: 20, Cin: 16, Cout: 2, kt: 7, kf: 7, st: 1, sf: 1, pf: 3, elu: true, f16: true, steps: 5, seed: 7}],
  ['conv 1x1 no ELU (shortcut)', {G: 2, T: 4, F: 9, Cin: 32, Cout: 64, kt: 1, kf: 1, st: 1, sf: 1, pf: 0, elu: false, seed: 8}],
  ['conv 3x3 residual upsampled 2x2 + channel split + split-K', {G: 1, T: 2, F: 5, Cin: 64, Cout: 128, kt: 3, kf: 3, st: 1, sf: 1, pf: 1, elu: true, residual: [2, 1], csplit: 64, splitK: 4, seed: 9}],
  ['conv 3x3 Cout=8 (small tile)', {G: 2, T: 4, F: 3, Cin: 16, Cout: 8, kt: 3, kf: 3, st: 1, sf: 1, pf: 1, elu: true, seed: 10}],
];
for (const [name, c] of cases) {
  test(`codec streamConv: ${name}`, (t) => runCase(t, c), {timeout: 120_000});
}

test('codec istft synthesis + overlap-add + int16 vs CPU over 3 steps (lookahead mask)', async (t) => {
  const gpu = t.gpu;
  const G = 2, T = 4, bins = 24, hop = 24, L = 48, LA = 6;
  const basisF = randArray(bins * 2 * L, 77, -0.1, 0.1);
  const basis = t.tensor(basisF, [bins, 2, L]);
  const spec = t.zeros([G, T, bins, 2]);
  const frames = t.zeros([G, T, L]);
  const tail = t.zeros([G, hop]);
  const audio = t.zeros([T * hop, G]);
  const i16 = t.zeros([(T * hop * G) / 2], 'u32');
  const counters = new CounterSet(gpu, ['step']);
  t.defer(() => counters.state.buffer.destroy());
  const step = counters.counter('step');
  const i16spec = {gain: 0.5, scale: 32767.5, offset: -0.5};
  const plan = new Plan('t').add(
    await istftSynthesis(gpu, {spec, basis, frames, groups: G, framesPerStep: T, lookahead: LA, counter: step}),
    await overlapAddInterleaved(gpu, {frames, tail, out: audio, groups: G, framesPerStep: T, hop}),
    await floatToInt16Packed(gpu, {x: audio, out: i16, spec: i16spec}),
    await advanceCounters(gpu, [step]),
  );
  let tailRef = new Float32Array(G * hop);
  for (let s = 0; s < 3; s++) {
    const sp = randArray(G * T * bins * 2, 80 + s, -30, 30);
    writeTensor(gpu, spec, sp);
    await runPlan(gpu, plan);
    const fr = new Float32Array(G * T * L);
    for (let v = 0; v < G * T; v++) {
      if (s * T + (v % T) < LA) continue;
      for (let n = 0; n < L; n++) {
        let a = 0;
        for (let r = 0; r < 2 * bins; r++) a += sp[v * 2 * bins + r] * basisF[r * L + n];
        fr[v * L + n] = a;
      }
    }
    expectClose(await t.readF32(frames), fr, {atol: 1e-5, rtol: 1e-5, label: `frames ${s}`});
    const au = new Float32Array(T * hop * G);
    const nt = new Float32Array(G * hop);
    for (let g = 0; g < G; g++) {
      for (let m = 0; m < T; m++) for (let j = 0; j < hop; j++) {
        const prev = m === 0 ? tailRef[g * hop + j] : fr[(g * T + m - 1) * L + hop + j];
        au[(m * hop + j) * G + g] = prev + fr[(g * T + m) * L + j];
      }
      for (let j = 0; j < hop; j++) nt[g * hop + j] = fr[(g * T + T - 1) * L + hop + j];
    }
    tailRef = nt;
    const gotAudio = await t.readF32(audio);
    expectClose(gotAudio, au, {atol: 1e-5, rtol: 1e-5, label: `audio ${s}`});
    expectClose(await t.readF32(tail), tailRef, {atol: 1e-5, rtol: 1e-5, label: `tail ${s}`});
    const got16 = new Int16Array((await t.readU32(i16)).buffer);
    expectEqual(got16, floatToInt16(gotAudio, i16spec), `int16 ${s}`);
  }
});

test('codec floatToInt16 CPU helper: clipping and half-to-even', () => {
  const spec = {gain: 0.5, scale: 32767.5, offset: -0.5};
  const x = new Float32Array([0, 1, -1, 2, -2, 3, -3, 1e-9, 2 / 32767.5]);
  const y = floatToInt16(x, spec);
  // 32767.5*0 - 0.5 = -0.5 -> -0 (half to even); gain 0.5: x=2 -> 32767; x=-2 -> -32768.
  expectEqual(y, [0, 16383, -16384, 32767, -32768, 32767, -32768, 0, 0], 'int16');
});
