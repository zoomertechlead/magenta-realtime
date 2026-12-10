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
 * Unit tests of the fused Depthformer kernels (src/depthformer/kernels.ts)
 * against CPU references on random data: every weight format (f32, f16, q8
 * per-group and per-row), prologue mode and norm kind, output segments with
 * GPU-side ring slots, stacked matrices, the unchanged-input gate, several
 * launch shapes; the fused sampler against `sample()`; the encoder's change
 * detection; the adapted-table precompute.
 */

import {f16ToF32, f32ToF16} from '../../src/bundle/f16.js';
import type {Tensor} from '../../src/gpu/buffers.js';
import {Plan} from '../../src/gpu/plan.js';
import {CounterSet} from '../../src/kernels/state.js';
import {createSamplingParams, sample} from '../../src/kernels/sample.js';
import {
  adaptTable,
  encoderStep,
  fusedMatvec,
  inputStep,
  sampleLevel,
  type MatWeight,
  type MatvecTune,
  type WeightKind,
} from '../../src/depthformer/kernels.js';
import {assert, expectClose, expectEqual, randArray, randInts, runPlan, test, type TestContext} from '../../src/testing/index.js';

/** Random weights [M, N, K] in `kind`; returns the GPU weight and the exact f32 values it holds. */
function makeWeight(t: TestContext, kind: WeightKind, M: number, N: number, K: number, seed: number, group = 64): {w: MatWeight; ref: Float32Array} {
  const raw = randArray(M * N * K, seed, -0.5, 0.5);
  // A few outliers, as in real weights.
  for (let i = 0; i < raw.length; i += 997) raw[i] *= 6;
  if (kind === 'f32') return {w: {kind, data: t.tensor(raw), N, K, M, label: 'w'}, ref: raw};
  if (kind === 'f16') {
    const h = f32ToF16(raw);
    return {w: {kind, data: t.tensor(h, [M * N * K], 'f16'), N, K, M, label: 'w'}, ref: f16ToF32(h)};
  }
  const G = group;
  const q = new Int8Array(M * N * K);
  const s = new Float32Array((M * N * K) / G);
  const ref = new Float32Array(M * N * K);
  for (let g = 0; g < s.length; g++) {
    let amax = 0;
    for (let i = 0; i < G; i++) amax = Math.max(amax, Math.abs(raw[g * G + i]));
    s[g] = Math.fround(amax > 0 ? amax / 127 : 1);
    for (let i = 0; i < G; i++) {
      const v = Math.max(-127, Math.min(127, Math.round(raw[g * G + i] / s[g])));
      q[g * G + i] = v;
      ref[g * G + i] = Math.fround(v * s[g]);
    }
  }
  const words = new Uint32Array(q.buffer);
  return {w: {kind, data: t.tensor(words, [M * N * (K / 4)], 'u32'), scales: t.tensor(s), group: G, N, K, M, label: 'w'}, ref};
}

function rmsRef(x: Float64Array, s: Float32Array, eps: number): Float64Array {
  let ss = 0;
  for (const v of x) ss += v * v;
  const inv = 1 / Math.sqrt(ss / x.length + eps);
  return x.map((v, i) => v * inv * s[i]);
}

function layerRef(x: Float64Array, s: Float32Array, b: Float32Array, eps: number): Float64Array {
  const mu = x.reduce((a, v) => a + v, 0) / x.length;
  const varr = x.reduce((a, v) => a + (v - mu) * (v - mu), 0) / x.length;
  const inv = 1 / Math.sqrt(varr + eps);
  return x.map((v, i) => (v - mu) * inv * s[i] + b[i]);
}

const gelu = (x: number) => 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));

interface Case {
  kind: WeightKind;
  mode: 'x' | 'norm' | 'res';
  n1?: 'rms' | 'none';
  n2?: 'rms' | 'layer' | 'none';
  tune?: MatvecTune;
  M?: number;
  group?: number;
  K?: number;
  rowStart?: number;
}

async function runCase(t: TestContext, c: Case, seed: number): Promise<string> {
  const K = c.K ?? 256;
  const Nfull = 200;
  const rowStart = c.rowStart ?? 0;
  const N = Nfull - rowStart - 8; // a row range when rowStart > 0
  const M = c.M ?? 1;
  const {w, ref} = makeWeight(t, c.kind, M, Nfull, K, seed, c.group ?? (c.kind === 'q8' ? 64 : undefined));
  const x = randArray(K, seed + 1, -2, 2);
  const r = randArray(K, seed + 2, -3, 3);
  const s1 = randArray(K, seed + 3, 0.5, 1.5);
  const s2 = randArray(K, seed + 4, 0.5, 1.5);
  const b2 = randArray(K, seed + 5, -0.2, 0.2);
  const bias = randArray(M * Nfull, seed + 6, -0.3, 0.3);
  // Packed vectors: s1 | s2 | b2 | bias.
  const vec = new Float32Array(3 * K + M * Nfull + 4);
  vec.set(s1, 0);
  vec.set(s2, K);
  vec.set(b2, 2 * K);
  vec.set(bias, 3 * K);
  const vecT = t.tensor(vec);
  const xT = t.tensor(x);
  const rT = t.tensor(r);
  const rOut = t.zeros([K]);
  // Output: 3 segments in one buffer; segments 1, 2 are rings of capacity 5.
  const seg1 = Math.floor(N / 3);
  const seg2 = Math.floor((2 * N) / 3);
  const cap = 5;
  const w1 = seg2 - seg1;
  const w2 = N - seg2;
  const perMat = 16 + seg1 + cap * w1 + cap * w2;
  const yBuf = t.zeros([M * perMat]);
  const view = (start: number, n: number): Tensor => ({...yBuf, byteOffset: start * 4, shape: [n]});
  const counters = new CounterSet(t.gpu, ['frame']);
  t.defer(() => counters.state.buffer.destroy());
  const frame = 7;
  counters.reset({frame});
  const eps = 1e-6;
  const n1 = c.n1 ?? 'rms';
  const n2 = c.n2 ?? 'rms';
  const info = await fusedMatvec(t.gpu, {
    label: 'test/fmv', w, rowStart, rows: N, mode: c.mode, x: xT, vec: vecT,
    r: c.mode === 'res' ? rT : undefined, rOut: c.mode === 'res' ? rOut : undefined,
    norm1: c.mode === 'res' ? (n1 === 'rms' ? {kind: 'rms', scale: 0, eps} : {kind: 'none'}) : undefined,
    norm2: c.mode === 'x' ? undefined : n2 === 'none' ? {kind: 'none'} : {kind: n2, scale: K, bias: 2 * K, eps},
    bias: 3 * K, biasMatStride: Nfull, activation: 'gelu',
    segments: [{start: 0, y: view(16, seg1)}, {start: seg1, y: view(16 + seg1, cap * w1), ring: true}, {start: seg2, y: view(16 + seg1 + cap * w1, cap * w2), ring: true}],
    outMatStride: perMat, ring: {counter: counters.counter('frame'), capacity: cap, slotStride: Math.max(w1, w2) <= 0 ? 1 : w1, pos: 1},
    tune: c.tune,
  });
  await runPlan(t.gpu, new Plan().add(info.dispatch));
  // ---- CPU reference ----
  let xin: Float64Array<ArrayBufferLike> = Float64Array.from(x);
  let rNew: Float64Array<ArrayBufferLike> | null = null;
  if (c.mode === 'norm') xin = n2 === 'layer' ? layerRef(xin, s2, b2, eps) : rmsRef(xin, s2, eps);
  if (c.mode === 'res') {
    const a = n1 === 'rms' ? rmsRef(Float64Array.from(x), s1, eps) : Float64Array.from(x);
    rNew = a.map((v, i) => r[i] + v);
    xin = n2 === 'layer' ? layerRef(rNew, s2, b2, eps) : n2 === 'rms' ? rmsRef(rNew, s2, eps) : rNew.slice();
  }
  const got = await t.readF32(yBuf);
  const exp = new Float32Array(got.length);
  const slot = (frame + 1) % cap;
  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      let s = 0;
      const row = rowStart + n;
      for (let k = 0; k < K; k++) s += ref[(m * Nfull + row) * K + k] * xin[k];
      const v = gelu(s + bias[m * Nfull + row]);
      let idx: number;
      if (n < seg1) idx = 16 + n;
      else if (n < seg2) idx = 16 + seg1 + slot * w1 + (n - seg1);
      else idx = 16 + seg1 + cap * w1 + slot * w1 + (n - seg2);
      exp[m * perMat + idx] = v;
    }
  }
  const label = `${c.kind}/${c.mode}/${n1}/${n2}/M${M}/tpr${c.tune?.tpr ?? 'def'}/wg${c.tune?.wg ?? 256}/g${c.group ?? '-'}/rs${rowStart}`;
  expectClose(got, exp, {atol: 2e-4, rtol: 2e-4, label});
  if (rNew) expectClose(await t.readF32(rOut), Float32Array.from(rNew), {atol: 1e-5, rtol: 1e-5, label: `${label} rOut`});
  return `${label}: ok (${info.workgroups} wg, ${info.barriers} barriers)`;
}

test('depthformer kernels: fusedMatvec matches CPU for every weight format, prologue, launch shape', async (t) => {
  const cases: Case[] = [];
  for (const kind of ['f32', 'f16', 'q8'] as const) {
    cases.push({kind, mode: 'x'});
    cases.push({kind, mode: 'norm', n2: 'rms'});
    cases.push({kind, mode: 'norm', n2: 'layer'});
    cases.push({kind, mode: 'res', n1: 'rms', n2: 'rms'});
    cases.push({kind, mode: 'res', n1: 'rms', n2: 'layer'});
    cases.push({kind, mode: 'res', n1: 'rms', n2: 'none'});
    cases.push({kind, mode: 'x', M: 3, tune: {tpr: 4, wg: 64}});
    cases.push({kind, mode: 'res', tune: {tpr: 1, wg: 128}, rowStart: 4});
    cases.push({kind, mode: 'x', tune: {tpr: 64, wg: 256}, K: 1024});
  }
  cases.push({kind: 'q8', mode: 'norm', group: 256}); // per-row scale (G = K)
  cases.push({kind: 'q8', mode: 'x', group: 16, tune: {tpr: 2, wg: 64}});
  const lines: string[] = [];
  let seed = 100;
  for (const c of cases) lines.push(await runCase(t, c, (seed += 10)));
  t.log(lines.join('\n'));
}, {timeout: 300_000});

test('depthformer kernels: fusedMatvec gate copies the previous ring slot when the flag is 0', async (t) => {
  const K = 64;
  const N = 24;
  const M = 2;
  const cap = 4;
  const {w} = makeWeight(t, 'f32', M, N, K, 5);
  const x = t.tensor(randArray(K, 6));
  const counters = new CounterSet(t.gpu, ['frame', 'flag']);
  t.defer(() => counters.state.buffer.destroy());
  const per = cap * N;
  const y = t.zeros([M * per]);
  const info = await fusedMatvec(t.gpu, {
    label: 'test/gate', w, mode: 'x', x, segments: [{start: 0, y: {...y, shape: [per]}, ring: true}], outMatStride: per,
    ring: {counter: counters.counter('frame'), capacity: cap, slotStride: N}, gate: counters.counter('flag'),
  });
  // frame 2, flag 1: computes slot 2.
  counters.reset({frame: 2, flag: 1});
  await runPlan(t.gpu, new Plan().add(info.dispatch));
  const a = await t.readF32(y);
  // frame 3, flag 0: slot 3 := slot 2.
  counters.reset({frame: 3, flag: 0});
  await runPlan(t.gpu, new Plan().add(info.dispatch));
  const b = await t.readF32(y);
  for (let m = 0; m < M; m++) {
    const s2 = a.subarray(m * per + 2 * N, m * per + 3 * N);
    expectEqual(b.subarray(m * per + 3 * N, m * per + 4 * N), s2, `mat ${m} slot 3 copied from slot 2`);
    assert(s2.some((v) => v !== 0), 'computed slot is non-zero');
    expectEqual(b.subarray(m * per, m * per + 2 * N), new Float32Array(2 * N), `mat ${m} other slots untouched`);
  }
}, {timeout: 60_000});

test('depthformer kernels: sampleLevel (precomputed noise) draws exactly what sample() draws; gather + counter advance', async (t) => {
  const L = 4;
  const CB = 1024;
  const counters = new CounterSet(t.gpu, ['frame']);
  t.defer(() => counters.state.buffer.destroy());
  const frame = counters.counter('frame');
  const settings = [
    {temperature: 1.3, topK: 40},
    {temperature: 1.0, topK: 1024},
    {temperature: 0.7, topK: 3},
    {temperature: 0, topK: 40},
    {temperature: 1.3, topK: 1},
  ];
  const table = randArray(5000 * 8, 77);
  const tableT = t.tensor(table, [5000, 8]);
  const embedT = t.tensor(randArray(5000 * 16, 78), [5000, 16]);
  for (const [si, s] of settings.entries()) {
    const sp = createSamplingParams(t.gpu, {...s, seed: 1234 + si});
    sp.flush();
    t.defer(() => sp.buffer.destroy());
    const raw = randArray(L * CB, 900 + si, -40, 40);
    // Ties and duplicates around the top.
    for (let i = 0; i < L * CB; i += 37) raw[i] = 25;
    const la = t.tensor(raw);
    const lb = t.tensor(raw);
    const noise = t.zeros([L * CB]);
    const tokA = t.zeros([L], 'u32');
    const tokB = t.zeros([L], 'u32');
    const idxA = t.zeros([L], 'u32');
    const idxB = t.zeros([L], 'u32');
    const forced = t.tensor(new Int32Array([-1, -1, 7 + 2 * CB, -1]), [L], 'i32');
    const y = t.zeros([8]);
    const h = t.zeros([16]);
    counters.reset({frame: 5});
    const plan = new Plan();
    plan.add(await inputStep(t.gpu, {label: 'in', table: embedT, tokens: t.tensor(new Uint32Array([1, 2, 3, 4])), h, frame, noise, sampling: sp, levels: L, count: CB}));
    for (let k = 0; k < L; k++) {
      const start = 6 + k * CB;
      plan.add(await sample(t.gpu, {
        label: `ref${k}`, logits: {...lb, byteOffset: k * CB * 4, shape: [CB]}, logitsAreRange: true, start, count: CB, softCap: 30,
        writeBack: true, params: sp, counter: frame, salt: k, tokens: tokB, outIndex: k, forced, indexOut: idxB,
      }));
      plan.add((await sampleLevel(t.gpu, {
        label: `fused${k}`, logits: {...la, byteOffset: k * CB * 4, shape: [CB]}, start, softCap: 30, params: sp,
        noise: {...noise, byteOffset: k * CB * 4, shape: [CB]}, tokens: tokA, outIndex: k, forced, indexOut: idxA,
        next: k === 1 ? {table: tableT, y} : undefined, advance: k === L - 1 ? frame : undefined,
      })).dispatch);
    }
    await runPlan(t.gpu, plan);
    const ta = await t.readU32(tokA);
    expectEqual(ta, await t.readU32(tokB), `setting ${si} tokens`);
    expectEqual(await t.readU32(idxA), await t.readU32(idxB), `setting ${si} indices`);
    expectEqual(await t.readF32(la), await t.readF32(lb), `setting ${si} soft-capped logits`);
    expectEqual(await t.readF32(y), table.subarray(ta[1] * 8, ta[1] * 8 + 8), `setting ${si} gathered row`);
    expectEqual(await t.readU32(counters.state), new Uint32Array([6, 0, 0, 0]), 'frame advanced once');
    assert(ta[2] === 7 + 2 * CB, 'forced token');
  }
}, {timeout: 120_000});

test('depthformer kernels: encoderStep detects conditioning changes; adaptTable matches CPU', async (t) => {
  const nStyle = 3;
  const nCond = 5;
  const D = 256;
  const st = randArray(3 * 10 * D, 1);
  const ct = randArray(40 * D, 2);
  const rowBase = new Uint32Array([0, 8, 16, 24, 32]);
  const vec = new Float32Array(2 * D);
  vec.set(randArray(D, 3, 0.5, 1.5), 0);
  vec.set(randArray(D, 4, -0.1, 0.1), D);
  const counters = new CounterSet(t.gpu, ['frame', 'changed']);
  t.defer(() => counters.state.buffer.destroy());
  const cond = t.tensor(new Int32Array([1, 2, 3, 4, 5, 6, 7, 0]), [nStyle + nCond], 'i32');
  const flags = t.tensor(new Uint32Array(nStyle + nCond).fill(0xffffffff));
  const enc = t.zeros([D]);
  const d = await encoderStep(t.gpu, {
    label: 'enc', cond, flags, changed: counters.counter('changed'), styleTable: t.tensor(st, [30, D]), condTable: t.tensor(ct, [40, D]),
    rowBase: t.tensor(rowBase), vec: t.tensor(vec), lnScale: 0, lnBias: D, eps: 1e-6, enc, frame: counters.counter('frame'),
    nStyle, styleRowsPerChannel: 10,
  });
  const flagAfter = async (frameNo: number) => {
    counters.reset({frame: frameNo});
    await runPlan(t.gpu, new Plan().add(d));
    return (await t.readU32(counters.state))[1];
  };
  assert((await flagAfter(0)) === 1, 'frame 0 always computes');
  const ids = [1, 2, 3, 4, 5, 6, 7, 0];
  const e = new Float64Array(D);
  for (let j = 0; j < D; j++) {
    let s = 0;
    for (let c = 0; c < nStyle; c++) s += st[(c * 10 + ids[c]) * D + j];
    let o2 = 0;
    for (let c = 0; c < nCond; c++) o2 += ct[(rowBase[c] + ids[nStyle + c]) * D + j];
    e[j] = 0.5 * (s + o2 / nCond);
  }
  const want = layerRef(e, vec.subarray(0, D), vec.subarray(D), 1e-6);
  expectClose(await t.readF32(enc), Float32Array.from(want), {atol: 2e-5, rtol: 1e-5, label: 'enc'});
  assert((await flagAfter(1)) === 0, 'unchanged conditioning -> 0');
  t.gpu.queue.writeBuffer(cond.buffer, 4 * 4, new Int32Array([3]));
  assert((await flagAfter(2)) === 1, 'changed conditioning -> 1');
  assert((await flagAfter(3)) === 0, 'unchanged again -> 0');

  // adaptTable: out[v] = A @ E[v] for every format.
  for (const kind of ['f32', 'f16', 'q8'] as const) {
    const N = 96;
    const K = 512;
    const V = 37;
    const {w, ref} = makeWeight(t, kind, 1, N, K, 50);
    const E = randArray(V * K, 51);
    const out = t.zeros([V, N]);
    await runPlan(t.gpu, new Plan().add(await adaptTable(t.gpu, {label: 'at', w, table: t.tensor(E, [V, K]), out, row0: 0, rows: V})));
    const exp = new Float32Array(V * N);
    for (let v = 0; v < V; v++) for (let n = 0; n < N; n++) {
      let s = 0;
      for (let k = 0; k < K; k++) s += ref[n * K + k] * E[v * K + k];
      exp[v * N + n] = s;
    }
    expectClose(await t.readF32(out), exp, {atol: 1e-4, rtol: 1e-4, label: `adaptTable ${kind}`});
  }
  void randInts;
}, {timeout: 120_000});
