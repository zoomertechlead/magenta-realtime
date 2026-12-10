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
 * THE PATTERN TO COPY: a toy streaming transformer step built entirely from
 * pre-built pipelines and bind groups, replayed with one submit and one
 * readback per step, checked against a CPU reference.
 *
 * It mirrors the structure of the mrt2 temporal/depth decoders at toy size:
 *  - input = embed(previous sampled token) * sqrt(d)  (+ a per-step
 *    conditioning token written by the CPU, like encoder input)
 *  - 2 layers, primer_hybrid RMSNorm (pre + post norms), self-attention over
 *    a KV ring of capacity 5 (4 past + current) with an attention sink and
 *    per-dim query scale, GELU FFN with biases
 *  - final LayerNorm, logits, on-GPU sampling (Gumbel-max, counter RNG)
 *    whose token feeds the next step's embedding without a CPU round trip
 *  - K/V projections write straight into the ring slot (matvec yRing);
 *    step counter advanced by the plan itself
 *  - layer 0 uses f32 'io' weights (as exported from JAX), layer 1 uses f16
 *    'oi' weights: kernel variants are a build-time choice, wiring is equal.
 * It runs 17 steps (> 3x the ring capacity) so the ring wraps several times.
 */

import {f16ToF32, f32ToF16} from '../../src/bundle/f16.js';
import {transpose2d} from '../../src/bundle/bundle.js';
import {BufferRegistry, writeTensor, type Tensor} from '../../src/gpu/buffers.js';
import {Plan} from '../../src/gpu/plan.js';
import {regionOf} from '../../src/gpu/readback.js';
import {StepRunner} from '../../src/gpu/runner.js';
import {attention, perDimScale} from '../../src/kernels/attention.js';
import {embed} from '../../src/kernels/embed.js';
import {matvec} from '../../src/kernels/matvec.js';
import {norm, normResidual} from '../../src/kernels/norm.js';
import {createSamplingParams, sample} from '../../src/kernels/sample.js';
import {CounterSet, advanceCounters} from '../../src/kernels/state.js';
import {
  assert,
  attentionRef,
  expectClose,
  layerNormRef,
  matvecRef,
  randArray,
  rmsNormRef,
  sampleRef,
  test,
} from '../../src/testing/index.js';

const D = 64; // model dim
const H = 4; // heads
const DH = 16; // head dim
const F = 128; // FFN hidden
const V = 50; // vocab
const NC = 7; // conditioning vocab
const CAP = 5; // ring capacity = max_past_horizon (4) + 1
const LAYERS = 2;
const STEPS = 17;
const TEMP = 0.8;
const SEED = 42;

interface LayerW {
  wq: Float32Array; // logical [D][D] as y = x @ W  ('io' layout)
  wk: Float32Array;
  wv: Float32Array;
  wo: Float32Array;
  w1: Float32Array; // [D][F]
  b1: Float32Array;
  w2: Float32Array; // [F][D]
  b2: Float32Array;
  pds: Float32Array; // per_dim_scale param [DH]
  sinkK: Float32Array; // [H*DH]
  sinkV: Float32Array;
  preAttn: Float32Array;
  postAttn: Float32Array;
  preFfn: Float32Array;
  postFfn: Float32Array;
}

function makeWeights() {
  let seed = 1000;
  const r = (n: number, s = 0.3) => randArray(n, seed++, -s, s);
  const one = (n: number) => randArray(n, seed++, 0.8, 1.2);
  const layers: LayerW[] = [];
  for (let l = 0; l < LAYERS; l++) {
    layers.push({
      wq: r(D * D), wk: r(D * D), wv: r(D * D), wo: r(D * D),
      w1: r(D * F), b1: r(F, 0.1), w2: r(F * D), b2: r(D, 0.1),
      pds: r(DH, 0.5), sinkK: r(H * DH, 1), sinkV: r(H * DH, 1),
      preAttn: one(D), postAttn: one(D), preFfn: one(D), postFfn: one(D),
    });
  }
  return {
    layers,
    emb: r(V * D, 0.2),
    cond: r(NC * D, 0.5),
    lnScale: one(D),
    lnBias: r(D, 0.1),
    wout: r(D * V, 0.5), // [D][V]
    bout: r(V, 0.1),
  };
}
type Weights = ReturnType<typeof makeWeights>;

/** Rounds a layer's matrices through f16 (what the GPU sees for layer 1). */
function roundF16(w: LayerW): LayerW {
  const q = (a: Float32Array) => f16ToF32(f32ToF16(a));
  return {...w, wq: q(w.wq), wk: q(w.wk), wv: q(w.wv), wo: q(w.wo), w1: q(w.w1), w2: q(w.w2)};
}

/** CPU reference with its own KV ring; follows the GPU's sampled tokens. */
class CpuModel {
  private readonly kRing: Float32Array[][] = [];
  private readonly vRing: Float32Array[][] = [];
  step = 0;
  constructor(private readonly w: Weights) {
    for (let l = 0; l < LAYERS; l++) {
      this.kRing.push([]);
      this.vRing.push([]);
    }
  }
  /** Returns logits for this step given the previous token and condition. */
  forward(prevToken: number, cond: number): Float32Array {
    const w = this.w;
    const h = new Float32Array(D);
    for (let d = 0; d < D; d++) h[d] = w.emb[prevToken * D + d] * Math.sqrt(D) + w.cond[cond * D + d];
    for (let l = 0; l < LAYERS; l++) {
      const L = l === 1 ? roundF16(w.layers[l]) : w.layers[l];
      const pre = rmsNormRef(h, D, L.preAttn);
      const q = matvecRef(L.wq, 'io', D, D, pre);
      const k = matvecRef(L.wk, 'io', D, D, pre);
      const v = matvecRef(L.wv, 'io', D, D, pre);
      const slot = this.step % CAP;
      this.kRing[l][slot] = k;
      this.vRing[l][slot] = v;
      const n = Math.min(this.step + 1, CAP);
      const a = attentionRef({
        q, keys: this.kRing[l].slice(0, n), values: this.vRing[l].slice(0, n), H, D: DH,
        qScale: perDimScale(L.pds), sinkK: L.sinkK, sinkV: L.sinkV,
      });
      const o = matvecRef(L.wo, 'io', D, D, a);
      const po = rmsNormRef(o, D, L.postAttn);
      for (let d = 0; d < D; d++) h[d] += po[d];
      const pf = rmsNormRef(h, D, L.preFfn);
      const f1 = matvecRef(L.w1, 'io', F, D, pf, 1, L.b1, 'gelu');
      const f2 = matvecRef(L.w2, 'io', D, F, f1, 1, L.b2);
      const pf2 = rmsNormRef(f2, D, L.postFfn);
      for (let d = 0; d < D; d++) h[d] += pf2[d];
    }
    const fin = layerNormRef(h, D, w.lnScale, w.lnBias);
    this.step++;
    return matvecRef(w.wout, 'io', V, D, fin, 1, w.bout);
  }
}

test('demo: toy 2-layer streaming transformer, one submit + one readback per step, matches CPU', async (t) => {
  const gpu = t.gpu;
  const w = makeWeights();

  // ---- weights (normally: bundle.upload(); here built from arrays) ----
  const reg = new BufferRegistry(gpu, 'toy/');
  t.defer(() => reg.destroy());
  const wt = (name: string, data: Float32Array, shape: number[]) => reg.alloc(name, shape, 'f32', data);
  const wt16 = (name: string, data: Float32Array, shape: number[]) => reg.alloc(name, shape, 'f16', f32ToF16(data));

  // ---- activations and state (allocated once) ----
  const h = reg.alloc('h', [D]);
  const pre = reg.alloc('pre', [D]);
  const q = reg.alloc('q', [D]);
  const attnOut = reg.alloc('attn', [D]);
  const o = reg.alloc('o', [D]);
  const f1 = reg.alloc('f1', [F]);
  const f2 = reg.alloc('f2', [D]);
  const logits = reg.alloc('logits', [V]);
  const tokens = reg.alloc('tokens', [4], 'u32'); // [0]: sampled token (fed back)
  const condIn = reg.alloc('cond_in', [4], 'u32'); // per-step CPU input
  const counters = new CounterSet(gpu, ['step']);
  t.defer(() => counters.state.buffer.destroy());
  const step = counters.counter('step');
  const sampling = createSamplingParams(gpu, {temperature: TEMP, topK: 0, seed: SEED});
  t.defer(() => sampling.buffer.destroy());

  // ---- build the plan once ----
  const plan = new Plan('toy_step');
  plan.segment('embed').add(
    await embed(gpu, {label: 'embed_prev', table: wt('emb', w.emb, [V, D]), ids: tokens, out: h, scale: Math.sqrt(D)}),
    await embed(gpu, {label: 'embed_cond', table: wt('cond', w.cond, [NC, D]), ids: condIn, out: h, accumulate: true}),
    await norm(gpu, {x: h, out: pre, dim: D, norm: {kind: 'rms', scale: wt('l0/pre_attn', w.layers[0].preAttn, [D])}}),
  );
  for (let l = 0; l < LAYERS; l++) {
    const L = w.layers[l];
    const f16 = l === 1;
    // Layer 0: JAX-layout f32 ('io'). Layer 1: transposed f16 ('oi').
    const mat = (name: string, data: Float32Array, rows: number, cols: number) =>
      f16 ? wt16(name, transpose2d(data, rows, cols), [cols, rows]) : wt(name, data, [rows, cols]);
    const layout = f16 ? 'oi' : 'io';
    const kRing = reg.alloc(`l${l}/k_ring`, [CAP, D]);
    const vRing = reg.alloc(`l${l}/v_ring`, [CAP, D]);
    const ring = {counter: step, capacity: CAP, slotStride: D};
    const nextPre: Tensor = l + 1 < LAYERS ? wt(`l${l + 1}/pre_attn`, w.layers[l + 1].preAttn, [D]) : wt('final_ln/scale', w.lnScale, [D]);
    plan.segment(`layer${l}/attn`).add(
      await matvec(gpu, {label: `l${l}/q`, weight: mat(`l${l}/wq`, L.wq, D, D), layout, x: pre, y: q}),
      await matvec(gpu, {label: `l${l}/k`, weight: mat(`l${l}/wk`, L.wk, D, D), layout, x: pre, y: kRing, yRing: ring}),
      await matvec(gpu, {label: `l${l}/v`, weight: mat(`l${l}/wv`, L.wv, D, D), layout, x: pre, y: vRing, yRing: ring}),
      await attention(gpu, {
        label: `l${l}/attn`, q, k: kRing, v: vRing, out: attnOut, numHeads: H, headDim: DH, capacity: CAP,
        counter: step, validAdd: 1, // n = min(step + 1, CAP): the current K/V is already in the ring
        qScale: wt(`l${l}/qscale`, perDimScale(L.pds), [DH]),
        sink: {k: wt(`l${l}/sink_k`, L.sinkK, [H * DH]), v: wt(`l${l}/sink_v`, L.sinkV, [H * DH])},
      }),
      await matvec(gpu, {label: `l${l}/o`, weight: mat(`l${l}/wo`, L.wo, D, D), layout, x: attnOut, y: o}),
      await normResidual(gpu, {
        label: `l${l}/post_attn+pre_ffn`, x: o, residual: h, out: pre, dim: D,
        norm: {kind: 'rms', scale: wt(`l${l}/post_attn`, L.postAttn, [D])},
        norm2: {kind: 'rms', scale: wt(`l${l}/pre_ffn`, L.preFfn, [D])},
      }),
    );
    plan.segment(`layer${l}/ffn`).add(
      await matvec(gpu, {label: `l${l}/ffn1`, weight: mat(`l${l}/w1`, L.w1, D, F), layout, x: pre, y: f1, bias: wt(`l${l}/b1`, L.b1, [F]), activation: 'gelu'}),
      await matvec(gpu, {label: `l${l}/ffn2`, weight: mat(`l${l}/w2`, L.w2, F, D), layout, x: f1, y: f2, bias: wt(`l${l}/b2`, L.b2, [D])}),
      await normResidual(gpu, {
        label: `l${l}/post_ffn+next_pre`, x: f2, residual: h, out: pre, dim: D,
        norm: {kind: 'rms', scale: wt(`l${l}/post_ffn`, L.postFfn, [D])},
        norm2: l + 1 < LAYERS ? {kind: 'rms', scale: nextPre} : {kind: 'layer', scale: nextPre, bias: wt('final_ln/bias', w.lnBias, [D])},
      }),
    );
  }
  plan.segment('head').add(
    await matvec(gpu, {label: 'logits', weight: wt('wout', w.wout, [D, V]), layout: 'io', x: pre, y: logits, bias: wt('bout', w.bout, [V])}),
    await sample(gpu, {label: 'sample', logits, params: sampling, counter: step, tokens, outIndex: 0}),
    await advanceCounters(gpu, [step]),
  );
  t.log(`plan: ${plan.dispatchCount} dispatches in segments ${plan.segmentLabels.join(', ')}`);

  // ---- run: one submit + one readback (token + logits) per step ----
  const runner = new StepRunner(gpu, {plan, readback: [regionOf(tokens, 1), regionOf(logits)], params: [sampling]});
  t.defer(() => runner.destroy());
  counters.reset();
  const cpu = new CpuModel(w);
  let prev = 0; // tokens[] starts zeroed: token 0 acts as SOS
  const conds = Array.from({length: STEPS}, (_, i) => (i * 3) % NC);
  const condData = new Uint32Array(4);
  const seenTokens: number[] = [];
  for (let s = 0; s < STEPS; s++) {
    const pending = await runner.submit(() => {
      condData[0] = conds[s];
      writeTensor(gpu, condIn, condData);
    });
    const out = (await pending.read())!;
    const tok = out.u32(0)[0];
    const gpuLogits = Float32Array.from(out.f32(1));
    out.release();

    const refLogits = cpu.forward(prev, conds[s]);
    expectClose(gpuLogits, refLogits, {atol: 2e-4, rtol: 1e-3, label: `step ${s} logits`});
    const ref = sampleRef({logits: gpuLogits, temperature: TEMP, topK: 0, seed: SEED, step: s, salt: 0});
    assert(
      tok === ref.index || Math.abs(ref.scores[tok] - ref.scores[ref.index]) < 1e-4,
      `step ${s}: GPU sampled ${tok}, reference ${ref.index}`,
    );
    seenTokens.push(tok);
    prev = tok; // the CPU follows the GPU's token (the GPU fed it back itself)
  }
  t.log(`tokens: ${seenTokens.join(' ')}`);
  assert(new Set(seenTokens).size > 1, 'sampling produced varied tokens');
});
