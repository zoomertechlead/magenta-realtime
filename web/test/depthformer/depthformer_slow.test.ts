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
 * Long Depthformer runs (`npm test -- --slow depthformer`); each is minutes
 * on the SwiftShader software adapter:
 *  - depthformer_long teacher-forced, 64 frames (ring wraparound past the
 *    41-frame horizon, conditioning changes at frames 24 and 44);
 *  - free-running hash-sampled and greedy runs vs the golden token sequences;
 *  - the f16 bundle through the same code, drift vs the f32 golden;
 *  - the per-frame profile.
 */

import {GpuProfiler} from '../../src/gpu/timing.js';
import {StepRunner} from '../../src/gpu/runner.js';
import {regionOf} from '../../src/gpu/readback.js';
import {assert, expectClose, expectEqual, loadTestBundle, sampleRef, test, type TestContext} from '../../src/testing/index.js';
import {TOL, argmaxAgreement, getDepthformer, maxAbsDiff, resetEngine, runFrames, type WeightsKind} from './common.js';

const FRAMES = 64;

async function teacherForcedLong(t: TestContext, kind: WeightsKind, frames: number) {
  const tb = await loadTestBundle('depthformer_long');
  const df = await getDepthformer(t, kind);
  resetEngine(df);
  const m = await tb.readTensors(['cond', 'forced', 'enc', 'temporal_out', 'logits']);
  const cond = m.get('cond') as Int32Array;
  const forced = m.get('forced') as Int32Array;
  const enc = m.get('enc') as Float32Array;
  const tout = m.get('temporal_out') as Float32Array;
  const logits = m.get('logits') as Float32Array;
  const nc = tb.info('cond').shape[1];
  const NL = df.meta.target.num_levels;
  const CB = df.meta.target.codebook_size;
  const per: Array<{f: number; enc: number; tmp: number; lg: number; agree: number}> = [];
  let uploads = 0;
  const ms = await runFrames(t, df, frames, (f) => {
    if (df.setConditioning(cond.subarray(f * nc, (f + 1) * nc))) uploads++;
    df.setForced(forced.subarray(f * NL, (f + 1) * NL));
  }, (f, out) => {
    const ge = enc.subarray(f * 256, (f + 1) * 256);
    const gt = tout.subarray(f * 1024, (f + 1) * 1024);
    const gl = logits.subarray(f * NL * CB, (f + 1) * NL * CB);
    per.push({f, enc: maxAbsDiff(out.enc, ge), tmp: maxAbsDiff(out.temporalOut, gt), lg: maxAbsDiff(out.logits, gl), agree: argmaxAgreement(out.logits, gl, NL, CB)});
    if (kind === 'f32') {
      expectClose(out.enc, ge, {atol: TOL.enc, rtol: 1e-5, label: `frame ${f} enc`});
      expectClose(out.temporalOut, gt, {atol: TOL.temporal, rtol: 1e-5, label: `frame ${f} temporal_out`});
      expectClose(out.logits, gl, {atol: TOL.logits, rtol: 1e-5, label: `frame ${f} logits`, shape: [NL, CB]});
    }
    expectEqual(out.tokens, forced.subarray(f * NL, (f + 1) * NL), `frame ${f} tokens (forced)`);
  });
  const worst = per.reduce((a, b) => (b.lg > a.lg ? b : a));
  const agree = per.reduce((a, b) => a + b.agree, 0);
  t.log(per.map((r) => `frame ${r.f}: enc ${r.enc.toExponential(2)} temporal ${r.tmp.toExponential(2)} logits ${r.lg.toExponential(2)} argmax ${r.agree}/${NL}`).join('\n'));
  t.log(
    `${kind}: worst logits frame ${worst.f} (${worst.lg.toExponential(2)}); max over frames: enc ${Math.max(...per.map((r) => r.enc)).toExponential(2)}, ` +
      `temporal_out ${Math.max(...per.map((r) => r.tmp)).toExponential(2)}, logits ${Math.max(...per.map((r) => r.lg)).toExponential(2)}; ` +
      `frames >= 41: logits ${Math.max(...per.filter((r) => r.f >= 41).map((r) => r.lg)).toExponential(2)}; ` +
      `argmax agreement ${agree}/${frames * NL} (${((100 * agree) / (frames * NL)).toFixed(2)}%); cond uploads ${uploads}`,
  );
  t.log(`frame wall ms (SwiftShader): mean ${(ms.reduce((a, b) => a + b, 0) / ms.length).toFixed(0)}, min ${Math.min(...ms).toFixed(0)}, max ${Math.max(...ms).toFixed(0)}`);
  return per;
}

test.slow('depthformer slow: depthformer_long teacher-forced, 64 frames (f32) match golden', async (t) => {
  await teacherForcedLong(t, 'f32', FRAMES);
}, {timeout: 1_800_000});

test.slow('depthformer slow: f16 weights, depthformer_long teacher-forced 64 frames, drift vs f32 golden', async (t) => {
  const per = await teacherForcedLong(t, 'f16', FRAMES);
  const lg = Math.max(...per.map((r) => r.lg));
  // NumPy f16-bundle measurement: max 0.034, 99.87% argmax agreement.
  assert(lg < 0.1, `f16 logit drift ${lg} too large`);
}, {timeout: 1_800_000});

async function freeRun(t: TestContext, greedy: boolean) {
  const sb = await loadTestBundle('depthformer_sampled');
  const meta = sb.meta as {seed: number; temperature: number; top_k: number};
  const tokName = greedy ? 'greedy_tokens' : 'tokens';
  const lgName = greedy ? 'greedy_logits' : 'logits';
  const m = await sb.readTensors(['cond', tokName, lgName]);
  const cond = m.get('cond') as Int32Array;
  const golden = m.get(tokName) as Int32Array;
  const glog = m.get(lgName) as Float32Array;
  const df = await getDepthformer(t, 'f32');
  const NL = df.meta.target.num_levels;
  const CB = df.meta.target.codebook_size;
  const nc = df.meta.conditioning.num_tokens;
  const sampling = greedy ? {temperature: 0, topK: 1, seed: meta.seed} : {temperature: meta.temperature, topK: meta.top_k, seed: meta.seed};
  resetEngine(df, sampling);
  let matched = 0;
  let diverged: string | null = null;
  let worstLogits = 0;
  await runFrames(t, df, FRAMES, (f) => {
    df.setConditioning(cond.subarray(f * nc, (f + 1) * nc));
  }, (f, out) => {
    if (diverged) return;
    const gl = glog.subarray(f * NL * CB, (f + 1) * NL * CB);
    worstLogits = Math.max(worstLogits, maxAbsDiff(out.logits, gl));
    const gt = golden.subarray(f * NL, (f + 1) * NL);
    for (let k = 0; k < NL; k++) {
      if (out.tokens[k] === gt[k]) continue;
      // Explain the difference: margins of the golden draw on both logit vectors.
      const base = df.meta.target.num_reserved + k * CB;
      const args = {...sampling, step: f, salt: k};
      const rg = sampleRef({...args, logits: gl.subarray(k * CB, (k + 1) * CB)});
      const rw = sampleRef({...args, logits: out.logits.subarray(k * CB, (k + 1) * CB)});
      const sg = rg.scores;
      diverged =
        `frame ${f} level ${k}: GPU ${out.tokens[k] - base}, golden ${gt[k] - base}; ` +
        `golden-logit scores: golden pick ${sg[gt[k] - base]}, GPU pick ${sg[out.tokens[k] - base]} (gap ${(sg[gt[k] - base] - sg[out.tokens[k] - base]).toExponential(2)}); ` +
        `CPU twin on GPU logits picks ${rw.index} (margin ${rw.margin.toExponential(2)}); max |logit diff| this level ${maxAbsDiff(out.logits.subarray(k * CB, (k + 1) * CB), gl.subarray(k * CB, (k + 1) * CB)).toExponential(2)}`;
      return;
    }
    matched++;
  });
  t.log(`${greedy ? 'greedy' : 'hash-sampled'} free run: ${matched}/${FRAMES} frames token-identical to golden; max |logit diff| over matched frames ${worstLogits.toExponential(2)}`);
  if (diverged) t.log(`first difference: ${diverged}`);
  assert(!diverged, `free run diverged: ${diverged}`);
}

test.slow('depthformer slow: free-running hash-sampled run (T 1.3, top_k 40, seed 1234) reproduces golden tokens, 64 frames', async (t) => {
  await freeRun(t, false);
}, {timeout: 1_800_000});

test.slow('depthformer slow: free-running greedy run reproduces golden tokens, 64 frames', async (t) => {
  await freeRun(t, true);
}, {timeout: 1_800_000});

test.slow('depthformer slow: per-frame profile (SwiftShader timings are software-adapter numbers)', async (t) => {
  const df = await getDepthformer(t, 'f32');
  resetEngine(df);
  const prof = new GpuProfiler(t.gpu);
  const runner = new StepRunner(t.gpu, {plan: df.plan, params: df.params, readback: [regionOf(df.codecTokens)], profiler: prof, slots: 1});
  t.defer(() => runner.destroy());
  for (let f = 0; f < 4; f++) (await runner.step())!.release();
  t.log(`profiler mode ${prof.mode}`);
  t.log(prof.table());
  // Without profiler: wall time per frame.
  const plain = new StepRunner(t.gpu, {plan: df.plan, params: df.params, readback: [regionOf(df.codecTokens)], slots: 1});
  t.defer(() => plain.destroy());
  const ms: number[] = [];
  for (let f = 0; f < 4; f++) {
    const t0 = performance.now();
    (await plain.step())!.release();
    ms.push(performance.now() - t0);
  }
  t.log(`frame wall ms without profiler: ${ms.map((x) => x.toFixed(0)).join(' ')}`);
  t.log(`stats: ${JSON.stringify(df.stats)}`);
}, {timeout: 1_800_000});
