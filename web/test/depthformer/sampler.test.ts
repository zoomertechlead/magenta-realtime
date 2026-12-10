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
 * The GPU sampler (kernels/sample.ts) against the golden sampling spec
 * (depthformer_golden.py section 6), using `testdata/depthformer_sampled`:
 *  - frame-0 hash / uniform words: bit-exact;
 *  - frame-0 Gumbel noise: within a few ulp (WGSL log is not correctly rounded);
 *  - pure-sampler cases (5 (T, top_k) settings x 64 frames x 12 levels on the
 *    logits of the golden free run): token-exact.
 */

import {bindView, type Tensor} from '../../src/gpu/buffers.js';
import {Plan} from '../../src/gpu/plan.js';
import {buildDispatch} from '../../src/kernels/common.js';
import {WGSL_GUMBEL, createSamplingParams, sample} from '../../src/kernels/sample.js';
import {
  assert,
  expectEqual,
  gumbelRef,
  hashUniformRef,
  loadTestBundle,
  negLogUniformRef,
  pcg4dRef,
  runPlan,
  sampleRef,
  test,
} from '../../src/testing/index.js';

/** Test-only kernel: hash, uniform, E and G for (seed, frame, level, i). */
async function noiseDispatch(
  t: {gpu: import('../../src/gpu/device.js').Gpu},
  out: Tensor,
  seed: number,
  frame: number,
  levels: number,
  n: number,
) {
  const ob = bindView(t.gpu, out);
  const code = `
@group(0) @binding(0) var<storage, read_write> O: array<u32>;
${WGSL_GUMBEL}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j >= ${levels * n}u) { return; }
  let level = j / ${n}u;
  let i = j % ${n}u;
  let h = pcg4d(vec4<u32>(${seed}u, ${frame}u, level, i)).x;
  let u = hash_uniform(${seed}u, ${frame}u, level, i);
  let e = neg_log_uniform(u);
  let g = gumbel(${seed}u, ${frame}u, level, i);
  O[4u * j] = h;
  O[4u * j + 1u] = bitcast<u32>(u);
  O[4u * j + 2u] = bitcast<u32>(e);
  O[4u * j + 3u] = bitcast<u32>(g);
}
`;
  return buildDispatch(t.gpu, {
    label: 'test/noise',
    code,
    bindings: ['rw'],
    resources: [ob.resource],
    workgroups: [Math.ceil((levels * n) / 256)],
  });
}

/** Distance in units in the last place between two f32 values. */
function ulpDiff(a: number, b: number): number {
  const fa = new Float32Array([a, b]);
  const ia = new Int32Array(fa.buffer);
  const key = (x: number) => (x < 0 ? 0x80000000 - x : x);
  return Math.abs(key(ia[0]) - key(ia[1]));
}

test('depthformer sampler: pcg4d hash and uniform bit-exact, Gumbel within ulps (golden frame-0 vectors)', async (t) => {
  const b = await loadTestBundle('depthformer_sampled');
  const seed = (b.meta as {seed: number}).seed;
  const m = await b.readTensors(['hash_frame0', 'uniform_frame0', 'gumbel_frame0']);
  const hash = m.get('hash_frame0') as Uint32Array;
  const uni = m.get('uniform_frame0') as Float32Array;
  const gum = m.get('gumbel_frame0') as Float32Array;
  const [L, N] = b.info('hash_frame0').shape;
  // CPU twins first (they define what the GPU must match).
  for (let j = 0; j < L * N; j++) {
    const lv = Math.floor(j / N);
    const i = j % N;
    assert(pcg4dRef(seed, 0, lv, i)[0] === hash[j], `CPU pcg4d mismatch at ${j}`);
    assert(hashUniformRef(seed, 0, lv, i) === uni[j], `CPU uniform mismatch at ${j}`);
  }
  const out = t.zeros([L * N * 4], 'u32');
  await runPlan(t.gpu, new Plan().add(await noiseDispatch(t, out, seed, 0, L, N)));
  const r = await t.readU32(out);
  const gh = new Uint32Array(L * N);
  const gu = new Float32Array(L * N);
  const gg = new Float32Array(L * N);
  const ge = new Float32Array(L * N);
  const f = new Float32Array(r.buffer);
  for (let j = 0; j < L * N; j++) {
    gh[j] = r[4 * j];
    gu[j] = f[4 * j + 1];
    ge[j] = f[4 * j + 2];
    gg[j] = f[4 * j + 3];
  }
  expectEqual(gh, hash, 'hash (pcg4d.x)');
  expectEqual(gu, uni, 'uniform');
  // G = -log(E) is ill-conditioned in relative terms where E ~ 1 (G ~ 0):
  // WGSL only guarantees an absolute error of 2^-21 for log on [0.5, 2].
  // What matters for the draw is the absolute error of T * G in the score,
  // so measure absolute error, plus ulps where |G| >= 1.
  let maxAbs = 0;
  let maxAbsCpu = 0;
  let maxUlpBig = 0;
  let maxUlpE = 0;
  let exactG = 0;
  let exactE = 0;
  for (let j = 0; j < L * N; j++) {
    const lv = Math.floor(j / N);
    const i = j % N;
    maxAbs = Math.max(maxAbs, Math.abs(gg[j] - gum[j]));
    if (Math.abs(gum[j]) >= 1) maxUlpBig = Math.max(maxUlpBig, ulpDiff(gg[j], gum[j]));
    if (gg[j] === gum[j]) exactG++;
    const eRef = negLogUniformRef(uni[j]);
    maxUlpE = Math.max(maxUlpE, ulpDiff(ge[j], eRef));
    if (ge[j] === eRef) exactE++;
    maxAbsCpu = Math.max(maxAbsCpu, Math.abs(gumbelRef(seed, 0, lv, i) - gum[j]));
  }
  t.log(
    `hash ${L * N}/${L * N} and uniform ${L * N}/${L * N} bit-exact; ` +
      `E vs CPU twin: ${exactE}/${L * N} bit-exact, max ${maxUlpE} ulp; ` +
      `G vs golden: ${exactG}/${L * N} bit-exact, max abs ${maxAbs.toExponential(2)}, max ${maxUlpBig} ulp where |G| >= 1; ` +
      `CPU twin G vs golden max abs ${maxAbsCpu.toExponential(2)}`,
  );
  assert(maxAbs <= 2 ** -20, `GPU Gumbel noise abs error ${maxAbs}`);
  assert(maxUlpBig <= 8, `GPU Gumbel noise differs by ${maxUlpBig} ulp where |G| >= 1`);
  assert(maxUlpE <= 8, `GPU E = -log(u) differs by ${maxUlpE} ulp`);
  assert(maxAbsCpu <= 2 ** -21, `CPU Gumbel twin abs error ${maxAbsCpu}`);
}, {timeout: 120_000});

test('depthformer sampler: pure-sampler golden cases are token-exact (5 settings x 64 frames x 12 levels)', async (t) => {
  const b = await loadTestBundle('depthformer_sampled');
  const meta = b.meta as {seed: number; sampler_cases: Array<{temperature: number; top_k: number}>};
  const m = await b.readTensors(['logits', 'case_tokens']);
  const logits = m.get('logits') as Float32Array;
  const cases = m.get('case_tokens') as Int32Array;
  const [C, F, L] = b.info('case_tokens').shape;
  const V = b.info('logits').shape[2];
  const lt = t.tensor(logits);
  const tok = t.zeros([C * F * L], 'u32');
  const plan = new Plan('cases');
  for (let c = 0; c < C; c++) {
    const params = createSamplingParams(t.gpu, {temperature: meta.sampler_cases[c].temperature, topK: meta.sampler_cases[c].top_k, seed: meta.seed});
    params.flush();
    t.defer(() => params.buffer.destroy());
    for (let fr = 0; fr < F; fr++) {
      for (let lv = 0; lv < L; lv++) {
        plan.add(await sample(t.gpu, {
          label: `case${c}/f${fr}/l${lv}`, logits: lt, start: (fr * L + lv) * V, count: V, outAdd: -(fr * L + lv) * V,
          params, stepAdd: fr, salt: lv, tokens: tok, outIndex: (c * F + fr) * L + lv,
        }));
      }
    }
  }
  await runPlan(t.gpu, plan);
  const got = await t.readU32(tok);
  let bad = 0;
  const msgs: string[] = [];
  for (let j = 0; j < C * F * L; j++) {
    if (got[j] !== cases[j]) {
      bad++;
      const c = Math.floor(j / (F * L));
      const fr = Math.floor(j / L) % F;
      const lv = j % L;
      const ref = sampleRef({
        logits: logits.subarray((fr * L + lv) * V, (fr * L + lv + 1) * V),
        temperature: meta.sampler_cases[c].temperature, topK: meta.sampler_cases[c].top_k, seed: meta.seed, step: fr, salt: lv,
      });
      if (msgs.length < 10) msgs.push(`case ${c} frame ${fr} level ${lv}: GPU ${got[j]}, golden ${cases[j]}, CPU twin ${ref.index} (margin ${ref.margin.toExponential(2)})`);
    }
  }
  t.log(`${C * F * L - bad}/${C * F * L} draws token-exact`);
  assert(bad === 0, `${bad} draws differ:\n${msgs.join('\n')}`);
}, {timeout: 300_000});
