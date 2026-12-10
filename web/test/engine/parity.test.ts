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
 * checkParity (src/engine/parity.ts), the graded parity check the model
 * benchmark runs on real hardware: on SwiftShader it must grade 'exact',
 * and its teacher-forced pass must agree with the golden logits and audio
 * to float32 round-off (so its thresholds are far from what this adapter
 * produces). Also checks that the engine streams normally afterwards.
 */

import {MagentaEngine} from '../../src/engine/engine.js';
import {checkParity} from '../../src/engine/parity.js';
import {assert, loadModelBundle, loadTestBundle, test} from '../../src/testing/index.js';

test('engine parity helper: q8 grades exact on SwiftShader; teacher-forced logits and audio match the golden', async (t) => {
  await loadTestBundle('e2e_short_q8'); // skip if absent
  const urls = MagentaEngine.bundleUrls('q8');
  await loadModelBundle(urls.depthformer.replace('/models/', ''));
  await loadModelBundle(urls.codec.replace('/models/', ''));
  const e = await MagentaEngine.load(t.gpu, {variant: 'q8', cache: false, inFlight: 2});
  try {
    const r = (await checkParity(e, '/testdata/e2e_short_q8', 4))!;
    t.log(JSON.stringify(r));
    assert(r.grade === 'exact' && r.pass, `grade ${r.grade}`);
    const L = r.teacherForced.logits;
    assert(L, 'golden logits present (regenerate e2e_short_* with tools/e2e_make_testdata.py)');
    assert(L.maxAbsDiff < 1e-3, `teacher-forced logits max |diff| ${L.maxAbsDiff}`);
    assert(L.meanKl < 1e-8, `mean KL ${L.meanKl}`);
    assert(L.goldenInTopK === L.draws && L.replicaAgrees === L.draws, `top-k ${L.goldenInTopK}, replica ${L.replicaAgrees} of ${L.draws}`);
    assert(r.teacherForced.frame0Silent && r.teacherForced.snrDb >= 90, `teacher-forced SNR ${r.teacherForced.snrDb}`);
    // The engine is usable afterwards: frame 0 again (silence), then audio.
    const f0 = await e.nextFrame();
    const f1 = await e.nextFrame();
    assert(f0.index === 0 && f0.audio.every((x) => x === 0) && f1.audio.some((x) => x !== 0), 'engine streams from frame 0 after the check');
    assert(e.gpuErrors.count === 0, 'no GPU errors');
  } finally {
    await e.destroy();
  }
}, {timeout: 1_800_000});
