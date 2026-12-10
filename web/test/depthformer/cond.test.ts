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
 * The TS port of the golden `build_cond_tokens` / `discretize_cfg`
 * (depthformer_golden.py section 2). Expected values were produced by the
 * golden Python functions (float64, Python `round` = half to even).
 */

import {buildCondTokens, discretizeCfg, roundHalfEven} from '../../src/depthformer/cond.js';
import {parseDepthformerMeta} from '../../src/depthformer/meta.js';
import {assert, expectEqual, loadModelBundle, test} from '../../src/testing/index.js';

const VALUES = [3.0, 1.0, -1.0, -2.0, 7.0, 10.0, 0.0, -0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 2.5, 4.0, 5.0, 6.9, 0.25, 0.15, 1.7, 2.9, 4.9, 6.1];
// [discretize_cfg(v, 0.2, 40) for v in VALUES]
const BINS_02_40 = [20, 10, 0, 0, 40, 40, 5, 0, 2, 2, 3, 4, 6, 6, 8, 8, 9, 10, 11, 18, 25, 30, 40, 6, 6, 14, 20, 30, 35];
// [discretize_cfg(v, 1.0, 8) for v in VALUES]
const BINS_1_8 = [4, 2, 0, 0, 8, 8, 1, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 4, 5, 6, 8, 1, 1, 3, 4, 6, 7];
// Exact ties (x.5) for step 1.0: half to even.
const TIES = [-1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.0];
const TIE_BINS = [0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 8];

test('depthformer cond: CFG discretization and build_cond_tokens match the golden Python', async () => {
  expectEqual(VALUES.map((v) => discretizeCfg(v, 0.2, 40)), BINS_02_40, 'cfg step 0.2');
  expectEqual(VALUES.map((v) => discretizeCfg(v, 1.0, 8)), BINS_1_8, 'cfg step 1.0');
  expectEqual(TIES.map((v) => discretizeCfg(v, 1.0, 8)), TIE_BINS, 'ties');
  expectEqual([0.5, 1.5, 2.5, -0.5, 2.4999999999999996, 3.5000000000000004].map(roundHalfEven), [0, 2, 2, -0, 2, 4], 'roundHalfEven');
  const b = await loadModelBundle('mrt2_small/depthformer');
  const meta = parseDepthformerMeta(b.meta);
  // build_cond_tokens(style=range(0, 1200, 100), notes=[(i % 5) - 1 ...], drums=1, cfg 4/2/3)
  const style = Array.from({length: 12}, (_, i) => i * 100);
  const notes = Array.from({length: 128}, (_, i) => (i % 5) - 1);
  const ids = buildCondTokens(meta.conditioning, {style, notes, drums: 1, cfgMusiccoca: 4.0, cfgNotes: 2.0, cfgDrums: 3.0});
  const want = [...style.map((s) => s + 7), ...notes.map((n) => n + 7), 8, 31, 21, 10];
  expectEqual(ids, want, 'build_cond_tokens');
  // Defaults: everything masked (row 6), cfg 3.0 / 1.0 / 1.0 -> bins 20 / 10 / 2.
  const def = buildCondTokens(meta.conditioning);
  assert(def.length === 144, 'length');
  expectEqual(def, [...new Array(141).fill(6), 26, 16, 8], 'defaults');
});
