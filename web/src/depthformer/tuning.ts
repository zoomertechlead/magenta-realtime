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
 * Hardware-dependent choices of the fused Depthformer plan, as one
 * JSON-serializable object (`DepthformerTuning`). Defaults are chosen by
 * reasoning about real GPUs (see `defaultMatvecTune` in kernels.ts);
 * `calibrateDepthformer` (calibrate.ts) times the candidates on the actual
 * device and returns the tuning to pass as `Depthformer.load(..., {tuning})`.
 * Every tuning computes the same function (summation order aside); none of
 * them changes the sampled tokens beyond float32 round-off effects.
 */

import type {MatvecTune} from './kernels.js';

export interface DepthformerTuning {
  version: 1;
  /**
   * Launch shape per fused-matvec shape key `${N}x${K}:${kind}:${mode}`
   * (kind f32 | f16 | q8, mode x | norm | res). Missing keys use the default.
   */
  matvec: Record<string, MatvecTune>;
  /**
   * Fold each residual add + post-norm + next pre-norm into the prologue of
   * the consumer matvec (every workgroup recomputes it from the D-float
   * vectors: ~10 workgroup barriers and 4 D-vector reads per workgroup) instead
   * of a separate one-workgroup normResidual dispatch. Saves 84 dependent
   * dispatches per frame (temporal 3 x 12, depth 4 x 12). Default true.
   */
  fuseNorms: boolean;
  /**
   * Precompute dep.adapter @ dec.embed for every token at load time (f32
   * [vocab, 768], 37.8 MB of GPU memory) so depth levels 1..11 start from a
   * row gather done by the previous level's sampler instead of an
   * embed dispatch + a 768 x 1024 matvec. Default true.
   */
  adaptedTable: boolean;
  /**
   * Detect unchanged conditioning on the GPU and then skip the encoder and
   * the 12 cross-attention K/V projections (their result is copied from the
   * previous ring slot: bit-identical). Default true.
   */
  skipUnchangedConditioning: boolean;
  /** Free-form: where these numbers come from (device, date). */
  note?: string;
}

export function defaultTuning(): DepthformerTuning {
  return {version: 1, matvec: {}, fuseNorms: true, adaptedTable: true, skipUnchangedConditioning: true};
}

/** Fills missing fields of a (possibly partial / JSON-parsed) tuning. */
export function resolveTuning(t?: Partial<DepthformerTuning>): DepthformerTuning {
  const d = defaultTuning();
  if (!t) return d;
  if (t.version !== undefined && t.version !== 1) throw new Error(`Depthformer tuning: unsupported version ${t.version}`);
  return {
    version: 1,
    matvec: {...(t.matvec ?? {})},
    fuseNorms: t.fuseNorms ?? d.fuseNorms,
    adaptedTable: t.adaptedTable ?? d.adaptedTable,
    skipUnchangedConditioning: t.skipUnchangedConditioning ?? d.skipUnchangedConditioning,
    note: t.note,
  };
}
