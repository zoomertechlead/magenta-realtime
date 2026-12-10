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
 * EngineTuning: the hardware tuning of the whole engine as one JSON object,
 * produced by the model benchmark's Calibrate step (bench/model.html) from
 * `calibrateDepthformer` and `calibrateCodec`, and consumed by
 * `MagentaEngine.load(gpu, {tuning})`.
 *
 * Where a saved tuning comes from (see `findTuning`, used by the demo):
 *   1. localStorage key TUNING_STORAGE_KEY (the benchmark's "Save for the
 *      demo" button writes it; per browser profile and origin);
 *   2. `<modelBaseUrl>/tuning.json` next to the bundles (copy the
 *      benchmark's tuning JSON there to apply it for every browser);
 *   3. none: the reasoned defaults.
 * A tuning only changes launch shapes / tiles / plan switches: every choice
 * computes the same function up to float32 summation order. A tuning made
 * on another GPU is valid but probably not optimal; codec tiles that do not
 * fit this device's limits are ignored (with a console warning) and the
 * default tile is used instead.
 */

import type {CodecTuning} from '../codec/codec.js';
import type {DepthformerTuning} from '../depthformer/tuning.js';

export interface EngineTuning {
  version: 1;
  /** Depthformer matvec launch shapes and plan switches (any subset). */
  depthformer?: Partial<DepthformerTuning>;
  /** Codec per-layer conv tiles. */
  codec?: CodecTuning;
  /**
   * Preferred Depthformer plan builder (from the benchmark's A/B). Applied
   * to f16 / f32 bundles; ignored (with a warning) for q8, which only has
   * the fused plan. `EngineOptions.pipeline` overrides it.
   */
  depthformerPipeline?: 'fused' | 'reference';
  /** Provenance (free-form): adapter, browser, date, weights calibrated on. */
  source?: {adapter?: string; userAgent?: string; date?: string; variant?: string; [k: string]: unknown};
}

export const TUNING_STORAGE_KEY = 'mrt-web/engine-tuning/v1';

/** Validates a parsed tuning (throws with a clear message), fills nothing in. */
export function resolveEngineTuning(t: unknown): EngineTuning {
  if (t === undefined || t === null) return {version: 1};
  if (typeof t !== 'object') throw new Error('engine tuning: expected an object');
  const o = t as Record<string, unknown>;
  if (o.version !== undefined && o.version !== 1) throw new Error(`engine tuning: unsupported version ${String(o.version)}`);
  const out: EngineTuning = {version: 1};
  if (o.depthformer !== undefined) {
    if (typeof o.depthformer !== 'object' || o.depthformer === null) throw new Error('engine tuning: depthformer must be an object');
    out.depthformer = o.depthformer as Partial<DepthformerTuning>;
  }
  if (o.codec !== undefined) {
    const c = o.codec as Partial<CodecTuning> | null;
    if (!c || typeof c !== 'object' || typeof c.layers !== 'object' || c.layers === null) throw new Error('engine tuning: codec must be {version: 1, layers: {...}}');
    if (c.version !== undefined && c.version !== 1) throw new Error(`engine tuning: unsupported codec tuning version ${String(c.version)}`);
    out.codec = {version: 1, layers: c.layers, ...(c.device ? {device: c.device} : {})};
  }
  if (o.depthformerPipeline !== undefined) {
    if (o.depthformerPipeline !== 'fused' && o.depthformerPipeline !== 'reference') throw new Error(`engine tuning: depthformerPipeline must be 'fused' or 'reference'`);
    out.depthformerPipeline = o.depthformerPipeline;
  }
  if (o.source && typeof o.source === 'object') out.source = o.source as EngineTuning['source'];
  return out;
}

/** Reads the tuning saved in localStorage (null if none or not available). */
export function loadStoredTuning(): EngineTuning | null {
  try {
    const s = globalThis.localStorage?.getItem(TUNING_STORAGE_KEY);
    return s ? resolveEngineTuning(JSON.parse(s)) : null;
  } catch (e) {
    console.warn(`ignoring the stored engine tuning: ${e instanceof Error ? e.message : e}`);
    return null;
  }
}

export function storeTuning(t: EngineTuning | null): void {
  if (t) globalThis.localStorage?.setItem(TUNING_STORAGE_KEY, JSON.stringify(resolveEngineTuning(t)));
  else globalThis.localStorage?.removeItem(TUNING_STORAGE_KEY);
}

/** Fetches `<modelBaseUrl>/tuning.json`; null if absent (404). Throws if present but invalid. */
export async function fetchTuning(modelBaseUrl = '/models/mrt2_small'): Promise<EngineTuning | null> {
  const url = `${modelBaseUrl.replace(/\/+$/, '')}/tuning.json`;
  const r = await fetch(url, {cache: 'no-store'});
  if (!r.ok) return null;
  try {
    return resolveEngineTuning(await r.json());
  } catch (e) {
    throw new Error(`${url}: ${e instanceof Error ? e.message : e}`);
  }
}

/**
 * The saved tuning to apply, in the order of the file comment, with where it
 * came from. `prefer`: 'auto' (localStorage, then the file), 'stored',
 * 'file', 'none'.
 */
export async function findTuning(
  opts: {modelBaseUrl?: string; prefer?: 'auto' | 'stored' | 'file' | 'none'} = {},
): Promise<{tuning: EngineTuning | null; from: 'localStorage' | 'file' | 'none'}> {
  const prefer = opts.prefer ?? 'auto';
  if (prefer === 'none') return {tuning: null, from: 'none'};
  if (prefer !== 'file') {
    const s = loadStoredTuning();
    if (s) return {tuning: s, from: 'localStorage'};
  }
  if (prefer !== 'stored') {
    const f = await fetchTuning(opts.modelBaseUrl);
    if (f) return {tuning: f, from: 'file'};
  }
  return {tuning: null, from: 'none'};
}

/** One-line description of a tuning for UIs and logs. */
export function describeTuning(t: EngineTuning | null | undefined): string {
  if (!t || (!t.depthformer && !t.codec && !t.depthformerPipeline)) return 'defaults';
  const parts: string[] = [];
  if (t.depthformerPipeline) parts.push(`pipeline ${t.depthformerPipeline}`);
  if (t.depthformer) {
    const d = t.depthformer;
    const sw = (['fuseNorms', 'adaptedTable', 'skipUnchangedConditioning'] as const)
      .filter((k) => d[k] !== undefined)
      .map((k) => `${k} ${d[k]}`);
    parts.push(`Depthformer: ${Object.keys(d.matvec ?? {}).length} matvec shapes${sw.length ? `, ${sw.join(', ')}` : ''}`);
  }
  if (t.codec) parts.push(`codec: ${Object.keys(t.codec.layers).length} layer tiles`);
  if (t.source?.adapter) parts.push(`from ${t.source.adapter}`);
  return parts.join('; ');
}
