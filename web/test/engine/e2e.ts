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

/** Golden e2e vectors (tools/e2e_make_testdata.py) and the comparison used by the engine tests. */

import type {Bundle} from '../../src/bundle/bundle.js';
import {maxAbsDiff, snrDb} from '../../src/codec/debug.js';
import {SAMPLES_PER_FRAME, type EngineFrame, type MagentaEngine} from '../../src/engine/engine.js';
import {assert, expectEqual} from '../../src/testing/index.js';

/** Audio tolerance: the codec alone reaches ~110 dB on these weights. */
export const MIN_SNR_DB = 90;

export interface Golden {
  n: number;
  meta: {seed: number; variant: string; changes_at: number[]};
  style: Int32Array;
  notes: Int32Array;
  drums: Int32Array;
  cfg: Float32Array;
  temperature: Float32Array;
  topK: Int32Array;
  cond: Int32Array;
  tokens: Int32Array;
  audio: Float32Array;
}

export async function readGolden(b: Bundle): Promise<Golden> {
  const names = ['style', 'notes', 'drums', 'cfg', 'temperature', 'top_k', 'cond', 'tokens', 'audio'];
  const m = await b.readTensors(names);
  return {
    n: b.info('tokens').shape[0],
    meta: b.meta as Golden['meta'],
    style: m.get('style') as Int32Array,
    notes: m.get('notes') as Int32Array,
    drums: m.get('drums') as Int32Array,
    cfg: m.get('cfg') as Float32Array,
    temperature: m.get('temperature') as Float32Array,
    topK: m.get('top_k') as Int32Array,
    cond: m.get('cond') as Int32Array,
    tokens: m.get('tokens') as Int32Array,
    audio: m.get('audio') as Float32Array,
  };
}

/** Drives the engine's controls from the golden schedule, frame-accurately. */
export function schedule(e: MagentaEngine, g: Golden): void {
  e.onBeforeSubmit = (f) => {
    if (f >= g.n) return; // frames submitted ahead past the end: keep the last settings
    e.setStyle(g.style.subarray(f * 12, (f + 1) * 12));
    const notes = g.notes.subarray(f * 128, (f + 1) * 128);
    e.setNotes(notes.every((v) => v === -1) ? null : notes);
    e.setDrums(g.drums[f]);
    e.setCfg({musiccoca: g.cfg[3 * f], notes: g.cfg[3 * f + 1], drums: g.cfg[3 * f + 2]});
    e.setSampling({temperature: g.temperature[f], topK: g.topK[f], seed: g.meta.seed});
  };
}

export interface RunResult {
  frames: EngineFrame[];
  conds: Int32Array[];
}

export async function run(e: MagentaEngine, n: number): Promise<RunResult> {
  const frames: EngineFrame[] = [];
  const conds: Int32Array[] = [];
  const hook = e.onBeforeSubmit;
  e.onBeforeSubmit = (f) => {
    hook?.(f);
    // Snapshot after the controls are applied (setConditioning runs right after the hook).
    queueMicrotask(() => (conds[f] = Int32Array.from(e.condIds)));
  };
  for (let f = 0; f < n; f++) frames.push(await e.nextFrame());
  e.onBeforeSubmit = hook;
  return {frames, conds};
}

/** Compares a run with the golden vectors; returns a report line per check. */
export function compare(r: RunResult, g: Golden, n: number, first = 0): string[] {
  const lines: string[] = [];
  const spf = SAMPLES_PER_FRAME * 2;
  for (let f = 0; f < n; f++) {
    const fr = r.frames[f];
    assert(fr.index === f, `frame ${f}: engine index ${fr.index}`);
    if (r.conds[f]) expectEqual(r.conds[f], g.cond.subarray((first + f) * 144, (first + f + 1) * 144), `frame ${f} conditioning ids`);
    expectEqual(fr.tokens!, g.tokens.subarray((first + f) * 12, (first + f + 1) * 12), `frame ${f} tokens`);
  }
  const got = new Float32Array(n * spf);
  r.frames.slice(0, n).forEach((fr, f) => got.set(fr.audio, f * spf));
  const ref = g.audio.subarray(first * spf, (first + n) * spf);
  if (first === 0) {
    assert(maxAbsDiff(got, ref, 0, spf) === 0 && r.frames[0].audio.every((x) => x === 0), 'frame 0 must be exact silence');
  }
  const s0 = first === 0 ? spf : 0;
  const snr = snrDb(got, ref, s0, n * spf);
  const mad = maxAbsDiff(got, ref, s0, n * spf);
  let peak = 0;
  for (let i = s0; i < ref.length; i++) peak = Math.max(peak, Math.abs(ref[i]));
  lines.push(`tokens identical for ${n} frames; audio frames ${first === 0 ? 1 : first}-${first + n - 1}: ` +
    `SNR ${snr.toFixed(1)} dB, max abs diff ${mad.toExponential(2)} (peak ${peak.toFixed(3)})`);
  for (let f = first === 0 ? 1 : 0; f < n; f++) {
    lines.push(`  frame ${first + f}: SNR ${snrDb(got, ref, f * spf, (f + 1) * spf).toFixed(1)} dB, max abs ${maxAbsDiff(got, ref, f * spf, (f + 1) * spf).toExponential(2)}`);
  }
  assert(snr >= MIN_SNR_DB, `audio SNR ${snr.toFixed(1)} dB < ${MIN_SNR_DB} dB`);
  return lines;
}

