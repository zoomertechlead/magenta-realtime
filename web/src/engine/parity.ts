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
 * Parity check of a loaded engine against the end-to-end golden vectors of
 * tools/e2e_make_testdata.py (`/testdata/e2e_short_<variant>/`), for use
 * outside the test suite: the model benchmark runs it on real hardware with
 * the default tuning and again with a calibrated one (a different tiling
 * or launch shape changes the float32 summation order).
 *
 * Same comparison as test/engine (tokens identical, audio SNR >= 90 dB,
 * frame 0 exact silence), but it reports instead of throwing. On another GPU
 * a sampled token can legitimately differ when the two best Gumbel scores
 * are within float32 round-off of each other; from that frame on the
 * streams diverge, so the audio SNR is computed over the frames before the
 * first token mismatch.
 */

import {openBundle} from '../bundle/bundle.js';
import type {MagentaEngine} from './engine.js';
import {SAMPLES_PER_FRAME} from './engine.js';

export interface ParityResult {
  golden: string;
  frames: number;
  /** Frames (from 0) whose 12 tokens all match the golden. */
  tokensMatchingFrames: number;
  /** First frame with a token mismatch, or null. */
  firstTokenMismatch: number | null;
  frame0Silent: boolean;
  /** SNR (dB) of audio frames 1 .. tokensMatchingFrames-1 vs the golden (Infinity if bit-exact). */
  snrDb: number | null;
  minFrameSnrDb: number | null;
  maxAbsDiff: number | null;
  /** The test suite's criterion: all tokens identical, SNR >= 90 dB, frame 0 silent. */
  pass: boolean;
}

export const PARITY_MIN_SNR_DB = 90;

/**
 * Runs the golden schedule on `engine` from a reset and compares. The
 * engine is reset before and after; its controls are left at the golden's
 * last settings. Returns null if the golden bundle does not exist.
 */
export async function checkParity(engine: MagentaEngine, goldenUrl: string, frames?: number): Promise<ParityResult | null> {
  let b;
  try {
    b = await openBundle(goldenUrl, {cache: false});
  } catch {
    return null;
  }
  const m = await b.readTensors(['style', 'notes', 'drums', 'cfg', 'temperature', 'top_k', 'tokens', 'audio']);
  const meta = b.meta as {seed: number};
  const n = Math.min(frames ?? Infinity, b.info('tokens').shape[0]);
  const style = m.get('style')!;
  const notes = m.get('notes')!;
  const drums = m.get('drums')!;
  const cfg = m.get('cfg')!;
  const temp = m.get('temperature')!;
  const topK = m.get('top_k')!;
  const tokens = m.get('tokens')!;
  const audio = m.get('audio')!;
  const prevHook = engine.onBeforeSubmit;
  engine.reset();
  engine.onBeforeSubmit = (f) => {
    if (f >= n) return;
    engine.setStyle(style.subarray(f * 12, (f + 1) * 12));
    const nt = notes.subarray(f * 128, (f + 1) * 128);
    engine.setNotes(Array.prototype.every.call(nt, (v: number) => v === -1) ? null : nt);
    engine.setDrums(drums[f]);
    engine.setCfg({musiccoca: cfg[3 * f], notes: cfg[3 * f + 1], drums: cfg[3 * f + 2]});
    engine.setSampling({temperature: temp[f], topK: topK[f], seed: meta.seed});
  };
  const spf = SAMPLES_PER_FRAME * 2;
  let match = 0;
  let mismatch: number | null = null;
  let frame0Silent = false;
  let sig = 0;
  let err = 0;
  let mad = 0;
  let minSnr = Infinity;
  try {
    for (let f = 0; f < n; f++) {
      const fr = await engine.nextFrame();
      const tok = fr.tokens;
      const ok = !!tok && tok.every((v, i) => v === tokens[f * 12 + i]);
      if (ok && mismatch === null) match++;
      else mismatch ??= f;
      if (f === 0) frame0Silent = fr.audio.every((x) => x === 0);
      if (f > 0 && mismatch === null) {
        let s = 0;
        let e = 0;
        for (let i = 0; i < spf; i++) {
          const r = audio[f * spf + i];
          const d = fr.audio[i] - r;
          s += r * r;
          e += d * d;
          mad = Math.max(mad, Math.abs(d));
        }
        sig += s;
        err += e;
        minSnr = Math.min(minSnr, e === 0 ? Infinity : 10 * Math.log10(s / e));
      }
    }
  } finally {
    engine.onBeforeSubmit = prevHook;
    engine.reset();
  }
  const snr = match > 1 ? (err === 0 ? Infinity : 10 * Math.log10(sig / err)) : null;
  return {
    golden: goldenUrl,
    frames: n,
    tokensMatchingFrames: match,
    firstTokenMismatch: mismatch,
    frame0Silent,
    snrDb: snr,
    minFrameSnrDb: match > 1 ? minSnr : null,
    maxAbsDiff: match > 1 ? mad : null,
    pass: mismatch === null && frame0Silent && snr !== null && snr >= PARITY_MIN_SNR_DB,
  };
}
