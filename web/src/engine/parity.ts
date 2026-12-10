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
 * Graded parity check of a loaded engine against the end-to-end golden
 * vectors of tools/e2e_make_testdata.py (`/testdata/e2e_short_<variant>/`),
 * for use outside the test suite: the model benchmark runs it on real
 * hardware, with the default tuning and again with a calibrated one.
 *
 * Why graded. The test suite (SwiftShader) demands identical free-running
 * tokens and >= 90 dB audio SNR. On another GPU that can fail although the
 * engine is fine: a sampled token flips when the two best Gumbel scores are
 * within the driver's float32 round-off (WGSL `log` / `exp` precision is
 * implementation-defined), after which every later frame differs; and the
 * compensated (Dot2) iSTFT summation can be undone by FMA contraction or
 * fast-math on some backends, falling back to plain f32 accumulation
 * (about 90 dB). So two runs are made:
 *
 *  1. free-running (exactly the test suite's check): tokens identical,
 *     SNR >= 90 dB over the frames before the first token mismatch, frame 0
 *     silent;
 *  2. teacher-forced: the golden tokens are forced at every level (so one
 *     flip cannot cascade) and the codec decodes them. Audio SNR over all
 *     frames, the logits every draw saw vs the golden logits (max |diff|,
 *     KL per level), whether each golden token is in this GPU's top-k, and
 *     the CPU replica of each draw from this GPU's logits with the golden
 *     noise (agreement, and the score gap of disagreements).
 *
 * Grades (`grade`):
 *  - 'exact': run 1 passes (what SwiftShader must achieve);
 *  - 'within-tolerance': teacher-forced audio SNR >= 60 dB (well above any
 *    real error, below plain-f32 accumulation), logits max |diff| <= 0.05,
 *    and every replica draw equals the golden token or differs only at a
 *    near tie (score gap <= 1e-3): driver arithmetic differs, the engine is
 *    right;
 *  - 'distribution-level': teacher-forced audio SNR >= 60 dB, mean KL per
 *    level <= 1e-3 (the q8 weights alone cost 1.4e-3 against f32) and the
 *    golden token in this GPU's top-k for >= 99% of draws;
 *  - 'failed': anything else (wrong results, not round-off).
 * Without golden logits (vectors from an older e2e_make_testdata.py) only
 * the audio criteria apply to the teacher-forced grades.
 */

import {openBundle} from '../bundle/bundle.js';
import {regionOf} from '../gpu/readback.js';
import {StepRunner} from '../gpu/runner.js';
import {gumbelRef} from '../testing/ref.js';
import type {MagentaEngine} from './engine.js';
import {SAMPLES_PER_FRAME} from './engine.js';

export type ParityGrade = 'exact' | 'within-tolerance' | 'distribution-level' | 'failed';

export interface ParityResult {
  golden: string;
  frames: number;
  grade: ParityGrade;
  /** The test suite's criterion (= grade 'exact'). */
  pass: boolean;
  freeRunning: {
    /** Frames (from 0) whose 12 tokens all match the golden. */
    tokensMatchingFrames: number;
    firstTokenMismatch: number | null;
    frame0Silent: boolean;
    /** Audio SNR (dB) of frames 1 .. tokensMatchingFrames-1 ('Infinity' if bit-exact). */
    snrDb: number | null;
    minFrameSnrDb: number | null;
    maxAbsDiff: number | null;
  };
  teacherForced: {
    frame0Silent: boolean;
    /** Audio SNR (dB) of frames 1.. decoded from the golden tokens. */
    snrDb: number;
    minFrameSnrDb: number;
    maxAbsDiff: number;
    /** Present if the golden has logits. */
    logits?: {
      maxAbsDiff: number;
      /** KL(softmax(golden) || softmax(gpu)) per level, mean over frames. */
      klPerLevel: number[];
      meanKl: number;
      maxKl: number;
      draws: number;
      /** Golden token among this GPU's top-k (ties included). */
      goldenInTopK: number;
      /** CPU replica of the draw from this GPU's logits == golden token. */
      replicaAgrees: number;
      /** Largest score gap of a disagreeing replica draw (0 if none). */
      maxDisagreementGap: number;
    };
  };
}

export const PARITY_MIN_SNR_DB = 90;
export const PARITY_TOLERANT_SNR_DB = 60;

function snr(sig: number, err: number): number {
  return err === 0 ? Infinity : 10 * Math.log10(sig / err);
}

function softmax(x: ArrayLike<number>): Float64Array {
  let m = -Infinity;
  for (let i = 0; i < x.length; i++) m = Math.max(m, x[i]);
  const p = new Float64Array(x.length);
  let s = 0;
  for (let i = 0; i < x.length; i++) s += p[i] = Math.exp(x[i] - m);
  for (let i = 0; i < x.length; i++) p[i] /= s;
  return p;
}

/**
 * Runs the golden schedule on `engine` (free-running, then teacher-forced)
 * and grades the result. The engine is reset before and after; its controls
 * keep the golden's last settings. Returns null if the golden does not exist.
 * Call it with no frames pending (right after load or after reset()).
 */
export async function checkParity(engine: MagentaEngine, goldenUrl: string, frames?: number): Promise<ParityResult | null> {
  let b;
  try {
    b = await openBundle(goldenUrl, {cache: false});
  } catch {
    return null;
  }
  const hasLogits = b.names().includes('logits');
  const m = await b.readTensors(['style', 'notes', 'drums', 'cfg', 'temperature', 'top_k', 'cond', 'tokens', 'audio', ...(hasLogits ? ['logits'] : [])]);
  const meta = b.meta as {seed: number};
  const n = Math.min(frames ?? Infinity, b.info('tokens').shape[0]);
  const style = m.get('style')!;
  const notes = m.get('notes')!;
  const drums = m.get('drums')!;
  const cfg = m.get('cfg')!;
  const temp = m.get('temperature')!;
  const topK = m.get('top_k')!;
  const cond = m.get('cond')!;
  const tokens = m.get('tokens')!;
  const audio = m.get('audio')!;
  const gLogits = m.get('logits') ?? null;
  const spf = SAMPLES_PER_FRAME * 2;
  const df = engine.depthformer;
  const NL = 12;
  const V = 1024;

  // ---- 1. free-running, through the engine's own pipeline ----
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
  const fr: ParityResult['freeRunning'] = {tokensMatchingFrames: 0, firstTokenMismatch: null, frame0Silent: false, snrDb: null, minFrameSnrDb: null, maxAbsDiff: null};
  let sig = 0;
  let err = 0;
  let mad = 0;
  let minSnr = Infinity;
  try {
    for (let f = 0; f < n; f++) {
      const x = await engine.nextFrame();
      const ok = !!x.tokens && x.tokens.every((v, i) => v === tokens[f * 12 + i]);
      if (ok && fr.firstTokenMismatch === null) fr.tokensMatchingFrames++;
      else fr.firstTokenMismatch ??= f;
      if (f === 0) fr.frame0Silent = x.audio.every((v) => v === 0);
      if (f > 0 && fr.firstTokenMismatch === null) {
        let s = 0;
        let e = 0;
        for (let i = 0; i < spf; i++) {
          const r = audio[f * spf + i];
          const d = x.audio[i] - r;
          s += r * r;
          e += d * d;
          mad = Math.max(mad, Math.abs(d));
        }
        sig += s;
        err += e;
        minSnr = Math.min(minSnr, snr(s, e));
      }
    }
  } finally {
    engine.onBeforeSubmit = prevHook;
    engine.reset();
  }
  if (fr.tokensMatchingFrames > 1) {
    fr.snrDb = snr(sig, err);
    fr.minFrameSnrDb = minSnr;
    fr.maxAbsDiff = mad;
  }
  const exact = fr.firstTokenMismatch === null && fr.frame0Silent && fr.snrDb !== null && fr.snrDb >= PARITY_MIN_SNR_DB;

  // ---- 2. teacher-forced, one frame at a time with the logits read back ----
  // Drain the frames the engine submitted ahead (stale epoch, already
  // executed in queue order before the reset above).
  await engine.gpu.queue.onSubmittedWorkDone();
  const runner = new StepRunner(engine.gpu, {
    plan: engine.plan,
    readback: [regionOf(engine.codec.audio), regionOf(df.debug.logits)],
    slots: 1,
    params: df.params,
  });
  const tf: ParityResult['teacherForced'] = {frame0Silent: false, snrDb: 0, minFrameSnrDb: Infinity, maxAbsDiff: 0};
  const kl = new Float64Array(NL);
  let lMax = 0;
  let inTopK = 0;
  let agree = 0;
  let gap = 0;
  sig = 0;
  err = 0;
  try {
    for (let f = 0; f < n; f++) {
      const slot = (await runner.step(() => {
        df.setConditioning(cond.subarray(f * 144, (f + 1) * 144));
        df.setSampling({temperature: temp[f], topK: topK[f], seed: meta.seed});
        df.setForced(tokens.subarray(f * 12, (f + 1) * 12));
      }))!;
      const a = slot.f32(0);
      const lg = slot.f32(1);
      if (f === 0) tf.frame0Silent = a.every((v) => v === 0);
      else {
        let s = 0;
        let e = 0;
        for (let i = 0; i < spf; i++) {
          const r = audio[f * spf + i];
          const d = a[i] - r;
          s += r * r;
          e += d * d;
          tf.maxAbsDiff = Math.max(tf.maxAbsDiff, Math.abs(d));
        }
        sig += s;
        err += e;
        tf.minFrameSnrDb = Math.min(tf.minFrameSnrDb, snr(s, e));
      }
      if (gLogits) {
        const T = temp[f];
        const k = Math.max(1, Math.min(V, topK[f]));
        for (let l = 0; l < NL; l++) {
          const g = gLogits.subarray((f * NL + l) * V, (f * NL + l + 1) * V);
          const x = lg.subarray(l * V, (l + 1) * V);
          for (let i = 0; i < V; i++) lMax = Math.max(lMax, Math.abs(x[i] - g[i]));
          const p = softmax(g);
          const q = softmax(x);
          let d = 0;
          for (let i = 0; i < V; i++) if (p[i] > 0) d += p[i] * Math.log(p[i] / Math.max(q[i], 1e-300));
          kl[l] += d / n;
          // golden token, its membership in this GPU's top-k, the replica draw
          const want = (tokens[f * 12 + l] - 6 - l * V) | 0;
          const kth = Float32Array.from(x).sort()[V - k];
          if (x[want] >= kth) inTopK++;
          let best = want;
          if (T > 0 && k > 1) {
            let bs = -Infinity;
            let ws = -Infinity;
            for (let i = 0; i < V; i++) {
              if (x[i] < kth) continue;
              const sc = x[i] + T * gumbelRef(meta.seed, f, l, i);
              if (sc > bs) {
                bs = sc;
                best = i;
              }
              if (i === want) ws = sc;
            }
            if (best !== want) gap = Math.max(gap, bs - ws);
          } else {
            let bv = -Infinity;
            for (let i = 0; i < V; i++) if (x[i] > bv) [bv, best] = [x[i], i];
            if (best !== want) gap = Math.max(gap, bv - x[want]);
          }
          if (best === want) agree++;
        }
      }
      slot.release();
    }
  } finally {
    runner.destroy();
    df.setForced(null);
    engine.reset();
  }
  tf.snrDb = snr(sig, err);
  if (gLogits) {
    const kls = Array.from(kl);
    tf.logits = {
      maxAbsDiff: lMax,
      klPerLevel: kls,
      meanKl: kls.reduce((x, y) => x + y, 0) / NL,
      maxKl: Math.max(...kls),
      draws: n * NL,
      goldenInTopK: inTopK,
      replicaAgrees: agree,
      maxDisagreementGap: gap,
    };
  }
  const audioOk = tf.frame0Silent && tf.snrDb >= PARITY_TOLERANT_SNR_DB;
  const L = tf.logits;
  let grade: ParityGrade = 'failed';
  if (exact) grade = 'exact';
  else if (audioOk && (!L || (L.maxAbsDiff <= 0.05 && (L.replicaAgrees === L.draws || L.maxDisagreementGap <= 1e-3)))) grade = 'within-tolerance';
  else if (audioOk && (!L || (L.meanKl <= 1e-3 && L.goldenInTopK >= 0.99 * L.draws))) grade = 'distribution-level';
  return {golden: goldenUrl, frames: n, grade, pass: exact, freeRunning: fr, teacherForced: tf};
}
