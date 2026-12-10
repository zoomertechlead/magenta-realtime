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
 * Conditioning token ids (CPU side): a port of `build_cond_tokens` and
 * `discretize_cfg` from web/tools/depthformer_golden.py (section 2).
 *
 *   position  count  meaning (raw value)                token = raw + offset
 *   0..11     12     MusicCoCa RVQ tokens [0, 1023]      raw + 7  (-1 -> 6)
 *   12..139   128    pianoroll per MIDI pitch            raw + 7  (-1 -> 6)
 *                    (-1 masked, 0 off, 1 held, 2 onset, 3 either)
 *   140       1      drums: -1 masked, 0 none, 1 hit     raw + 7
 *   141..142  2      CFG bins (musiccoca, notes)         bin + 6
 *   143       1      CFG bin (drums)                     bin + 6
 *
 * CFG: bin = round_half_even((clamp(v, min, min + step * max_bin) - min) /
 * step) in float64 (Python `round`), then clamped to [0, max_bin]. JS numbers
 * are float64, so the arithmetic is identical; `roundHalfEven` replicates
 * Python's tie rule. Segment layout, offsets and CFG constants are read from
 * the bundle meta (`meta.conditioning`); nothing is hardcoded.
 */

import type {CondMeta} from './meta.js';

export interface Conditioning {
  /** 12 MusicCoCa tokens in [0, 1024), or null/undefined (all masked). */
  style?: ArrayLike<number> | null;
  /** 128 pianoroll states in {-1, 0, 1, 2, 3}, or null/undefined (all masked). */
  notes?: ArrayLike<number> | null;
  /** -1 (masked, default), 0 or 1. */
  drums?: number;
  /** CFG scales (defaults 3.0, 1.0, 1.0 as in the golden model). */
  cfgMusiccoca?: number;
  cfgNotes?: number;
  cfgDrums?: number;
}

/** Python 3 `round(x)` for a finite float64 (ties to even). */
export function roundHalfEven(x: number): number {
  const f = Math.floor(x);
  const d = x - f; // exact for finite doubles
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

/** `discretize_cfg` of the golden model. */
export function discretizeCfg(value: number, step: number, maxBin: number, minValue = -1.0): number {
  const maxValue = minValue + step * maxBin;
  const clamped = Math.max(minValue, Math.min(maxValue, value));
  return Math.max(0, Math.min(maxBin, roundHalfEven((clamped - minValue) / step)));
}

function segment(meta: CondMeta, name: string) {
  const s = meta.segments.find((x) => x.name === name);
  if (!s) throw new Error(`conditioning meta has no segment "${name}"`);
  return s;
}

/**
 * The model's input ids (int32[num_tokens], 144 for mrt2_small) from raw
 * conditioning. Writes into `out` if given (no allocation).
 */
export function buildCondTokens(meta: CondMeta, c: Conditioning = {}, out?: Int32Array): Int32Array {
  const res = out ?? new Int32Array(meta.num_tokens);
  if (res.length !== meta.num_tokens) throw new Error(`buildCondTokens: out must have ${meta.num_tokens} entries`);
  const style = segment(meta, 'musiccoca');
  const piano = segment(meta, 'pianoroll');
  const drums = segment(meta, 'drums');
  const cfgMn = segment(meta, 'cfg_musiccoca_notes');
  const cfgDr = segment(meta, 'cfg_drums');
  const fill = (seg: typeof style, src: ArrayLike<number> | null | undefined, what: string) => {
    if (src && src.length !== seg.count) throw new Error(`buildCondTokens: ${what} must have ${seg.count} entries, got ${src.length}`);
    for (let i = 0; i < seg.count; i++) {
      const raw = src ? Math.trunc(src[i]) : -1;
      res[seg.start + i] = raw + seg.token_offset;
    }
  };
  fill(style, c.style, 'style');
  fill(piano, c.notes, 'notes');
  if (drums.count !== 1) throw new Error('buildCondTokens: expected one drums channel');
  res[drums.start] = Math.trunc(c.drums ?? -1) + drums.token_offset;
  const d = meta.cfg_discretization;
  const mn = d.cfg_musiccoca_notes;
  const dr = d.cfg_drums;
  res[cfgMn.start] = discretizeCfg(c.cfgMusiccoca ?? 3.0, mn.step, mn.max_bin, mn.min) + cfgMn.token_offset;
  res[cfgMn.start + 1] = discretizeCfg(c.cfgNotes ?? 1.0, mn.step, mn.max_bin, mn.min) + cfgMn.token_offset;
  res[cfgDr.start] = discretizeCfg(c.cfgDrums ?? 1.0, dr.step, dr.max_bin, dr.min) + cfgDr.token_offset;
  return res;
}
