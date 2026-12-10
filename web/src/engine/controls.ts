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
 * CPU-side conditioning state of the engine: style tokens, pianoroll (with
 * onset/held tracking for live playing), drums and CFG scales. Turned into a
 * `Conditioning` once per submitted frame by `ConditioningState.next()`,
 * which reuses its arrays (no allocation per frame).
 *
 * Pianoroll states (golden section 2): -1 masked, 0 off, 1 held, 2 onset,
 * 3 on with freedom. Three modes:
 *  - 'masked'   all 128 pitches -1 (the model is free; the default, as in
 *               the Python system when no notes are given);
 *  - 'keys'     live playing: `noteOn(p)` gives state 2 (onset) on the next
 *               frame and 1 (held) on later frames until `noteOff(p)`; other
 *               pitches are 0 (off). A tap shorter than a frame still yields
 *               one onset frame.
 *  - 'explicit' a caller-provided 128-state array used verbatim every frame
 *               (`setNotes(states)`), e.g. to replay a recorded pianoroll.
 * Drums: -1 masked, 0 none, 1 hit, plus `drumHit()` = 1 for the next frame
 * only.
 */

import type {Conditioning} from '../depthformer/cond.js';

export const NUM_PITCHES = 128;
export const NUM_STYLE_TOKENS = 12;

export type NotesMode = 'masked' | 'keys' | 'explicit';

export interface CfgScales {
  /** Style (MusicCoCa) guidance; default 3.0. */
  musiccoca?: number;
  /** Notes guidance; default 1.0. */
  notes?: number;
  /** Drums guidance; default 1.0. */
  drums?: number;
}

export class Pianoroll {
  mode: NotesMode = 'masked';
  private readonly held = new Uint8Array(NUM_PITCHES);
  private readonly onset = new Uint8Array(NUM_PITCHES);
  private readonly explicit = new Int32Array(NUM_PITCHES).fill(-1);

  noteOn(pitch: number): void {
    const p = checkPitch(pitch);
    this.mode = 'keys';
    this.held[p] = 1;
    this.onset[p] = 1;
  }

  noteOff(pitch: number): void {
    this.held[checkPitch(pitch)] = 0;
  }

  allNotesOff(): void {
    this.held.fill(0);
    this.onset.fill(0);
  }

  /** null -> masked; array of 128 states -> explicit. */
  setNotes(states: ArrayLike<number> | null): void {
    if (!states) {
      this.mode = 'masked';
      this.allNotesOff();
      return;
    }
    if (states.length !== NUM_PITCHES) throw new Error(`setNotes: need ${NUM_PITCHES} states, got ${states.length}`);
    for (let i = 0; i < NUM_PITCHES; i++) {
      const v = Math.trunc(states[i]);
      if (v < -1 || v > 3) throw new Error(`setNotes: state ${v} at pitch ${i} not in [-1, 3]`);
      this.explicit[i] = v;
    }
    this.mode = 'explicit';
  }

  /** Switches to live-keys mode without pressing anything (all pitches off). */
  useKeys(): void {
    if (this.mode !== 'keys') {
      this.allNotesOff();
      this.mode = 'keys';
    }
  }

  /** Pitches currently held in keys mode. */
  heldPitches(): number[] {
    const out: number[] = [];
    for (let p = 0; p < NUM_PITCHES; p++) if (this.held[p]) out.push(p);
    return out;
  }

  /** The states for the next frame (consumes pending onsets) or null if masked. */
  next(out: Int32Array): Int32Array | null {
    if (this.mode === 'masked') return null;
    if (this.mode === 'explicit') {
      out.set(this.explicit);
      return out;
    }
    for (let p = 0; p < NUM_PITCHES; p++) {
      out[p] = this.onset[p] ? 2 : this.held[p] ? 1 : 0;
      this.onset[p] = 0;
    }
    return out;
  }
}

function checkPitch(p: number): number {
  const i = Math.trunc(p);
  if (!(i >= 0 && i < NUM_PITCHES)) throw new Error(`pitch ${p} not in [0, 127]`);
  return i;
}

/** Everything that becomes the 144 conditioning ids of a frame. */
export class ConditioningState {
  readonly pianoroll = new Pianoroll();
  private readonly style = new Int32Array(NUM_STYLE_TOKENS).fill(-1);
  private styleMasked = true;
  drums = -1;
  private hitPending = false;
  cfg: Required<CfgScales> = {musiccoca: 3.0, notes: 1.0, drums: 1.0};
  private readonly notesOut = new Int32Array(NUM_PITCHES);
  private readonly cond: Conditioning = {};

  /** 12 raw MusicCoCa tokens in [0, 1024) (-1 entries are masked), or null = masked. */
  setStyle(tokens: ArrayLike<number> | null): void {
    if (!tokens) {
      this.styleMasked = true;
      return;
    }
    if (tokens.length !== NUM_STYLE_TOKENS) throw new Error(`setStyle: need ${NUM_STYLE_TOKENS} tokens, got ${tokens.length}`);
    for (let i = 0; i < NUM_STYLE_TOKENS; i++) {
      const v = Math.trunc(tokens[i]);
      if (v < -1 || v > 1023) throw new Error(`setStyle: token ${v} not in [-1, 1023]`);
      this.style[i] = v;
    }
    this.styleMasked = false;
  }

  /** -1 masked, 0 none, 1 hit (every frame). */
  setDrums(state: number): void {
    const v = Math.trunc(state);
    if (v < -1 || v > 1) throw new Error(`setDrums: ${state} not in {-1, 0, 1}`);
    this.drums = v;
  }

  /** A drum hit (state 1) on the next frame only. */
  drumHit(): void {
    this.hitPending = true;
  }

  setCfg(c: CfgScales): void {
    for (const k of ['musiccoca', 'notes', 'drums'] as const) {
      const v = c[k];
      if (v !== undefined) {
        if (!Number.isFinite(v)) throw new Error(`setCfg: ${k} = ${v}`);
        this.cfg[k] = v;
      }
    }
  }

  /** The conditioning of the next frame (one reused object). */
  next(): Conditioning {
    const c = this.cond;
    c.style = this.styleMasked ? null : this.style;
    c.notes = this.pianoroll.next(this.notesOut);
    c.drums = this.hitPending ? 1 : this.drums;
    this.hitPending = false;
    c.cfgMusiccoca = this.cfg.musiccoca;
    c.cfgNotes = this.cfg.notes;
    c.cfgDrums = this.cfg.drums;
    return c;
  }
}
