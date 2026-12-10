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

/** CPU-only tests of the engine's conditioning state and the audio ring. */

import {ConditioningState} from '../../src/engine/controls.js';
import {H, SharedAudioRing} from '../../src/engine/ring.js';
import {assert, expectEqual, test} from '../../src/testing/index.js';

test('engine controls: live keys give onset on the next frame, held after, off on release; taps and drum hits last one frame', async () => {
  const c = new ConditioningState();
  let x = c.next();
  assert(x.notes === null && x.style === null && x.drums === -1, 'defaults: everything masked');
  assert(x.cfgMusiccoca === 3 && x.cfgNotes === 1 && x.cfgDrums === 1, 'default CFG 3/1/1');
  c.pianoroll.noteOn(60);
  c.pianoroll.noteOn(64);
  const notes = (): number[] => Array.from(c.next().notes!);
  let s = notes();
  assert(s[60] === 2 && s[64] === 2 && s[61] === 0, 'onset frame');
  s = notes();
  assert(s[60] === 1 && s[64] === 1, 'held frame');
  c.pianoroll.noteOff(64);
  s = notes();
  assert(s[60] === 1 && s[64] === 0, 'released');
  // Tap within one frame: one onset frame, then off.
  c.pianoroll.noteOn(67);
  c.pianoroll.noteOff(67);
  assert(c.next().notes![67] === 2, 'tap onset');
  assert(c.next().notes![67] === 0, 'tap released');
  // Re-press of a held note re-triggers an onset.
  c.pianoroll.noteOn(60);
  assert(c.next().notes![60] === 2, 're-onset');
  c.setDrums(0);
  c.drumHit();
  assert(c.next().drums === 1, 'drum hit');
  assert(c.next().drums === 0, 'drum hit lasts one frame');
  c.setStyle([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  expectEqual(c.next().style!, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 'style');
  c.pianoroll.setNotes(null);
  assert(c.next().notes === null, 'masked again');
  let threw = false;
  try {
    c.setStyle([1, 2]);
  } catch {
    threw = true;
  }
  assert(threw, 'bad style length must throw');
});

test('engine ring: SharedArrayBuffer ring wraps, counts and flushes', async () => {
  if (!SharedAudioRing.available) {
    // Not cross-origin isolated: nothing to test here (PortRing is used).
    return;
  }
  const r = SharedAudioRing.create(10);
  const frame = (n: number, v: number) => Float32Array.from({length: 2 * n}, (_, i) => v + i);
  r.write(frame(6, 0));
  assert(r.buffered() === 6 && r.free() === 4, 'buffered after write');
  Atomics.store(r.header, H.READ, 5); // consumer read 5 frames
  r.write(frame(8, 100)); // wraps: slots 6..9 then 0..3
  assert(r.buffered() === 9, `buffered ${r.buffered()}`);
  expectEqual(r.data.subarray(12, 20), frame(4, 100), 'tail part');
  expectEqual(r.data.subarray(0, 8), frame(4, 108), 'wrapped part');
  let threw = false;
  try {
    r.write(frame(2, 0));
  } catch {
    threw = true;
  }
  assert(threw, 'overflow must throw');
  r.flush();
  assert(Atomics.load(r.header, H.FLUSH) === 1, 'flush flag');
});
