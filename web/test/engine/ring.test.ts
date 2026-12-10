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
 * Audio ring (CPU only, no GPU work): the producer (SharedAudioRing.write)
 * and the worklet's consumer path (copyFromRing / applyFlush, the code
 * player-worklet.ts runs) across the wrap of the int32 position counters,
 * which happens after 2^32 sample frames (~24.9 h at 48 kHz); flush
 * semantics; the MessagePort fallback's flush epoch.
 */

import {H, PortRing, SharedAudioRing, applyFlush, copyFromRing, ringCapacity, type PlayerStats} from '../../src/engine/ring.js';
import {SAMPLES_PER_FRAME} from '../../src/engine/engine.js';
import {assert, test} from '../../src/testing/index.js';

/** Consumes n frames like the worklet: copy, then advance READ. */
function consume(r: SharedAudioRing, n: number): {L: Float32Array; R: Float32Array} {
  const L = new Float32Array(n);
  const R = new Float32Array(n);
  copyFromRing(r.data, r.capacity, Atomics.load(r.header, H.READ), n, 1, L, R, 0);
  Atomics.store(r.header, H.READ, (Atomics.load(r.header, H.READ) + n) | 0);
  return {L, R};
}

/** Frame k of a test signal: L = (k % 1000) / 1000, R = -L (exact in f32 after * 1). */
const sig = (k: number) => (k % 1000) / 1000;

test('audio ring: continuous across the 2^32 wrap of the position counters (default player capacity)', async () => {
  // What AudioPlayer allocates for its default 150 frames (rounded up to a power of two).
  const ring = SharedAudioRing.create(ringCapacity(150 * SAMPLES_PER_FRAME));
  assert(ring.capacity === ringCapacity(150 * SAMPLES_PER_FRAME) && (ring.capacity & (ring.capacity - 1)) === 0, `capacity ${ring.capacity} is a power of two`);
  assert(ring.capacity >= 150 * SAMPLES_PER_FRAME, 'capacity not smaller than requested');
  // Start just below the int32 wrap (2^31 - 1 -> -2^31), i.e. the 2^32 period of the counters.
  const start = 0x7fffffff - 5 * SAMPLES_PER_FRAME - 77;
  Atomics.store(ring.header, H.WRITE, start);
  Atomics.store(ring.header, H.READ, start);
  let produced = 0;
  let consumed = 0;
  let wrong = 0;
  const frames = 12; // crosses the wrap in the middle
  while (consumed < frames * SAMPLES_PER_FRAME) {
    while (produced < frames * SAMPLES_PER_FRAME && ring.free() >= SAMPLES_PER_FRAME && ring.buffered() < 3 * SAMPLES_PER_FRAME) {
      const x = new Float32Array(2 * SAMPLES_PER_FRAME);
      for (let i = 0; i < SAMPLES_PER_FRAME; i++) {
        x[2 * i] = sig(produced + i);
        x[2 * i + 1] = -sig(produced + i);
      }
      ring.write(x);
      produced += SAMPLES_PER_FRAME;
    }
    const n = Math.min(128, ring.buffered());
    const {L, R} = consume(ring, n);
    for (let i = 0; i < n; i++) if (L[i] !== Math.fround(sig(consumed + i)) || R[i] !== -Math.fround(sig(consumed + i))) wrong++;
    consumed += n;
  }
  const end = Atomics.load(ring.header, H.READ);
  assert(end < 0 && start > 0, `the read counter wrapped (start ${start}, end ${end})`);
  assert(ring.buffered() === 0, `buffered ${ring.buffered()} at the end`);
  assert(wrong === 0, `${wrong} wrong samples across the counter wrap`);
});

test('audio ring: flush drops only what was buffered at the flush, even if the consumer applies it late', async () => {
  const ring = SharedAudioRing.create(8 * SAMPLES_PER_FRAME);
  const frame = (v: number) => new Float32Array(2 * SAMPLES_PER_FRAME).fill(v);
  ring.write(frame(0.1));
  ring.write(frame(0.2));
  ring.flush(); // e.g. reset() while the AudioContext is suspended
  assert(ring.buffered() === 0, `pending flush counts as applied for the producer (buffered ${ring.buffered()})`);
  ring.write(frame(0.3)); // the first frame of the new stream, written before the worklet runs
  assert(ring.buffered() === SAMPLES_PER_FRAME, `one new frame buffered (${ring.buffered()})`);
  assert(applyFlush(ring.header), 'flush applied by the consumer');
  assert(!applyFlush(ring.header), 'flush applied once');
  assert(ring.buffered() === SAMPLES_PER_FRAME, `new frame kept after the flush (${ring.buffered()})`);
  const {L} = consume(ring, SAMPLES_PER_FRAME);
  assert(L.every((x) => x === Math.fround(0.3)), `consumer plays the post-flush frame (got ${L[0]})`);
  // A flush with the consumer already past FLUSH_POS does not move READ back.
  ring.write(frame(0.4));
  ring.flush();
  consume(ring, SAMPLES_PER_FRAME);
  const r = Atomics.load(ring.header, H.READ);
  applyFlush(ring.header);
  assert(Atomics.load(ring.header, H.READ) === r, 'READ never moves backwards');
});

test('audio ring (MessagePort fallback): a consumed report from before a flush does not overstate buffered()', async () => {
  const ch = new MessageChannel();
  const ring = new PortRing(ch.port1, 8 * SAMPLES_PER_FRAME);
  try {
    const stats: PlayerStats = {state: 'playing', bufferedSamples: 0, underruns: 0, starvedSamples: 0, playedSamples: 0, peak: 0};
    ring.write(new Float32Array(2 * SAMPLES_PER_FRAME));
    ring.write(new Float32Array(2 * SAMPLES_PER_FRAME));
    ring.flush();
    assert(ring.buffered() === 0, `buffered ${ring.buffered()} after flush`);
    ring.onMessage({type: 'consumed', read: 100, epoch: 0, stats}); // stale: sent before the worklet saw the flush
    assert(ring.buffered() === 0, `stale report ignored (buffered ${ring.buffered()})`);
    ring.write(new Float32Array(2 * SAMPLES_PER_FRAME));
    ring.onMessage({type: 'consumed', read: 2 * SAMPLES_PER_FRAME + 128, epoch: 1, stats});
    assert(ring.buffered() === SAMPLES_PER_FRAME - 128, `current report applied (buffered ${ring.buffered()})`);
  } finally {
    ch.port1.close();
    ch.port2.close();
  }
});
