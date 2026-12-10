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
 * Single-producer / single-consumer ring of interleaved stereo f32 audio
 * (L R L R ...), shared between the generator (main thread or Worker) and
 * the AudioWorklet. Two backings with the same counters:
 *
 *  - `SharedArrayBuffer` (needs cross-origin isolation, i.e. COOP/COEP
 *    headers; the dev server sends them): producer and consumer access the
 *    same memory; positions are published with Atomics. No messages, no
 *    allocation on the audio thread.
 *  - fallback (no isolation): the producer transfers each frame's
 *    Float32Array to the worklet over a MessagePort; the worklet queues the
 *    chunks and periodically reports how much it consumed (`PortRing`).
 *
 * Positions are counted in sample frames (one L+R pair) as wrapping int32;
 * `write - read` is the buffered amount (the difference stays correct
 * across a wrap). The slot of a position is `ringIndex(pos, capacity)`. With
 * a power-of-two capacity that is `pos & (capacity - 1)`, continuous across
 * the int32 wrap of the counters. Any other capacity does not divide 2^32,
 * so `pos mod capacity` jumps when the counters pass 2^31 (after 12.4 h at
 * 48 kHz): `AudioPlayer` therefore always allocates a power-of-two ring
 * (`ringCapacity`). Other capacities still work for shorter sessions.
 *
 * Header (Int32Array over the first 64 bytes), shared by both modes:
 *   [WRITE]      frames written by the producer
 *   [READ]       frames consumed (played or skipped) by the worklet
 *   [UNDERRUNS]  times the worklet ran dry while playing
 *   [STARVED]    frames of silence output because of underruns (while
 *                playing or rebuffering)
 *   [STATE]      worklet state: 0 idle, 1 buffering, 2 playing, 3 rebuffering
 *                (after an underrun)
 *   [PLAYED]     frames of real audio output
 *   [FLUSH]      producer sets 1 to drop what was buffered at the time of the
 *                flush (up to FLUSH_POS); the worklet applies and clears it.
 *                Frames written after the flush are kept, even if the
 *                worklet applies it late (e.g. AudioContext suspended).
 *   [FLUSH_POS]  WRITE at the time of the last flush
 *   [PEAK]       peak |sample| played since the worklet's last stats
 *                report, in 1e-6 units (diagnostics)
 */

export const RING_HEADER_INTS = 16;
export const H = {
  WRITE: 0,
  READ: 1,
  UNDERRUNS: 2,
  STARVED: 3,
  STATE: 4,
  PLAYED: 5,
  FLUSH: 6,
  PEAK: 7,
  FLUSH_POS: 8,
} as const;

/** Rounds a ring capacity (sample frames) up to a power of two. */
export function ringCapacity(frames: number): number {
  let c = 1;
  while (c < frames) c *= 2;
  return c;
}

/**
 * Slot of position `pos` (wrapping int32). Continuous across the counter
 * wrap only for a power-of-two capacity (see the file comment).
 */
export function ringIndex(pos: number, capacity: number): number {
  return (capacity & (capacity - 1)) === 0 ? pos & (capacity - 1) : ((pos % capacity) + capacity) % capacity;
}

/**
 * Consumer side of the shared ring (the worklet's `take`): copies `n` frames
 * starting at position `read` into L / R from `at`, as clamp(gain * x, -1, 1);
 * returns the peak |output|. Does not advance READ.
 */
export function copyFromRing(data: Float32Array, capacity: number, read: number, n: number, gain: number, L: Float32Array, R: Float32Array, at: number): number {
  let peak = 0;
  let idx = ringIndex(read, capacity);
  for (let i = 0; i < n; i++) {
    const l = Math.max(-1, Math.min(1, gain * data[2 * idx]));
    const r = Math.max(-1, Math.min(1, gain * data[2 * idx + 1]));
    L[at + i] = l;
    R[at + i] = r;
    const a = Math.max(Math.abs(l), Math.abs(r));
    if (a > peak) peak = a;
    if (++idx === capacity) idx = 0;
  }
  return peak;
}

/**
 * Consumer side of a flush: if the producer requested one, drops what was
 * buffered at that time (READ = FLUSH_POS unless READ is already past it).
 * Returns true if a flush was applied.
 */
export function applyFlush(h: Int32Array): boolean {
  if (!Atomics.exchange(h, H.FLUSH, 0)) return false;
  const pos = Atomics.load(h, H.FLUSH_POS);
  const read = Atomics.load(h, H.READ);
  if (((pos - read) | 0) > 0) Atomics.store(h, H.READ, pos);
  return true;
}

export const PLAYER_STATE = ['idle', 'buffering', 'playing', 'rebuffering'] as const;
export type PlayerState = (typeof PLAYER_STATE)[number];

/** Consumer-side statistics (identical in both modes). */
export interface PlayerStats {
  state: PlayerState;
  /** Frames (sample pairs) buffered and not yet played. */
  bufferedSamples: number;
  underruns: number;
  starvedSamples: number;
  playedSamples: number;
  /** Peak |sample| played during the last stats interval (~50 ms). */
  peak: number;
}

/** Producer interface used by the engine stream. */
export interface AudioSink {
  /** Appends interleaved stereo samples (length = 2 * frames). */
  write(interleaved: Float32Array): void;
  /** Sample frames written but not yet consumed by the player. */
  buffered(): number;
  /** Drops everything buffered (e.g. after reset). */
  flush(): void;
  /** Free space in sample frames. */
  free(): number;
}

/** Shared-memory ring (both ends hold an instance over the same SAB). */
export class SharedAudioRing implements AudioSink {
  readonly header: Int32Array;
  readonly data: Float32Array;
  readonly capacity: number;

  constructor(readonly sab: SharedArrayBuffer) {
    this.header = new Int32Array(sab, 0, RING_HEADER_INTS);
    this.data = new Float32Array(sab, RING_HEADER_INTS * 4);
    this.capacity = this.data.length / 2;
  }

  /**
   * A ring of `capacityFrames` sample frames. Pass a power of two
   * (`ringCapacity(n)`) for sessions longer than 12 h (see the file comment).
   */
  static create(capacityFrames: number): SharedAudioRing {
    return new SharedAudioRing(new SharedArrayBuffer(RING_HEADER_INTS * 4 + capacityFrames * 8));
  }

  static get available(): boolean {
    return typeof SharedArrayBuffer !== 'undefined' && (globalThis as {crossOriginIsolated?: boolean}).crossOriginIsolated === true;
  }

  /** Buffered and not flushed (a pending flush already counts as applied). */
  buffered(): number {
    const h = this.header;
    const w = Atomics.load(h, H.WRITE);
    let r = Atomics.load(h, H.READ);
    if (Atomics.load(h, H.FLUSH)) {
      const p = Atomics.load(h, H.FLUSH_POS);
      if (((p - r) | 0) > 0) r = p;
    }
    return (w - r) | 0;
  }

  /** Free space; frames still held by a pending flush are not reusable yet. */
  free(): number {
    return this.capacity - ((Atomics.load(this.header, H.WRITE) - Atomics.load(this.header, H.READ)) | 0);
  }

  write(x: Float32Array): void {
    const n = x.length >> 1;
    if (n > this.free()) throw new Error(`SharedAudioRing overflow: ${n} > ${this.free()} free`);
    const w = Atomics.load(this.header, H.WRITE);
    const start = ringIndex(w, this.capacity);
    const first = Math.min(n, this.capacity - start);
    this.data.set(x.subarray(0, 2 * first), 2 * start);
    if (first < n) this.data.set(x.subarray(2 * first), 0);
    Atomics.store(this.header, H.WRITE, (w + n) | 0);
  }

  /** Drops what is buffered now; frames written afterwards are kept. */
  flush(): void {
    Atomics.store(this.header, H.FLUSH_POS, Atomics.load(this.header, H.WRITE));
    Atomics.store(this.header, H.FLUSH, 1);
  }

  stats(): PlayerStats {
    const h = this.header;
    return {
      state: PLAYER_STATE[Atomics.load(h, H.STATE)] ?? 'idle',
      bufferedSamples: this.buffered(),
      underruns: Atomics.load(h, H.UNDERRUNS),
      starvedSamples: Atomics.load(h, H.STARVED),
      playedSamples: Atomics.load(h, H.PLAYED),
      peak: Atomics.load(h, H.PEAK) / 1e6,
    };
  }
}

/** Messages on the fallback port (producer <-> worklet). */
export type PortRingMessage =
  | {type: 'audio'; data: Float32Array}
  | {type: 'flush'; epoch: number}
  | {type: 'consumed'; read: number; epoch: number; stats: PlayerStats};

/** Producer end of the MessagePort fallback. */
export class PortRing implements AudioSink {
  private written = 0;
  private read = 0;
  /** Flush epoch: 'consumed' reports from before the last flush are ignored. */
  private epoch = 0;
  last: PlayerStats | null = null;

  constructor(readonly port: MessagePort, readonly capacity: number) {
    port.onmessage = (e: MessageEvent<PortRingMessage>) => this.onMessage(e.data);
  }

  /** Handles a worklet report (exposed for tests). */
  onMessage(d: PortRingMessage): void {
    if (d.type !== 'consumed') return;
    this.last = d.stats;
    // A report sent before the worklet saw our last flush describes the old
    // queue (its read position would overstate buffered()).
    if (d.epoch === this.epoch) this.read = d.read;
  }

  buffered(): number {
    return (this.written - this.read) | 0;
  }

  free(): number {
    return this.capacity - this.buffered();
  }

  write(x: Float32Array): void {
    // The chunk is transferred: the caller must not reuse `x`. Its length
    // is read first: transferring detaches the buffer (length becomes 0).
    const frames = x.length >> 1;
    this.port.postMessage({type: 'audio', data: x} satisfies PortRingMessage, [x.buffer]);
    this.written = (this.written + frames) | 0;
  }

  flush(): void {
    this.epoch = (this.epoch + 1) | 0;
    this.port.postMessage({type: 'flush', epoch: this.epoch} satisfies PortRingMessage);
    this.read = this.written; // the worklet drops its queue (and sets READ = its WRITE)
  }
}
