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
 * `write - read` is the buffered amount (valid for 12 h at 48 kHz between
 * wraps, and the difference stays correct across a wrap).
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
 *   [FLUSH]      producer sets 1 to drop everything buffered; worklet clears it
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
} as const;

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

  static create(capacityFrames: number): SharedAudioRing {
    return new SharedAudioRing(new SharedArrayBuffer(RING_HEADER_INTS * 4 + capacityFrames * 8));
  }

  static get available(): boolean {
    return typeof SharedArrayBuffer !== 'undefined' && (globalThis as {crossOriginIsolated?: boolean}).crossOriginIsolated === true;
  }

  buffered(): number {
    return (Atomics.load(this.header, H.WRITE) - Atomics.load(this.header, H.READ)) | 0;
  }

  free(): number {
    return this.capacity - this.buffered();
  }

  write(x: Float32Array): void {
    const n = x.length >> 1;
    if (n > this.free()) throw new Error(`SharedAudioRing overflow: ${n} > ${this.free()} free`);
    const w = Atomics.load(this.header, H.WRITE);
    const start = ((w % this.capacity) + this.capacity) % this.capacity;
    const first = Math.min(n, this.capacity - start);
    this.data.set(x.subarray(0, 2 * first), 2 * start);
    if (first < n) this.data.set(x.subarray(2 * first), 0);
    Atomics.store(this.header, H.WRITE, (w + n) | 0);
  }

  flush(): void {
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
  | {type: 'flush'}
  | {type: 'consumed'; read: number; stats: PlayerStats};

/** Producer end of the MessagePort fallback. */
export class PortRing implements AudioSink {
  private written = 0;
  private read = 0;
  last: PlayerStats | null = null;

  constructor(readonly port: MessagePort, readonly capacity: number) {
    port.onmessage = (e: MessageEvent<PortRingMessage>) => {
      if (e.data.type === 'consumed') {
        this.read = e.data.read;
        this.last = e.data.stats;
      }
    };
  }

  buffered(): number {
    return (this.written - this.read) | 0;
  }

  free(): number {
    return this.capacity - this.buffered();
  }

  write(x: Float32Array): void {
    // The chunk is transferred: the caller must not reuse `x`.
    this.port.postMessage({type: 'audio', data: x} satisfies PortRingMessage, [x.buffer]);
    this.written = (this.written + (x.length >> 1)) | 0;
  }

  flush(): void {
    this.port.postMessage({type: 'flush'} satisfies PortRingMessage);
    this.read = this.written; // the worklet drops its queue
  }
}
