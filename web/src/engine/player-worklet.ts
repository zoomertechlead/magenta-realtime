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
 * AudioWorklet processor 'mrt-player' (built separately into
 * dist/engine/player-worklet.js; loaded by AudioPlayer). Plays interleaved
 * stereo from a SharedAudioRing or from chunks received on a MessagePort.
 *
 * States: idle (outputs silence, counts nothing) -> `start` -> buffering
 * (silence until `startSamples` are buffered) -> playing. Running dry while
 * playing is an underrun: the underrun counter increments, the missing
 * samples are output as silence and the processor goes to rebuffering
 * (silence until `startSamples` are available again), so every played
 * stretch is continuous audio. All silence output while playing or
 * rebuffering is counted (`starved`), so the counters say exactly how many
 * dropouts there were and how much silence was inserted. A flush (stream
 * reset) is a deliberate discontinuity: it returns to buffering without
 * counting an underrun.
 *
 * Output = clamp(gain * x, -1, 1): the codec's float output is scaled like
 * the Python system's int16 conversion (gain 0.5, `EngineInfo.outputGain`).
 * The generator runs at 48 kHz; the AudioContext is created at 48 kHz (the
 * browser resamples to the device if needed).
 */

import {H, PLAYER_STATE, RING_HEADER_INTS, type PlayerStats, type PortRingMessage} from './ring.js';

declare const sampleRate: number;
declare class AudioWorkletProcessor {
  readonly port: MessagePort;
  constructor(options?: unknown);
}
declare function registerProcessor(name: string, ctor: unknown): void;

interface ProcessorOptions {
  sab: SharedArrayBuffer | null;
  startSamples: number;
  gain: number;
  statsIntervalSamples: number;
}

type ControlMessage =
  | {type: 'start'; startSamples?: number}
  | {type: 'stop'}
  | {type: 'port'; port: MessagePort}
  | {type: 'config'; startSamples?: number; gain?: number};

class MrtPlayer extends AudioWorkletProcessor {
  private readonly header: Int32Array;
  private readonly data: Float32Array | null;
  private readonly capacity: number;
  // Fallback queue (MessagePort mode).
  private readonly chunks: Float32Array[] = [];
  private chunkPos = 0;
  private queued = 0;
  private dataPort: MessagePort | null = null;
  private startSamples: number;
  private gain: number;
  private readonly statsInterval: number;
  private sinceStats = 0;

  constructor(options: {processorOptions: ProcessorOptions}) {
    super(options);
    const o = options.processorOptions;
    if (o.sab) {
      this.header = new Int32Array(o.sab, 0, RING_HEADER_INTS);
      this.data = new Float32Array(o.sab, RING_HEADER_INTS * 4);
      this.capacity = this.data.length / 2;
    } else {
      this.header = new Int32Array(RING_HEADER_INTS);
      this.data = null;
      this.capacity = 0;
    }
    this.startSamples = o.startSamples;
    this.gain = o.gain;
    this.statsInterval = o.statsIntervalSamples;
    this.port.onmessage = (e: MessageEvent<ControlMessage>) => this.onControl(e.data);
  }

  private onControl(m: ControlMessage): void {
    const h = this.header;
    if (m.type === 'start') {
      if (m.startSamples !== undefined) this.startSamples = m.startSamples;
      Atomics.store(h, H.STATE, 1);
    } else if (m.type === 'stop') {
      Atomics.store(h, H.STATE, 0);
      this.dropAll();
    } else if (m.type === 'config') {
      if (m.startSamples !== undefined) this.startSamples = m.startSamples;
      if (m.gain !== undefined) this.gain = m.gain;
    } else if (m.type === 'port') {
      this.dataPort = m.port;
      m.port.onmessage = (e: MessageEvent<PortRingMessage>) => {
        const d = e.data;
        if (d.type === 'audio') {
          this.chunks.push(d.data);
          this.queued += d.data.length >> 1;
          Atomics.store(h, H.WRITE, (Atomics.load(h, H.WRITE) + (d.data.length >> 1)) | 0);
        } else if (d.type === 'flush') {
          this.dropAll();
        }
      };
    }
  }

  private available(): number {
    const h = this.header;
    return (Atomics.load(h, H.WRITE) - Atomics.load(h, H.READ)) | 0;
  }

  private dropAll(): void {
    const h = this.header;
    Atomics.store(h, H.READ, Atomics.load(h, H.WRITE));
    if (Atomics.load(h, H.STATE) >= 2) Atomics.store(h, H.STATE, 1);
    this.chunks.length = 0;
    this.chunkPos = 0;
    this.queued = 0;
  }

  /** Copies n frames into L/R starting at output offset `at`; returns peak. */
  private take(L: Float32Array, R: Float32Array, at: number, n: number): number {
    const h = this.header;
    const g = this.gain;
    let peak = 0;
    if (this.data) {
      const r = Atomics.load(h, H.READ);
      const cap = this.capacity;
      let idx = ((r % cap) + cap) % cap;
      const d = this.data;
      for (let i = 0; i < n; i++) {
        const l = Math.max(-1, Math.min(1, g * d[2 * idx]));
        const rr = Math.max(-1, Math.min(1, g * d[2 * idx + 1]));
        L[at + i] = l;
        R[at + i] = rr;
        const a = Math.max(Math.abs(l), Math.abs(rr));
        if (a > peak) peak = a;
        if (++idx === cap) idx = 0;
      }
    } else {
      let i = 0;
      while (i < n) {
        const c = this.chunks[0];
        const m = Math.min(n - i, (c.length >> 1) - this.chunkPos);
        for (let j = 0; j < m; j++) {
          const l = Math.max(-1, Math.min(1, g * c[2 * (this.chunkPos + j)]));
          const rr = Math.max(-1, Math.min(1, g * c[2 * (this.chunkPos + j) + 1]));
          L[at + i + j] = l;
          R[at + i + j] = rr;
          const a = Math.max(Math.abs(l), Math.abs(rr));
          if (a > peak) peak = a;
        }
        i += m;
        this.chunkPos += m;
        if (this.chunkPos === c.length >> 1) {
          this.chunks.shift();
          this.chunkPos = 0;
        }
      }
      this.queued -= n;
    }
    Atomics.store(h, H.READ, (Atomics.load(h, H.READ) + n) | 0);
    return peak;
  }

  process(_inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    const out = outputs[0];
    const L = out[0];
    const R = out[1] ?? out[0];
    const n = L.length;
    const h = this.header;
    if (Atomics.load(h, H.FLUSH)) {
      this.dropAll();
      Atomics.store(h, H.FLUSH, 0);
    }
    let state = Atomics.load(h, H.STATE);
    let wrote = 0;
    let peak = 0;
    if ((state === 1 || state === 3) && this.available() >= Math.max(this.startSamples, 1)) {
      state = 2;
      Atomics.store(h, H.STATE, 2);
    }
    if (state === 2) {
      const avail = this.available();
      wrote = Math.min(n, avail);
      if (wrote > 0) peak = this.take(L, R, 0, wrote);
      Atomics.add(h, H.PLAYED, wrote);
      if (wrote < n) {
        Atomics.add(h, H.UNDERRUNS, 1);
        Atomics.add(h, H.STARVED, n - wrote);
        Atomics.store(h, H.STATE, 3);
      }
    } else if (state === 3) {
      // Recovering from an underrun: this quantum is inserted silence.
      Atomics.add(h, H.STARVED, n);
    }
    for (let i = wrote; i < n; i++) {
      L[i] = 0;
      if (R !== L) R[i] = 0;
    }
    if (out.length > 2) for (let c = 2; c < out.length; c++) out[c].fill(0);
    const p = Math.round(peak * 1e6);
    if (p > Atomics.load(h, H.PEAK)) Atomics.store(h, H.PEAK, p);
    this.sinceStats += n;
    if (this.sinceStats >= this.statsInterval) {
      this.sinceStats = 0;
      this.report();
    }
    return true;
  }

  private report(): void {
    const h = this.header;
    const stats: PlayerStats = {
      state: PLAYER_STATE[Atomics.load(h, H.STATE)] ?? 'idle',
      bufferedSamples: this.available(),
      underruns: Atomics.load(h, H.UNDERRUNS),
      starvedSamples: Atomics.load(h, H.STARVED),
      playedSamples: Atomics.load(h, H.PLAYED),
      peak: Atomics.exchange(h, H.PEAK, 0) / 1e6,
    };
    if (this.dataPort) {
      this.dataPort.postMessage({type: 'consumed', read: Atomics.load(h, H.READ), stats} satisfies PortRingMessage);
    }
    this.port.postMessage({type: 'stats', stats, sampleRate});
  }
}

registerProcessor('mrt-player', MrtPlayer);
