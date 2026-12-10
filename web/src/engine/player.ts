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
 * AudioPlayer (main thread): a 48 kHz AudioContext with the 'mrt-player'
 * AudioWorklet (player-worklet.ts) fed through a ring buffer.
 *
 *   const player = await AudioPlayer.create();      // after a user gesture
 *   client.attachPlayer(player);                    // generator writes the ring
 *   player.start();                                 // play once startFrames are buffered
 *   player.onStats = (s) => ...;                    // ~20 Hz: buffered, underruns, peak
 *
 * Transport: a SharedArrayBuffer ring when the page is cross-origin
 * isolated (COOP/COEP; `npm run dev` sends both headers), else frames are
 * transferred to the worklet over a MessagePort. `transport` tells which.
 */

import {SharedAudioRing, ringCapacity, type PlayerStats} from './ring.js';
import {SAMPLE_RATE, SAMPLES_PER_FRAME} from './engine.js';

export interface PlayerOptions {
  /** URL of the built worklet module (default '/dist/engine/player-worklet.js'). */
  workletUrl?: string;
  /** Ring capacity in frames (default 150 = 6 s). */
  capacityFrames?: number;
  /** Buffered frames needed to start / resume after an underrun (default 3). */
  startFrames?: number;
  /** Output gain before clipping to [-1, 1] (default 0.5, as the Python system's int16 output). */
  gain?: number;
  /** Force the MessagePort transport even when SharedArrayBuffer is usable. */
  forcePort?: boolean;
  context?: AudioContext;
}

export class AudioPlayer {
  readonly ring: SharedAudioRing | null;
  readonly transport: 'shared-array-buffer' | 'message-port';
  readonly capacityFrames: number;
  onStats: ((s: PlayerStats) => void) | null = null;
  last: PlayerStats | null = null;
  /** Peak |sample| seen since start() (diagnostics). */
  peakSinceStart = 0;
  private startFrames: number;

  private constructor(
    readonly context: AudioContext,
    readonly node: AudioWorkletNode,
    ring: SharedAudioRing | null,
    capacityFrames: number,
    startFrames: number,
  ) {
    this.ring = ring;
    this.transport = ring ? 'shared-array-buffer' : 'message-port';
    this.capacityFrames = capacityFrames;
    this.startFrames = startFrames;
    node.port.onmessage = (e: MessageEvent<{type: 'stats'; stats: PlayerStats}>) => {
      if (e.data.type !== 'stats') return;
      this.last = e.data.stats;
      this.peakSinceStart = Math.max(this.peakSinceStart, e.data.stats.peak);
      this.onStats?.(e.data.stats);
    };
  }

  static async create(opts: PlayerOptions = {}): Promise<AudioPlayer> {
    const ctx = opts.context ?? new AudioContext({sampleRate: SAMPLE_RATE, latencyHint: 'interactive'});
    await ctx.audioWorklet.addModule(opts.workletUrl ?? '/dist/engine/player-worklet.js');
    const capacityFrames = opts.capacityFrames ?? 150;
    const startFrames = opts.startFrames ?? 3;
    const ring = !opts.forcePort && SharedAudioRing.available ? SharedAudioRing.create(ringCapacity(capacityFrames * SAMPLES_PER_FRAME)) : null;
    const node = new AudioWorkletNode(ctx, 'mrt-player', {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [2],
      processorOptions: {sab: ring?.sab ?? null, startSamples: startFrames * SAMPLES_PER_FRAME, gain: opts.gain ?? 0.5, statsIntervalSamples: 2400},
    });
    node.connect(ctx.destination);
    return new AudioPlayer(ctx, node, ring, capacityFrames, startFrames);
  }

  /**
   * For the MessagePort transport: a new port whose other end is handed to
   * the worklet. Give the returned port to the generator (EngineClient does).
   */
  createDataPort(): MessagePort {
    const ch = new MessageChannel();
    this.node.port.postMessage({type: 'port', port: ch.port2}, [ch.port2]);
    return ch.port1;
  }

  /** Starts (or resumes) playback once `startFrames` are buffered. */
  async start(): Promise<void> {
    if (this.context.state !== 'running') await this.context.resume();
    this.peakSinceStart = 0;
    this.node.port.postMessage({type: 'start', startSamples: this.startFrames * SAMPLES_PER_FRAME});
  }

  /** Stops playback and drops buffered audio. */
  stop(): void {
    this.node.port.postMessage({type: 'stop'});
  }

  /** Output gain (use EngineInfo.outputGain to match the reference system). */
  setGain(gain: number): void {
    this.node.port.postMessage({type: 'config', gain});
  }

  setStartFrames(frames: number): void {
    this.startFrames = frames;
    this.node.port.postMessage({type: 'config', startSamples: frames * SAMPLES_PER_FRAME});
  }

  /** Output latency of the context (s), if the browser reports it. */
  get outputLatency(): number {
    return (this.context.outputLatency || 0) + (this.context.baseLatency || 0);
  }

  async close(): Promise<void> {
    this.node.disconnect();
    await this.context.close();
  }
}
