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
 * EngineStream: drives a MagentaEngine into an AudioSink (the player's
 * ring) with back-pressure. It generates while the audio buffered in the
 * sink is below `targetLeadFrames` and otherwise sleeps until the player has
 * consumed enough; it never blocks on the GPU (frames are awaited). When the
 * GPU is slower than real time the sink simply runs low and the player
 * counts underruns; the stream keeps generating as fast as it can.
 */

import type {AudioSink} from './ring.js';
import {SAMPLES_PER_FRAME, type EngineFrame, type MagentaEngine} from './engine.js';

export interface StreamOptions {
  /** Audio to keep buffered ahead of playback, in frames (default 6 = 240 ms). */
  targetLeadFrames?: number;
  /** Called for each frame just before it is written to the sink (do not keep f.audio). */
  onFrame?: (f: EngineFrame) => void;
  onError?: (e: unknown) => void;
}

export class EngineStream {
  private running = false;
  private loop: Promise<void> | null = null;
  targetLeadFrames: number;
  framesWritten = 0;

  constructor(
    readonly engine: MagentaEngine,
    readonly sink: AudioSink,
    private readonly opts: StreamOptions = {},
  ) {
    this.targetLeadFrames = opts.targetLeadFrames ?? 6;
  }

  get isRunning(): boolean {
    return this.running;
  }

  /** Buffered audio in the sink, in frames (fractional). */
  leadFrames(): number {
    return this.sink.buffered() / SAMPLES_PER_FRAME;
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    this.loop = this.run();
  }

  /**
   * Stops generating. Frames already submitted stay queued in the engine and
   * are the first ones written on the next start(): every frame the model
   * generated is delivered in order, so the generated stream has no gap
   * (dropping them, as an earlier version did, skipped frames whose state
   * the model had already advanced past). What the player had buffered is
   * dropped by its own stop(), so playback resumes about one lead later in
   * the piece; call reset() for a fresh start from frame 0.
   */
  async stop(): Promise<void> {
    this.running = false;
    await this.loop;
    this.loop = null;
  }

  private async run(): Promise<void> {
    const e = this.engine;
    try {
      while (this.running) {
        const lead = this.leadFrames();
        if (lead >= this.targetLeadFrames || this.sink.free() < 2 * SAMPLES_PER_FRAME) {
          // Enough buffered: wait for the player to consume ~one frame.
          const wait = Math.max(2, Math.min(20, (lead - this.targetLeadFrames + 1) * 40 * 0.5));
          await new Promise((r) => setTimeout(r, wait));
          continue;
        }
        const f = await e.nextFrame();
        if (!this.running) break;
        // onFrame before write: a PortRing sink transfers (detaches) f.audio.
        this.opts.onFrame?.(f);
        this.sink.write(f.audio);
        this.framesWritten++;
      }
    } catch (err) {
      this.running = false;
      if (this.opts.onError) this.opts.onError(err);
      else throw err;
    }
  }
}
