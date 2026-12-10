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
 * EngineHost: owns a GPU device, a MagentaEngine and an EngineStream, driven
 * by plain messages. It runs inside the engine Worker (worker.ts) or, for
 * debugging, on the main thread (EngineClient with `worker: false`); the
 * protocol is the same. Audio goes straight from the host to the
 * AudioWorklet (shared ring or MessagePort), never through the UI thread.
 */

import {createGpu, describeGpu, type Gpu, type LimitsMode} from '../gpu/device.js';
import type {CfgScales} from './controls.js';
import {
  MagentaEngine,
  type EngineInfo,
  type EngineLoadProgress,
  type EngineMetrics,
  type EngineOptions,
  type GpuTimingSummary,
  type SamplingOptions,
} from './engine.js';
import {PortRing, SharedAudioRing, type AudioSink} from './ring.js';
import {EngineStream} from './stream.js';

/** Control methods callable through the protocol (same names as MagentaEngine). */
export interface EngineControls {
  setStyle(tokens: ArrayLike<number> | null): void;
  noteOn(pitch: number): void;
  noteOff(pitch: number): void;
  allNotesOff(): void;
  setNotes(states: ArrayLike<number> | null): void;
  setNotesMode(mode: 'masked' | 'keys'): void;
  setDrums(state: number): void;
  drumHit(): void;
  setCfg(c: CfgScales): void;
  setSampling(s: SamplingOptions): void;
  reset(): void;
}

export const CONTROL_METHODS = [
  'setStyle', 'noteOn', 'noteOff', 'allNotesOff', 'setNotes', 'setNotesMode',
  'setDrums', 'drumHit', 'setCfg', 'setSampling', 'reset',
] as const satisfies ReadonlyArray<keyof EngineControls>;
export type ControlMethod = (typeof CONTROL_METHODS)[number];

export type HostRequest =
  | {type: 'load'; opts: HostLoadOptions; limits?: LimitsMode}
  | {type: 'call'; method: ControlMethod; args: unknown[]}
  | {type: 'audio'; sab?: SharedArrayBuffer; port?: MessagePort; capacity: number}
  | {type: 'start'; targetLeadFrames?: number}
  | {type: 'stop'}
  | {type: 'lead'; frames: number}
  | {type: 'profiling'; on: boolean}
  | {type: 'destroy'};

/** EngineOptions that can cross a postMessage (no callbacks). */
export type HostLoadOptions = Omit<EngineOptions, 'onProgress' | 'onGpuError' | 'codecOptions'> & {
  codecOptions?: Omit<NonNullable<EngineOptions['codecOptions']>, 'tileFn'>;
};

export interface HostStatus {
  engine: EngineMetrics;
  gpu: GpuTimingSummary | null;
  /** Audio buffered in the player ring (frames). */
  leadFrames: number;
  targetLeadFrames: number;
  running: boolean;
  framesWritten: number;
  /** Last generated frame: index, token ids, RMS of its audio. */
  last: {index: number; tokens: number[] | null; rms: number} | null;
  /** Conditioning ids (144) of the most recently submitted frame. */
  condIds: number[];
}

export type HostEvent =
  | {type: 'progress'; p: EngineLoadProgress}
  | {type: 'ready'; info: EngineInfo; adapter: string; adapterIsFallback: boolean; features: string[]; thread: 'worker' | 'main'; limits: Record<string, number>}
  | {type: 'status'; s: HostStatus}
  | {type: 'error'; message: string; gpu?: boolean}
  | {type: 'stopped'}
  | {type: 'destroyed'};

export class EngineHost {
  private gpu: Gpu | null = null;
  private engine: MagentaEngine | null = null;
  private sink: AudioSink | null = null;
  private stream: EngineStream | null = null;
  private targetLead = 6;
  private last: HostStatus['last'] = null;
  private timer: ReturnType<typeof setInterval> | null = null;

  constructor(
    private readonly post: (e: HostEvent, transfer?: Transferable[]) => void,
    private readonly thread: 'worker' | 'main',
  ) {}

  async handle(m: HostRequest): Promise<void> {
    try {
      switch (m.type) {
        case 'load':
          return await this.load(m.opts, m.limits);
        case 'call': {
          const e = this.need();
          if (!CONTROL_METHODS.includes(m.method)) throw new Error(`unknown control ${m.method}`);
          (e[m.method] as (...a: unknown[]) => void)(...m.args);
          if (m.method === 'reset') this.sink?.flush();
          return;
        }
        case 'audio':
          this.sink = m.sab ? new SharedAudioRing(m.sab) : new PortRing(m.port!, m.capacity);
          this.stream = null;
          return;
        case 'start':
          if (m.targetLeadFrames !== undefined) this.targetLead = m.targetLeadFrames;
          return this.start();
        case 'stop':
          return await this.stop();
        case 'lead':
          this.targetLead = m.frames;
          if (this.stream) this.stream.targetLeadFrames = m.frames;
          return;
        case 'profiling':
          this.need().setProfiling(m.on);
          return;
        case 'destroy':
          await this.stop();
          await this.engine?.destroy();
          this.engine = null;
          this.gpu?.device.destroy();
          this.gpu = null;
          this.post({type: 'destroyed'});
          return;
      }
    } catch (e) {
      this.post({type: 'error', message: e instanceof Error ? `${e.message}` : String(e)});
    }
  }

  private need(): MagentaEngine {
    if (!this.engine) throw new Error('engine not loaded');
    return this.engine;
  }

  private async load(opts: HostLoadOptions, limits: LimitsMode = 'minimal'): Promise<void> {
    if (this.engine) throw new Error('engine already loaded');
    // Only the limits the engine needs (gpu/device.ts ENGINE_REQUIRED_LIMITS):
    // what runs here then runs on any WebGPU device that can hold the weights.
    this.gpu ??= await createGpu({limits});
    const gpu = this.gpu;
    let lastPost = 0;
    this.engine = await MagentaEngine.load(gpu, {
      ...opts,
      // Loud GPU errors: forwarded to the client (the demo shows a banner);
      // nextFrame() then rejects, which stops the stream with an error too.
      onGpuError: (e) => {
        console.error(`WebGPU ${e.kind}: ${e.message}`);
        this.post({type: 'error', gpu: true, message: `GPU ${e.kind === 'lost' ? 'device lost' : `${e.kind} error`}: ${e.message}`});
      },
      onProgress: (p) => {
        const now = performance.now();
        if (now - lastPost > 50 || p.phase === 'ready' || p.loadedBytes === p.totalBytes) {
          lastPost = now;
          this.post({type: 'progress', p});
        }
      },
    });
    this.post({
      type: 'ready',
      info: this.engine.info,
      adapter: describeGpu(gpu),
      adapterIsFallback: gpu.adapterInfo.isFallback,
      features: [...gpu.device.features].sort(),
      thread: this.thread,
      limits: Object.fromEntries(
        Object.keys(gpu.requestedLimits ?? {}).map((k) => [k, (gpu.limits as unknown as Record<string, number>)[k]]),
      ),
    });
  }

  private start(): void {
    const engine = this.need();
    if (!this.sink) throw new Error('no audio sink attached');
    if (!this.stream) {
      this.stream = new EngineStream(engine, this.sink, {
        targetLeadFrames: this.targetLead,
        onFrame: (f) => {
          let s = 0;
          for (let i = 0; i < f.audio.length; i++) s += f.audio[i] * f.audio[i];
          this.last = {index: f.index, tokens: f.tokens ? Array.from(f.tokens) : null, rms: Math.sqrt(s / f.audio.length)};
          queueMicrotask(() => this.postStatus());
        },
        onError: (e) => this.post({type: 'error', message: e instanceof Error ? e.message : String(e)}),
      });
    }
    this.stream.targetLeadFrames = this.targetLead;
    this.stream.start();
    this.timer ??= setInterval(() => this.postStatus(), 200);
  }

  private async stop(): Promise<void> {
    if (this.timer !== null) clearInterval(this.timer);
    this.timer = null;
    if (this.stream?.isRunning) await this.stream.stop();
    this.postStatus();
    this.post({type: 'stopped'});
  }

  private postStatus(): void {
    const e = this.engine;
    if (!e) return;
    this.post({
      type: 'status',
      s: {
        engine: e.metrics(),
        gpu: e.gpuTiming(),
        leadFrames: this.stream?.leadFrames() ?? 0,
        targetLeadFrames: this.targetLead,
        running: this.stream?.isRunning ?? false,
        framesWritten: this.stream?.framesWritten ?? 0,
        last: this.last,
        condIds: Array.from(e.condIds),
      },
    });
  }
}
