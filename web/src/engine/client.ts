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
 * EngineClient: main-thread handle of an EngineHost running in a dedicated
 * Worker (default) or, with `worker: false`, on the main thread itself.
 *
 *   const client = EngineClient.create();                 // spawns the worker
 *   const ready = await client.load({variant: 'f16'}, (p) => bar(p));
 *   const player = await AudioPlayer.create();
 *   client.attachPlayer(player);
 *   client.onStatus = (s) => show(s);                     // metrics, ~5 Hz + per frame
 *   client.setStyle(tokens); client.noteOn(60);
 *   client.start(6); await player.start();
 *
 * Control methods are fire-and-forget messages (applied at the generator's
 * next submit). Audio never passes through this thread: the worker writes
 * the AudioWorklet's ring directly.
 */

import type {CfgScales} from './controls.js';
import type {LimitsMode} from '../gpu/device.js';
import type {EngineLoadProgress, SamplingOptions} from './engine.js';
import {EngineHost, type ControlMethod, type EngineControls, type HostEvent, type HostLoadOptions, type HostRequest, type HostStatus} from './host.js';
import type {AudioPlayer} from './player.js';
import {SAMPLES_PER_FRAME} from './engine.js';

export type ReadyEvent = Extract<HostEvent, {type: 'ready'}>;

export interface ClientOptions {
  /** Run the engine in a dedicated Worker (default true). */
  worker?: boolean;
  /** URL of the built worker module (default '/dist/engine/engine-worker.js'). */
  workerUrl?: string;
  /** Device limits for the host's GPU device (default 'minimal'; see createGpu). */
  limits?: LimitsMode;
}

export class EngineClient implements EngineControls {
  onStatus: ((s: HostStatus) => void) | null = null;
  onError: ((message: string) => void) | null = null;
  onStopped: (() => void) | null = null;
  readonly thread: 'worker' | 'main';
  private readonly send: (m: HostRequest, transfer?: Transferable[]) => void;
  private readonly worker: Worker | null;
  private onProgress: ((p: EngineLoadProgress) => void) | null = null;
  private readyWaiter: {resolve: (e: ReadyEvent) => void; reject: (e: Error) => void} | null = null;
  private destroyWaiter: (() => void) | null = null;
  private readonly limits: LimitsMode;

  private constructor(opts: ClientOptions) {
    const onEvent = (e: HostEvent) => this.onEvent(e);
    this.limits = opts.limits ?? 'minimal';
    if (opts.worker ?? true) {
      this.thread = 'worker';
      const w = new Worker(opts.workerUrl ?? '/dist/engine/engine-worker.js', {type: 'module', name: 'mrt-engine'});
      w.onmessage = (e: MessageEvent<HostEvent>) => onEvent(e.data);
      w.onerror = (e) => onEvent({type: 'error', message: `worker error: ${e.message}`});
      w.onmessageerror = () => onEvent({type: 'error', message: 'worker message could not be deserialized'});
      this.worker = w;
      this.send = (m, transfer) => w.postMessage(m, transfer ?? []);
    } else {
      this.thread = 'main';
      this.worker = null;
      const host = new EngineHost((e) => queueMicrotask(() => onEvent(e)), 'main');
      let chain: Promise<void> = Promise.resolve();
      this.send = (m) => {
        if (m.type === 'call' || m.type === 'lead' || m.type === 'profiling') void host.handle(m);
        else chain = chain.then(() => host.handle(m));
      };
    }
  }

  static create(opts: ClientOptions = {}): EngineClient {
    return new EngineClient(opts);
  }

  private onEvent(e: HostEvent): void {
    switch (e.type) {
      case 'progress':
        this.onProgress?.(e.p);
        break;
      case 'ready':
        this.readyWaiter?.resolve(e);
        this.readyWaiter = null;
        break;
      case 'status':
        this.onStatus?.(e.s);
        break;
      case 'error':
        if (this.readyWaiter) {
          this.readyWaiter.reject(new Error(e.message));
          this.readyWaiter = null;
        } else if (this.onError) {
          this.onError(e.message);
        } else {
          console.error(`engine: ${e.message}`);
        }
        break;
      case 'stopped':
        this.onStopped?.();
        break;
      case 'destroyed':
        this.destroyWaiter?.();
        break;
    }
  }

  /** Creates the GPU device in the host thread and loads both bundles. */
  load(opts: HostLoadOptions = {}, onProgress?: (p: EngineLoadProgress) => void): Promise<ReadyEvent> {
    this.onProgress = onProgress ?? null;
    return new Promise((resolve, reject) => {
      this.readyWaiter = {resolve, reject};
      this.send({type: 'load', opts, limits: this.limits});
    });
  }

  /** Connects the generator to the player's ring (call once, before start). */
  attachPlayer(player: AudioPlayer): void {
    const capacity = player.capacityFrames * SAMPLES_PER_FRAME;
    if (player.ring) {
      this.send({type: 'audio', sab: player.ring.sab, capacity});
    } else {
      const port = player.createDataPort();
      this.send({type: 'audio', port, capacity}, [port]);
    }
  }

  /** Starts generating, keeping `targetLeadFrames` of audio buffered ahead. */
  start(targetLeadFrames?: number): void {
    this.send({type: 'start', targetLeadFrames});
  }
  stop(): void {
    this.send({type: 'stop'});
  }
  setTargetLead(frames: number): void {
    this.send({type: 'lead', frames});
  }
  setProfiling(on: boolean): void {
    this.send({type: 'profiling', on});
  }

  private call(method: ControlMethod, ...args: unknown[]): void {
    this.send({type: 'call', method, args});
  }
  setStyle(tokens: ArrayLike<number> | null): void {
    this.call('setStyle', tokens ? Array.from(tokens) : null);
  }
  noteOn(pitch: number): void {
    this.call('noteOn', pitch);
  }
  noteOff(pitch: number): void {
    this.call('noteOff', pitch);
  }
  allNotesOff(): void {
    this.call('allNotesOff');
  }
  setNotes(states: ArrayLike<number> | null): void {
    this.call('setNotes', states ? Array.from(states) : null);
  }
  setNotesMode(mode: 'masked' | 'keys'): void {
    this.call('setNotesMode', mode);
  }
  setDrums(state: number): void {
    this.call('setDrums', state);
  }
  drumHit(): void {
    this.call('drumHit');
  }
  setCfg(c: CfgScales): void {
    this.call('setCfg', {...c});
  }
  setSampling(s: SamplingOptions): void {
    this.call('setSampling', {...s});
  }
  /** Restarts the stream (frame 0) and drops buffered audio. */
  reset(): void {
    this.call('reset');
  }

  /** Frees the engine and the device, then ends the worker. */
  async destroy(): Promise<void> {
    await new Promise<void>((r) => {
      this.destroyWaiter = r;
      this.send({type: 'destroy'});
    });
    this.worker?.terminate();
  }
}
