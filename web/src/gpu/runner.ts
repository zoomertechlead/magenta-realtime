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
 * StepRunner: replays a pre-recorded Plan once per step with exactly one
 * command encoder, one submit and (optionally) one readback.
 *
 *   const runner = new StepRunner(gpu, {plan, readback: [regionOf(tokens)]});
 *   for (;;) {
 *     const pending = await runner.submit(() => writeTensor(gpu, input, ids));
 *     // ... may submit the next step here before reading this one ...
 *     const out = await pending.read();      // ReadbackSlot, mapped
 *     use(out.u32(0));
 *     out.release();                          // return staging buffer
 *   }
 *
 * `submit()` only waits if every readback slot is still held (back-pressure);
 * it never waits for the GPU otherwise.
 */

import type {Gpu} from './device.js';
import type {Plan} from './plan.js';
import {ReadbackRing, type ReadbackRegion, type ReadbackSlot} from './readback.js';
import type {GpuProfiler} from './timing.js';

export interface Flushable {
  flush(): void;
}

export interface StepRunnerOptions {
  plan: Plan;
  /** Regions copied out after every step (into one staging buffer). */
  readback?: ReadbackRegion[];
  /** Staging buffers in the ring (steps that may be in flight). Default 3. */
  slots?: number;
  /** ParamBlocks flushed before every submit. */
  params?: Flushable[];
  profiler?: GpuProfiler | null;
}

export interface PendingStep {
  readonly index: number;
  /** Resolves to the mapped readback slot (release() it!), or null. */
  read(): Promise<ReadbackSlot | null>;
  /** Resolves when the GPU finished this step (no readback needed). */
  done(): Promise<void>;
}

export class StepRunner {
  readonly plan: Plan;
  readonly ring: ReadbackRing | null;
  private readonly params: Flushable[];
  profiler: GpuProfiler | null;
  stepIndex = 0;

  constructor(private readonly gpu: Gpu, opts: StepRunnerOptions) {
    this.plan = opts.plan;
    this.ring = opts.readback?.length ? new ReadbackRing(gpu, opts.readback, opts.slots ?? 3) : null;
    this.params = opts.params ?? [];
    this.profiler = opts.profiler ?? null;
  }

  /**
   * Encodes and submits one step. `prepare` runs right before encoding and
   * is where per-step inputs are written (queue.writeBuffer / writeTensor);
   * `params` are flushed after it, so changes made in `prepare` count.
   */
  async submit(prepare?: () => void): Promise<PendingStep> {
    const slot = this.ring ? await this.ring.acquire() : null;
    // prepare() first, so a parameter it changes applies to this very step
    // (ParamBlock.flush only writes when dirty; both writes precede the submit).
    if (prepare) prepare();
    for (let i = 0; i < this.params.length; i++) this.params[i].flush();
    const enc = this.gpu.device.createCommandEncoder();
    const prof = this.profiler;
    if (prof) prof.beginFrame();
    this.plan.encode(enc, prof);
    if (slot) slot.record(enc);
    if (prof) prof.resolve(enc);
    this.gpu.queue.submit([enc.finish()]);
    const mapped = slot ? slot.map() : null;
    const profDone = prof ? prof.collect() : null;
    const index = this.stepIndex++;
    return {
      index,
      read: async () => {
        if (profDone) await profDone;
        return mapped ? await mapped : null;
      },
      done: async () => {
        if (mapped) await slot!.settled();
        else await this.gpu.queue.onSubmittedWorkDone();
      },
    };
  }

  /** submit() + read(). Remember to release() the returned slot. */
  async step(prepare?: () => void): Promise<ReadbackSlot | null> {
    return (await this.submit(prepare)).read();
  }

  destroy(): void {
    this.ring?.destroy();
  }
}
