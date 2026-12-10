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
 * Non-blocking readback through a ring of MAP_READ staging buffers.
 *
 * A ring is created once for a fixed list of regions (e.g. "12 tokens" and
 * "1920x2 audio samples"). Each step: `acquire()` a free slot, `record()` the
 * copies into the step's command encoder, submit, then `slot.map()`. While a
 * slot is waiting for its map, the next step can already be encoded into
 * another slot. The mapped views are valid until `release()`.
 */

import type {Gpu} from './device.js';
import type {Tensor} from './buffers.js';
import {byteSize} from './buffers.js';

export interface ReadbackRegion {
  buffer: GPUBuffer;
  /** Source byte offset (multiple of 4). */
  offset: number;
  /** Byte count (multiple of 4). */
  bytes: number;
}

export function regionOf(t: Tensor, elements?: number): ReadbackRegion {
  const unit = t.dtype === 'f16' ? 2 : 4;
  const bytes = elements !== undefined ? elements * unit : byteSize(t);
  return {buffer: t.buffer, offset: t.byteOffset, bytes: Math.ceil(bytes / 4) * 4};
}

export class ReadbackSlot {
  readonly staging: GPUBuffer;
  state: 'free' | 'recorded' | 'mapping' | 'mapped' = 'free';
  private mapped: ArrayBuffer | null = null;
  private waiter: Promise<void> | null = null;

  constructor(
    gpu: Gpu,
    private readonly ring: ReadbackRing,
    readonly index: number,
    readonly offsets: readonly number[],
    readonly totalBytes: number,
  ) {
    this.staging = gpu.device.createBuffer({
      label: `readback-${index}`,
      size: totalBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }

  /** Records the region copies. Must be followed by submit, then map(). */
  record(encoder: GPUCommandEncoder): void {
    if (this.state !== 'free') throw new Error(`readback slot ${this.index} is ${this.state}`);
    const regions = this.ring.regions;
    for (let i = 0; i < regions.length; i++) {
      const r = regions[i];
      encoder.copyBufferToBuffer(r.buffer, r.offset, this.staging, this.offsets[i], r.bytes);
    }
    this.state = 'recorded';
  }

  /** Call after the encoder holding record() was submitted. */
  map(): Promise<this> {
    if (this.state !== 'recorded') throw new Error(`map() on ${this.state} readback slot`);
    this.state = 'mapping';
    this.waiter = this.staging.mapAsync(GPUMapMode.READ).then(() => {
      this.mapped = this.staging.getMappedRange();
      this.state = 'mapped';
    });
    return this.waiter.then(() => this);
  }

  /** Raw bytes of region `i` (valid until release()). */
  bytes(i: number): Uint8Array {
    return new Uint8Array(this.check(), this.offsets[i], this.ring.regions[i].bytes);
  }
  f32(i: number): Float32Array {
    return new Float32Array(this.check(), this.offsets[i], this.ring.regions[i].bytes / 4);
  }
  u32(i: number): Uint32Array {
    return new Uint32Array(this.check(), this.offsets[i], this.ring.regions[i].bytes / 4);
  }
  i32(i: number): Int32Array {
    return new Int32Array(this.check(), this.offsets[i], this.ring.regions[i].bytes / 4);
  }

  /** Unmaps and returns the slot to the ring. */
  release(): void {
    if (this.state === 'mapped') this.staging.unmap();
    this.mapped = null;
    this.state = 'free';
    this.waiter = null;
    this.ring.notifyFree();
  }

  /** Resolves when the slot is mapped (or immediately if not mapping). */
  settled(): Promise<void> {
    return this.waiter ?? Promise.resolve();
  }

  private check(): ArrayBuffer {
    if (!this.mapped) throw new Error(`readback slot ${this.index} is not mapped (${this.state})`);
    return this.mapped;
  }
}

export class ReadbackRing {
  readonly slots: ReadbackSlot[];
  private freeWaiters: Array<() => void> = [];

  constructor(gpu: Gpu, readonly regions: readonly ReadbackRegion[], slotCount = 3) {
    const offsets: number[] = [];
    let total = 0;
    for (const r of regions) {
      if (r.offset % 4 || r.bytes % 4) {
        throw new Error('ReadbackRing: region offset and size must be multiples of 4');
      }
      offsets.push(total);
      total += Math.ceil(r.bytes / 8) * 8;
    }
    this.slots = [];
    for (let i = 0; i < slotCount; i++) {
      this.slots.push(new ReadbackSlot(gpu, this, i, offsets, Math.max(total, 8)));
    }
  }

  /** A free slot, or null if all are in flight / held. */
  tryAcquire(): ReadbackSlot | null {
    for (const s of this.slots) if (s.state === 'free') return s;
    return null;
  }

  /** Waits until a slot is free (i.e. the caller released an older one). */
  async acquire(): Promise<ReadbackSlot> {
    for (;;) {
      const s = this.tryAcquire();
      if (s) return s;
      await new Promise<void>((r) => this.freeWaiters.push(r));
    }
  }

  notifyFree(): void {
    const w = this.freeWaiters;
    this.freeWaiters = [];
    for (const r of w) r();
  }

  destroy(): void {
    for (const s of this.slots) s.staging.destroy();
  }
}
