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
 * GPU tensors are *views*: (buffer, byteOffset, shape, dtype). Many views can
 * share one GPUBuffer (weights are packed into a few large arena buffers).
 * Kernels never rely on the view starting at a binding boundary: `bindView()`
 * binds a 256-byte-aligned window containing the view and returns the element
 * offset of the view inside that window, which the kernel receives as a
 * uniform parameter. This is what makes packing and later re-layout free.
 */

import type {Gpu} from './device.js';

/** Device-side element types. `f16` is stored packed (2 per u32 word). */
export type DType = 'f32' | 'f16' | 'i32' | 'u32';

export const DTYPE_BYTES: Record<DType, number> = {f32: 4, f16: 2, i32: 4, u32: 4};

export interface Tensor {
  readonly buffer: GPUBuffer;
  /** Byte offset of element 0 in `buffer`. Multiple of 4 (f16: of 2). */
  readonly byteOffset: number;
  readonly shape: readonly number[];
  readonly dtype: DType;
  readonly label?: string;
}

export const STORAGE_USAGE =
  GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

export function numel(shape: readonly number[]): number {
  let n = 1;
  for (const d of shape) n *= d;
  return n;
}

export function byteSize(t: Pick<Tensor, 'shape' | 'dtype'>): number {
  return numel(t.shape) * DTYPE_BYTES[t.dtype];
}

/** Element offset of a view in units of its dtype. */
export function elementOffset(t: Tensor): number {
  return t.byteOffset / DTYPE_BYTES[t.dtype];
}

export function shapeStr(shape: readonly number[]): string {
  return `[${shape.join(', ')}]`;
}

/** A sub-view of `t` (contiguous elements [start, start+count)), reshaped. */
export function subview(
  t: Tensor,
  startElement: number,
  shape: readonly number[],
  label?: string,
): Tensor {
  const n = numel(shape);
  if (startElement < 0 || startElement + n > numel(t.shape)) {
    throw new Error(
      `subview [${startElement}, ${startElement + n}) out of range for ${shapeStr(t.shape)}`,
    );
  }
  return {
    buffer: t.buffer,
    byteOffset: t.byteOffset + startElement * DTYPE_BYTES[t.dtype],
    shape: [...shape],
    dtype: t.dtype,
    label: label ?? t.label,
  };
}

/** Same memory, different shape (element count must match). */
export function reshape(t: Tensor, shape: readonly number[]): Tensor {
  if (numel(shape) !== numel(t.shape)) {
    throw new Error(`reshape ${shapeStr(t.shape)} -> ${shapeStr(shape)}: size mismatch`);
  }
  return {...t, shape: [...shape]};
}

const align = (n: number, a: number) => Math.ceil(n / a) * a;

export interface CreateTensorOptions {
  label?: string;
  usage?: GPUBufferUsageFlags;
  /** Initial contents (uploaded with mappedAtCreation, no extra queue op). */
  init?: ArrayBufferView;
}

/** Allocates a dedicated buffer for one tensor (zero-initialized). */
export function createTensor(
  gpu: Gpu,
  shape: readonly number[],
  dtype: DType = 'f32',
  opts: CreateTensorOptions = {},
): Tensor {
  const bytes = byteSize({shape, dtype});
  const size = Math.max(16, align(bytes, 16));
  const buffer = gpu.device.createBuffer({
    label: opts.label,
    size,
    usage: opts.usage ?? STORAGE_USAGE,
    mappedAtCreation: !!opts.init,
  });
  if (opts.init) {
    const src = new Uint8Array(opts.init.buffer, opts.init.byteOffset, opts.init.byteLength);
    if (src.byteLength > size) {
      throw new Error(`init data (${src.byteLength} B) larger than tensor (${bytes} B)`);
    }
    new Uint8Array(buffer.getMappedRange()).set(src);
    buffer.unmap();
  }
  return {buffer, byteOffset: 0, shape: [...shape], dtype, label: opts.label};
}

/** Writes CPU data into a tensor view (queue.writeBuffer). */
export function writeTensor(gpu: Gpu, t: Tensor, data: ArrayBufferView, elementStart = 0): void {
  const off = t.byteOffset + elementStart * DTYPE_BYTES[t.dtype];
  if (off + data.byteLength > t.byteOffset + byteSize(t)) {
    throw new Error(`writeTensor: ${data.byteLength} B at element ${elementStart} overflows ${t.label ?? 'tensor'} ${shapeStr(t.shape)}`);
  }
  if (data.byteLength % 4 !== 0 || off % 4 !== 0) {
    throw new Error(`writeTensor: queue.writeBuffer needs 4-byte aligned offset/length (got offset ${off}, ${data.byteLength} B)`);
  }
  gpu.queue.writeBuffer(t.buffer, off, data.buffer, data.byteOffset, data.byteLength);
}

/** A buffer binding for a view, plus the view's element offset inside it. */
export interface ViewBinding {
  resource: GPUBufferBinding;
  /** Offset of the view's first element inside the bound window, in units of
   * the *binding's* element type (u32/f32 words, i.e. 4 bytes; for f16 views
   * it is in halves: word offset * 2 + (byteOffset % 4) / 2). */
  elemOffset: number;
}

/**
 * Binds the smallest 256-byte-aligned window covering `t` (optionally
 * `extraElements` beyond its end). The kernel must add `elemOffset`.
 */
export function bindView(gpu: Gpu, t: Tensor, minBindingBytes = 0): ViewBinding {
  const alignment = gpu.limits.minStorageBufferOffsetAlignment;
  const base = Math.floor(t.byteOffset / alignment) * alignment;
  const end = t.byteOffset + Math.max(byteSize(t), minBindingBytes);
  let size = align(end - base, 4);
  if (base + size > t.buffer.size) size = t.buffer.size - base;
  if (size > gpu.limits.maxStorageBufferBindingSize) {
    throw new Error(
      `binding of ${t.label ?? 'tensor'} (${size} B) exceeds maxStorageBufferBindingSize ` +
        `(${gpu.limits.maxStorageBufferBindingSize} B)`,
    );
  }
  const unit = t.dtype === 'f16' ? 2 : 4;
  return {
    resource: {buffer: t.buffer, offset: base, size: Math.max(4, size)},
    elemOffset: (t.byteOffset - base) / unit,
  };
}

/**
 * Named buffer registry for activations / state. Owns its allocations.
 * `alloc` is idempotent for the same name+shape+dtype (returns the same
 * tensor), so wiring code can ask for buffers by name from several places.
 */
export class BufferRegistry {
  private readonly tensors = new Map<string, Tensor>();
  constructor(private readonly gpu: Gpu, private readonly prefix = '') {}

  alloc(name: string, shape: readonly number[], dtype: DType = 'f32', init?: ArrayBufferView): Tensor {
    const existing = this.tensors.get(name);
    if (existing) {
      if (existing.dtype !== dtype || shapeStr(existing.shape) !== shapeStr(shape)) {
        throw new Error(
          `BufferRegistry: "${name}" already allocated as ${existing.dtype}${shapeStr(existing.shape)}, ` +
            `requested ${dtype}${shapeStr(shape)}`,
        );
      }
      return existing;
    }
    const t = createTensor(this.gpu, shape, dtype, {label: this.prefix + name, init});
    this.tensors.set(name, t);
    return t;
  }

  /** Registers an externally created view (e.g. a weight) under a name. */
  set(name: string, t: Tensor): Tensor {
    this.tensors.set(name, t);
    return t;
  }

  get(name: string): Tensor {
    const t = this.tensors.get(name);
    if (!t) throw new Error(`BufferRegistry: no buffer named "${name}"`);
    return t;
  }

  has(name: string): boolean {
    return this.tensors.has(name);
  }

  names(): string[] {
    return [...this.tensors.keys()];
  }

  /** Total bytes of buffers owned by this registry. */
  bytes(): number {
    let n = 0;
    for (const t of new Set([...this.tensors.values()].map((t) => t.buffer))) n += t.size;
    return n;
  }

  /** Zero-fills every registered buffer (e.g. to reset model state). */
  clearAll(encoder?: GPUCommandEncoder): void {
    const enc = encoder ?? this.gpu.device.createCommandEncoder();
    for (const b of new Set([...this.tensors.values()].map((t) => t.buffer))) enc.clearBuffer(b);
    if (!encoder) this.gpu.queue.submit([enc.finish()]);
  }

  destroy(): void {
    for (const b of new Set([...this.tensors.values()].map((t) => t.buffer))) b.destroy();
    this.tensors.clear();
  }
}

/** Typed-array constructor for a dtype (f16 read back as raw Uint16). */
export function typedArrayFor(dtype: DType, buf: ArrayBuffer, byteOffset = 0, length?: number) {
  switch (dtype) {
    case 'f32':
      return new Float32Array(buf, byteOffset, length);
    case 'i32':
      return new Int32Array(buf, byteOffset, length);
    case 'u32':
      return new Uint32Array(buf, byteOffset, length);
    case 'f16':
      return new Uint16Array(buf, byteOffset, length);
  }
}

/**
 * Slow, blocking-style readback for tests and debugging (allocates a staging
 * buffer each call). For the hot path use `ReadbackRing`.
 */
export async function readTensor(gpu: Gpu, t: Tensor): Promise<Float32Array | Int32Array | Uint32Array | Uint16Array> {
  const bytes = byteSize(t);
  const start = Math.floor(t.byteOffset / 4) * 4;
  const size = align(t.byteOffset + bytes - start, 4);
  const staging = gpu.device.createBuffer({
    size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const enc = gpu.device.createCommandEncoder({label: 'readTensor'});
  enc.copyBufferToBuffer(t.buffer, start, staging, 0, size);
  gpu.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const copy = staging.getMappedRange().slice(t.byteOffset - start, t.byteOffset - start + bytes);
  staging.unmap();
  staging.destroy();
  return typedArrayFor(t.dtype, copy);
}

export async function readF32(gpu: Gpu, t: Tensor): Promise<Float32Array> {
  if (t.dtype !== 'f32') throw new Error(`readF32 on ${t.dtype} tensor`);
  return (await readTensor(gpu, t)) as Float32Array;
}
