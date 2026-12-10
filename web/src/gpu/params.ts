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
 * Uniform parameter structs. A `ParamStruct` is declared once in TS and
 * generates both the WGSL `struct` declaration and the byte packing, so the
 * two can never drift apart. Only 4-byte scalars (u32 / i32 / f32) are
 * supported, which keeps the WGSL uniform layout trivially sequential.
 *
 * - Static per-dispatch parameters: `struct.createBuffer(gpu, values)` once at
 *   build time (kernel wrappers do this for you).
 * - Parameters the CPU changes between steps (temperature, top-k, seed ...):
 *   a `ParamBlock`, whose `set()` marks it dirty and `flush()` (called by
 *   `StepRunner` before every submit) does one small `writeBuffer`.
 */

import type {Gpu} from './device.js';

export type ScalarType = 'u32' | 'i32' | 'f32';
export type FieldSpec = Record<string, ScalarType>;
export type ParamValues<F extends FieldSpec> = {[K in keyof F]: number};

export class ParamStruct<F extends FieldSpec> {
  readonly fieldNames: Array<keyof F & string>;
  /** Byte size, padded to 16 as required for uniform buffers. */
  readonly byteSize: number;

  constructor(readonly name: string, readonly fields: F) {
    this.fieldNames = Object.keys(fields) as Array<keyof F & string>;
    this.byteSize = Math.max(16, Math.ceil((this.fieldNames.length * 4) / 16) * 16);
  }

  /** `struct Name { a: u32, b: f32, }` */
  get wgsl(): string {
    const body = this.fieldNames.map((k) => `  ${k}: ${this.fields[k]},`).join('\n');
    return `struct ${this.name} {\n${body}\n}`;
  }

  index(field: keyof F & string): number {
    const i = this.fieldNames.indexOf(field);
    if (i < 0) throw new Error(`${this.name} has no field "${field}"`);
    return i;
  }

  /** Packs values (missing fields default to 0) into `out` or a new buffer. */
  pack(values: Partial<ParamValues<F>>, out?: ArrayBuffer): ArrayBuffer {
    const buf = out ?? new ArrayBuffer(this.byteSize);
    const dv = new DataView(buf);
    for (const k of Object.keys(values)) {
      if (!(k in this.fields)) throw new Error(`${this.name} has no field "${k}"`);
    }
    this.fieldNames.forEach((k, i) => {
      const v = (values[k] ?? 0) as number;
      this.write(dv, i, this.fields[k], v, k);
    });
    return buf;
  }

  write(dv: DataView, i: number, type: ScalarType, v: number, k = ''): void {
    switch (type) {
      case 'u32':
        if (!Number.isInteger(v) || v < 0 || v > 0xffffffff) {
          throw new Error(`${this.name}.${k}: ${v} is not a u32`);
        }
        dv.setUint32(i * 4, v, true);
        break;
      case 'i32':
        if (!Number.isInteger(v)) throw new Error(`${this.name}.${k}: ${v} is not an i32`);
        dv.setInt32(i * 4, v, true);
        break;
      case 'f32':
        dv.setFloat32(i * 4, v, true);
        break;
    }
  }

  /** A uniform buffer holding `values` (static: written once). */
  createBuffer(gpu: Gpu, values: Partial<ParamValues<F>>, label?: string): GPUBuffer {
    const buffer = gpu.device.createBuffer({
      label: label ?? this.name,
      size: this.byteSize,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });
    this.pack(values, buffer.getMappedRange());
    buffer.unmap();
    return buffer;
  }
}

/** A uniform buffer whose values the CPU changes between steps. */
export class ParamBlock<F extends FieldSpec> {
  readonly buffer: GPUBuffer;
  private readonly data: ArrayBuffer;
  private readonly view: DataView;
  private dirty = true;

  constructor(
    private readonly gpu: Gpu,
    readonly struct: ParamStruct<F>,
    initial: Partial<ParamValues<F>> = {},
    label?: string,
  ) {
    this.data = struct.pack(initial);
    this.view = new DataView(this.data);
    this.buffer = gpu.device.createBuffer({
      label: label ?? struct.name,
      size: struct.byteSize,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  set(field: keyof F & string, value: number): void {
    const i = this.struct.index(field);
    this.struct.write(this.view, i, this.struct.fields[field], value, field);
    this.dirty = true;
  }

  get(field: keyof F & string): number {
    const i = this.struct.index(field);
    switch (this.struct.fields[field]) {
      case 'u32':
        return this.view.getUint32(i * 4, true);
      case 'i32':
        return this.view.getInt32(i * 4, true);
      default:
        return this.view.getFloat32(i * 4, true);
    }
  }

  /** Uploads if changed since the last flush. Cheap no-op otherwise. */
  flush(): void {
    if (!this.dirty) return;
    this.gpu.queue.writeBuffer(this.buffer, 0, this.data);
    this.dirty = false;
  }
}
