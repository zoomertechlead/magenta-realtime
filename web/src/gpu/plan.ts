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
 * Pre-recorded step plans.
 *
 * A `Dispatch` is a fully built (pipeline, bind group, workgroup counts)
 * triple. Kernel wrappers build them once at init time. A `Plan` is an
 * ordered list of dispatches (plus the occasional buffer copy/clear) grouped
 * into named *segments*. Encoding a plan into a command encoder is a tight
 * loop of setPipeline/setBindGroup/dispatchWorkgroups calls: no allocation of
 * GPU objects, no shader compilation, no bind group creation.
 *
 * WebGPU orders dispatches within a compute pass, and makes storage writes of
 * one dispatch visible to the next, so a whole plan normally runs in one
 * compute pass. With a profiler attached each segment gets its own pass with
 * timestamp writes, so per-segment GPU time can be measured.
 */

import type {Gpu} from './device.js';
import type {BindingKind, CompiledPipeline} from './shaders.js';
import type {Tensor} from './buffers.js';
import type {GpuProfiler} from './timing.js';

export interface Dispatch {
  readonly kind: 'dispatch';
  readonly label: string;
  readonly pipeline: GPUComputePipeline;
  readonly bindGroup: GPUBindGroup;
  readonly workgroups: readonly [number, number, number];
}

export interface CopyOp {
  readonly kind: 'copy';
  readonly label: string;
  readonly src: GPUBuffer;
  readonly srcOffset: number;
  readonly dst: GPUBuffer;
  readonly dstOffset: number;
  readonly size: number;
}

export interface ClearOp {
  readonly kind: 'clear';
  readonly label: string;
  readonly buffer: GPUBuffer;
  readonly offset: number;
  readonly size: number;
}

export type PlanOp = Dispatch | CopyOp | ClearOp;

interface Segment {
  label: string;
  ops: PlanOp[];
}

/** A binding: a whole buffer, a buffer range, or anything GPUBindingResource. */
export type BindingResource = GPUBuffer | GPUBufferBinding;

/** Builds a Dispatch from a compiled pipeline. Validates binding count. */
export function makeDispatch(
  gpu: Gpu,
  compiled: CompiledPipeline,
  bindings: BindingResource[],
  workgroups: readonly number[],
  label?: string,
): Dispatch {
  const kinds: BindingKind[] = compiled.spec.bindings;
  if (bindings.length !== kinds.length) {
    throw new Error(
      `${compiled.spec.label}: expected ${kinds.length} bindings, got ${bindings.length}`,
    );
  }
  const max = gpu.limits.maxComputeWorkgroupsPerDimension;
  const wg: [number, number, number] = [workgroups[0] ?? 1, workgroups[1] ?? 1, workgroups[2] ?? 1];
  for (const w of wg) {
    if (!Number.isInteger(w) || w < 0 || w > max) {
      throw new Error(`${compiled.spec.label}: invalid workgroup count ${wg.join('x')} (max ${max}/dim)`);
    }
  }
  const bindGroup = gpu.device.createBindGroup({
    label: label ?? compiled.spec.label,
    layout: compiled.layout,
    entries: bindings.map((b, i) => ({
      binding: i,
      resource: b instanceof GPUBuffer ? {buffer: b} : b,
    })),
  });
  return {
    kind: 'dispatch',
    label: label ?? compiled.spec.label,
    pipeline: compiled.pipeline,
    bindGroup,
    workgroups: wg,
  };
}

/**
 * Splits a 1-D workgroup count into (x, y) so that x <= maxPerDim. Kernels
 * that use it compute their linear workgroup id as `wid.x + wid.y * nwg.x`
 * (see `WGSL_LINEAR_WG` in kernels/common.ts) and must bounds-check.
 */
export function grid1d(gpu: Gpu, count: number): [number, number, number] {
  const max = gpu.limits.maxComputeWorkgroupsPerDimension;
  if (count <= max) return [Math.max(count, 1), 1, 1];
  const y = Math.ceil(count / max);
  return [Math.ceil(count / y), y, 1];
}

export class Plan {
  private readonly segments: Segment[] = [];

  constructor(readonly label = 'plan') {
    this.segments.push({label, ops: []});
  }

  /** Starts a new named segment (a timing bucket). Empty segments are dropped. */
  segment(label: string): this {
    const last = this.segments[this.segments.length - 1];
    if (last.ops.length === 0) last.label = label;
    else this.segments.push({label, ops: []});
    return this;
  }

  /** Appends dispatches (arrays are flattened). */
  add(...items: Array<PlanOp | PlanOp[] | Plan>): this {
    const seg = this.segments[this.segments.length - 1];
    for (const it of items) {
      if (it instanceof Plan) this.append(it);
      else if (Array.isArray(it)) seg.ops.push(...it);
      else seg.ops.push(it);
    }
    return this;
  }

  /** Inlines all segments of another plan (labels prefixed by its label). */
  append(other: Plan): this {
    for (const s of other.segments) {
      if (!s.ops.length) continue;
      this.segment(`${other.label}/${s.label}`.replace(/^([^/]+)\/\1$/, '$1'));
      this.segments[this.segments.length - 1].ops.push(...s.ops);
    }
    return this;
  }

  /** Records a buffer-to-buffer copy of a whole tensor view (or `bytes`). */
  copy(src: Tensor, dst: Tensor, bytes?: number, label = 'copy'): this {
    const size = bytes ?? Math.min(src.buffer.size - src.byteOffset, dst.buffer.size - dst.byteOffset);
    this.segments[this.segments.length - 1].ops.push({
      kind: 'copy',
      label,
      src: src.buffer,
      srcOffset: src.byteOffset,
      dst: dst.buffer,
      dstOffset: dst.byteOffset,
      size,
    });
    return this;
  }

  /** Records a zero-fill of `bytes` (default: the whole buffer from offset). */
  clear(t: Tensor, bytes?: number, label = 'clear'): this {
    this.segments[this.segments.length - 1].ops.push({
      kind: 'clear',
      label,
      buffer: t.buffer,
      offset: t.byteOffset,
      size: bytes ?? t.buffer.size - t.byteOffset,
    });
    return this;
  }

  get dispatchCount(): number {
    let n = 0;
    for (const s of this.segments) for (const op of s.ops) if (op.kind === 'dispatch') n++;
    return n;
  }

  get segmentLabels(): string[] {
    return this.segments.filter((s) => s.ops.length).map((s) => s.label);
  }

  /** One single-segment plan per non-empty segment (for wall-clock profiling). */
  splitSegments(): Plan[] {
    return this.segments
      .filter((s) => s.ops.length)
      .map((s) => {
        const p = new Plan(s.label);
        p.add(s.ops);
        return p;
      });
  }

  /** Every op, in order (for inspection / debugging tools). */
  ops(): PlanOp[] {
    return this.segments.flatMap((s) => s.ops);
  }

  /**
   * Encodes the plan. Without a profiler: one compute pass for every run of
   * dispatches (copies/clears split passes). With a profiler: one pass per
   * segment with timestamp writes.
   */
  encode(encoder: GPUCommandEncoder, profiler?: GpuProfiler | null): void {
    if (!profiler) {
      let pass: GPUComputePassEncoder | null = null;
      let lastPipeline: GPUComputePipeline | null = null;
      for (let si = 0; si < this.segments.length; si++) {
        const ops = this.segments[si].ops;
        for (let i = 0; i < ops.length; i++) {
          const op = ops[i];
          if (op.kind === 'dispatch') {
            if (!pass) {
              pass = encoder.beginComputePass();
              lastPipeline = null;
            }
            if (op.pipeline !== lastPipeline) {
              pass.setPipeline(op.pipeline);
              lastPipeline = op.pipeline;
            }
            pass.setBindGroup(0, op.bindGroup);
            pass.dispatchWorkgroups(op.workgroups[0], op.workgroups[1], op.workgroups[2]);
          } else {
            if (pass) {
              pass.end();
              pass = null;
            }
            encodeTransfer(encoder, op);
          }
        }
      }
      if (pass) pass.end();
      return;
    }
    for (const seg of this.segments) {
      if (!seg.ops.length) continue;
      let pass: GPUComputePassEncoder | null = null;
      let lastPipeline: GPUComputePipeline | null = null;
      let first = true;
      for (const op of seg.ops) {
        if (op.kind === 'dispatch') {
          if (!pass) {
            pass = encoder.beginComputePass(profiler.passDescriptor(first ? seg.label : `${seg.label}+`));
            first = false;
            lastPipeline = null;
          }
          if (op.pipeline !== lastPipeline) {
            pass.setPipeline(op.pipeline);
            lastPipeline = op.pipeline;
          }
          pass.setBindGroup(0, op.bindGroup);
          pass.dispatchWorkgroups(op.workgroups[0], op.workgroups[1], op.workgroups[2]);
        } else {
          if (pass) {
            pass.end();
            pass = null;
          }
          encodeTransfer(encoder, op);
        }
      }
      if (pass) pass.end();
    }
  }

  /** Encodes and submits once (convenience for tests and init-time work). */
  run(gpu: Gpu): void {
    const enc = gpu.device.createCommandEncoder({label: this.label});
    this.encode(enc);
    gpu.queue.submit([enc.finish()]);
  }
}

function encodeTransfer(encoder: GPUCommandEncoder, op: CopyOp | ClearOp): void {
  if (op.kind === 'copy') {
    encoder.copyBufferToBuffer(op.src, op.srcOffset, op.dst, op.dstOffset, op.size);
  } else {
    encoder.clearBuffer(op.buffer, op.offset, op.size);
  }
}
