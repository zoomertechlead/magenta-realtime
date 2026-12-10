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
 * GPU timing.
 *
 * `GpuProfiler` — attach to `Plan.encode()` / `StepRunner`. With the
 * `timestamp-query` feature, every plan segment becomes its own compute pass
 * with begin/end timestamps and you get per-segment GPU time. Without it, only
 * whole-step wall time (submit -> onSubmittedWorkDone) is recorded, under the
 * label "(step wall)".
 *
 * `profileSegmentsWall()` — feature-independent fallback: submits each
 * segment separately and waits for it, giving per-segment wall time including
 * submit overhead. Use for coarse attribution on devices without timestamps.
 *
 * Note: browsers may quantize timestamps (Chrome: 100 us unless
 * --enable-dawn-features=allow_unsafe_apis); average over many steps.
 */

import type {Gpu} from './device.js';
import type {Plan} from './plan.js';

export interface SegmentStat {
  label: string;
  count: number;
  totalMs: number;
  meanMs: number;
  minMs: number;
  maxMs: number;
}

class StatAccumulator {
  private readonly stats = new Map<string, SegmentStat>();
  add(label: string, ms: number): void {
    let s = this.stats.get(label);
    if (!s) {
      s = {label, count: 0, totalMs: 0, meanMs: 0, minMs: Infinity, maxMs: 0};
      this.stats.set(label, s);
    }
    s.count++;
    s.totalMs += ms;
    s.meanMs = s.totalMs / s.count;
    s.minMs = Math.min(s.minMs, ms);
    s.maxMs = Math.max(s.maxMs, ms);
  }
  summary(): SegmentStat[] {
    return [...this.stats.values()];
  }
  reset(): void {
    this.stats.clear();
  }
}

interface Staging {
  buffer: GPUBuffer;
  busy: boolean;
}

export class GpuProfiler {
  readonly mode: 'timestamp' | 'wall';
  private readonly querySet: GPUQuerySet | null = null;
  private readonly resolveBuffer: GPUBuffer | null = null;
  private readonly staging: Staging[] = [];
  private labels: string[] = [];
  private readonly acc = new StatAccumulator();
  private wallStart = 0;

  constructor(private readonly gpu: Gpu, private readonly maxPasses = 128) {
    this.mode = gpu.features.timestampQuery ? 'timestamp' : 'wall';
    if (this.mode === 'timestamp') {
      this.querySet = gpu.device.createQuerySet({type: 'timestamp', count: maxPasses * 2});
      this.resolveBuffer = gpu.device.createBuffer({
        label: 'profiler-resolve',
        size: maxPasses * 16,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      for (let i = 0; i < 3; i++) {
        this.staging.push({
          buffer: gpu.device.createBuffer({
            label: `profiler-staging-${i}`,
            size: maxPasses * 16,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
          }),
          busy: false,
        });
      }
    }
  }

  /** Call before encoding a step. */
  beginFrame(): void {
    this.labels = [];
    this.wallStart = performance.now();
  }

  /** Pass descriptor for one plan segment (used by Plan.encode). */
  passDescriptor(label: string): GPUComputePassDescriptor {
    if (!this.querySet) return {label};
    const i = this.labels.length;
    if (i >= this.maxPasses) {
      throw new Error(`GpuProfiler: more than ${this.maxPasses} passes in one frame`);
    }
    this.labels.push(label);
    return {
      label,
      timestampWrites: {
        querySet: this.querySet,
        beginningOfPassWriteIndex: 2 * i,
        endOfPassWriteIndex: 2 * i + 1,
      },
    };
  }

  private pending: Staging | null = null;
  private pendingLabels: string[] = [];

  /** Call after Plan.encode, before finish(). */
  resolve(encoder: GPUCommandEncoder): void {
    this.pending = null;
    if (!this.querySet || !this.labels.length) return;
    const st = this.staging.find((s) => !s.busy);
    if (!st) return; // drop this frame's timings rather than stall
    const n = this.labels.length * 2;
    encoder.resolveQuerySet(this.querySet, 0, n, this.resolveBuffer!, 0);
    encoder.copyBufferToBuffer(this.resolveBuffer!, 0, st.buffer, 0, n * 8);
    st.busy = true;
    this.pending = st;
    this.pendingLabels = this.labels;
  }

  /** Call after submit. Resolves when this frame's timings are accumulated. */
  async collect(): Promise<void> {
    if (this.mode === 'wall') {
      const t0 = this.wallStart;
      await this.gpu.queue.onSubmittedWorkDone();
      this.acc.add('(step wall)', performance.now() - t0);
      return;
    }
    const st = this.pending;
    const labels = this.pendingLabels;
    this.pending = null;
    if (!st) return;
    await st.buffer.mapAsync(GPUMapMode.READ, 0, labels.length * 16);
    const ts = new BigUint64Array(st.buffer.getMappedRange(0, labels.length * 16));
    let frameNs = 0;
    for (let i = 0; i < labels.length; i++) {
      const ns = Number(ts[2 * i + 1] - ts[2 * i]);
      if (ns >= 0 && ns < 1e11) {
        this.acc.add(labels[i], ns / 1e6);
        frameNs += ns;
      }
    }
    this.acc.add('(sum of passes)', frameNs / 1e6);
    st.buffer.unmap();
    st.busy = false;
  }

  summary(): SegmentStat[] {
    return this.acc.summary();
  }

  reset(): void {
    this.acc.reset();
  }

  /** Compact text table of the summary. */
  table(): string {
    const rows = this.summary();
    return formatStats(rows);
  }

  destroy(): void {
    this.querySet?.destroy();
    this.resolveBuffer?.destroy();
    for (const s of this.staging) s.buffer.destroy();
  }
}

export function formatStats(rows: SegmentStat[]): string {
  const w = Math.max(8, ...rows.map((r) => r.label.length));
  const lines = [`${'segment'.padEnd(w)}  ${'mean ms'.padStart(9)} ${'min'.padStart(9)} ${'max'.padStart(9)}  n`];
  for (const r of rows) {
    lines.push(
      `${r.label.padEnd(w)}  ${r.meanMs.toFixed(3).padStart(9)} ${r.minMs.toFixed(3).padStart(9)} ${r.maxMs.toFixed(3).padStart(9)}  ${r.count}`,
    );
  }
  return lines.join('\n');
}

/**
 * Wall-clock per-segment profile: each segment is submitted alone and awaited.
 * Includes submit + scheduling overhead; useful when timestamps are missing.
 */
export async function profileSegmentsWall(gpu: Gpu, plan: Plan, iterations = 10): Promise<SegmentStat[]> {
  const acc = new StatAccumulator();
  const parts = plan.splitSegments();
  for (let it = 0; it < iterations; it++) {
    for (const p of parts) {
      const t0 = performance.now();
      p.run(gpu);
      await gpu.queue.onSubmittedWorkDone();
      acc.add(p.label, performance.now() - t0);
    }
  }
  return acc.summary();
}
