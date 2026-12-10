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

/** Counts WebGPU object creation, submits, maps and queue writes while `fn` runs. */

export interface GpuCallCounts {
  createBuffer: number;
  createBindGroup: number;
  createComputePipeline: number;
  createShaderModule: number;
  createCommandEncoder: number;
  beginComputePass: number;
  submit: number;
  mapAsync: number;
  writeBuffer: number;
  writeBufferBytes: number;
}

export async function countGpuCalls<T>(device: GPUDevice, fn: () => Promise<T>): Promise<{result: T; counts: GpuCallCounts}> {
  const counts: GpuCallCounts = {
    createBuffer: 0, createBindGroup: 0, createComputePipeline: 0, createShaderModule: 0, createCommandEncoder: 0,
    beginComputePass: 0, submit: 0, mapAsync: 0, writeBuffer: 0, writeBufferBytes: 0,
  };
  const restore: Array<() => void> = [];
  const wrapOwn = (obj: object, name: string, onCall: (args: unknown[]) => void) => {
    const o = obj as Record<string, unknown>;
    const orig = o[name] as (...a: unknown[]) => unknown;
    o[name] = function (this: unknown, ...args: unknown[]) {
      onCall(args);
      return orig.apply(this, args);
    };
    restore.push(() => delete o[name]);
  };
  const wrapProto = (proto: object, name: string, onCall: () => void) => {
    const p = proto as Record<string, unknown>;
    const orig = p[name] as (...a: unknown[]) => unknown;
    p[name] = function (this: unknown, ...args: unknown[]) {
      onCall();
      return orig.apply(this, args);
    };
    restore.push(() => (p[name] = orig));
  };
  for (const n of ['createBuffer', 'createBindGroup', 'createShaderModule', 'createCommandEncoder'] as const) {
    wrapOwn(device, n, () => counts[n]++);
  }
  wrapOwn(device, 'createComputePipeline', () => counts.createComputePipeline++);
  wrapOwn(device, 'createComputePipelineAsync', () => counts.createComputePipeline++);
  wrapOwn(device.queue, 'submit', () => counts.submit++);
  wrapOwn(device.queue, 'writeBuffer', (a) => {
    counts.writeBuffer++;
    const data = a[2] as ArrayBuffer | ArrayBufferView;
    counts.writeBufferBytes += (a[4] as number | undefined) ?? data.byteLength;
  });
  wrapProto(GPUCommandEncoder.prototype, 'beginComputePass', () => counts.beginComputePass++);
  wrapProto(GPUBuffer.prototype, 'mapAsync', () => counts.mapAsync++);
  try {
    const result = await fn();
    return {result, counts};
  } finally {
    for (const r of restore.reverse()) r();
  }
}
