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
 * Device acquisition. `createGpu()` returns the `Gpu` context object every
 * other part of the runtime takes as its first argument.
 */

import {PipelineCache} from './shaders.js';

/** Optional features we know how to use. Detected, requested if present. */
export interface GpuFeatures {
  /** WGSL `enable f16;` is available. */
  shaderF16: boolean;
  /** Timestamp queries on compute passes (used by GpuProfiler). */
  timestampQuery: boolean;
  /** WGSL subgroup builtins (`enable subgroups;`). */
  subgroups: boolean;
}

export interface GpuAdapterSummary {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
  /** True for CPU software adapters such as SwiftShader. */
  isFallback: boolean;
}

/** The runtime's device context. Cheap to pass around; create once. */
export interface Gpu {
  readonly adapter: GPUAdapter;
  readonly device: GPUDevice;
  readonly queue: GPUQueue;
  readonly limits: GPUSupportedLimits;
  readonly features: GpuFeatures;
  readonly adapterInfo: GpuAdapterSummary;
  /** Shared shader-module / pipeline cache (async compilation). */
  readonly pipelines: PipelineCache;
  /** Resolves when the device is lost (never rejects). */
  readonly lost: Promise<GPUDeviceLostInfo>;
}

export interface CreateGpuOptions {
  powerPreference?: GPUPowerPreference;
  /** Request these features even if not in our known list (must exist). */
  extraFeatures?: GPUFeatureName[];
  /** Disable optional features (e.g. to test the fallback paths). */
  disableFeatures?: Array<keyof GpuFeatures>;
}

/**
 * Limits we raise to the adapter's maximum. Everything else stays at the
 * WebGPU default so code that works here works everywhere.
 */
const MAX_LIMITS: Array<keyof GPUSupportedLimits> = [
  'maxBufferSize',
  'maxStorageBufferBindingSize',
  'maxUniformBufferBindingSize',
  'maxStorageBuffersPerShaderStage',
  'maxUniformBuffersPerShaderStage',
  'maxComputeWorkgroupStorageSize',
  'maxComputeInvocationsPerWorkgroup',
  'maxComputeWorkgroupSizeX',
  'maxComputeWorkgroupSizeY',
  'maxComputeWorkgroupSizeZ',
  'maxComputeWorkgroupsPerDimension',
  'maxBindGroups',
  'maxBindingsPerBindGroup',
];

export async function createGpu(opts: CreateGpuOptions = {}): Promise<Gpu> {
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    throw new Error(
      'WebGPU is not available (navigator.gpu is undefined). Use a ' +
        'WebGPU-capable browser on a secure origin (https or localhost).',
    );
  }
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: opts.powerPreference ?? 'high-performance',
  });
  if (!adapter) throw new Error('navigator.gpu.requestAdapter() returned null');

  const disabled = new Set(opts.disableFeatures ?? []);
  const want: Array<[keyof GpuFeatures, GPUFeatureName]> = [
    ['shaderF16', 'shader-f16'],
    ['timestampQuery', 'timestamp-query'],
    ['subgroups', 'subgroups' as GPUFeatureName],
  ];
  const requiredFeatures: GPUFeatureName[] = [];
  const features: GpuFeatures = {
    shaderF16: false,
    timestampQuery: false,
    subgroups: false,
  };
  for (const [key, name] of want) {
    if (adapter.features.has(name) && !disabled.has(key)) {
      requiredFeatures.push(name);
      features[key] = true;
    }
  }
  for (const f of opts.extraFeatures ?? []) requiredFeatures.push(f);

  const requiredLimits: Record<string, number> = {};
  for (const name of MAX_LIMITS) {
    const v = (adapter.limits as unknown as Record<string, number>)[name];
    if (typeof v === 'number') requiredLimits[name] = v;
  }

  const device = await adapter.requestDevice({requiredFeatures, requiredLimits});
  const info = adapter.info ?? ({} as GPUAdapterInfo);
  const adapterInfo: GpuAdapterSummary = {
    vendor: info.vendor ?? '',
    architecture: info.architecture ?? '',
    device: info.device ?? '',
    description: info.description ?? '',
    isFallback:
      (info as unknown as {isFallbackAdapter?: boolean}).isFallbackAdapter ??
      /swiftshader/i.test(`${info.vendor} ${info.architecture} ${info.description}`),
  };
  const gpu: Gpu = {
    adapter,
    device,
    queue: device.queue,
    limits: device.limits,
    features,
    adapterInfo,
    pipelines: new PipelineCache(device),
    lost: device.lost,
  };
  return gpu;
}

/** One-line human-readable description, e.g. for test/bench output. */
export function describeGpu(gpu: Gpu): string {
  const a = gpu.adapterInfo;
  const f = Object.entries(gpu.features)
    .filter(([, v]) => v)
    .map(([k]) => k);
  const mib = (n: number) => `${Math.round(n / 1048576)} MiB`;
  return (
    `${a.vendor || '?'} / ${a.architecture || '?'} / ${a.description || a.device || '?'}` +
    `${a.isFallback ? ' [software/fallback adapter]' : ''}; ` +
    `maxBufferSize=${mib(gpu.limits.maxBufferSize)}, ` +
    `maxStorageBufferBindingSize=${mib(gpu.limits.maxStorageBufferBindingSize)}, ` +
    `maxStorageBuffersPerShaderStage=${gpu.limits.maxStorageBuffersPerShaderStage}; ` +
    `features=[${f.join(', ')}]`
  );
}
