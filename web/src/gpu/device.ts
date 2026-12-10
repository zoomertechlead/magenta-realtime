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
  /** The limits mode the device was created with and what was requested. */
  readonly limitsMode?: 'max' | 'minimal' | 'custom';
  readonly requestedLimits?: Readonly<Record<string, number>>;
}

/**
 * Which device limits to request:
 *  - 'max' (default, as before): the limits in `MAX_LIMITS` raised to the
 *    adapter's maximum. Convenient for kernel development, but code that
 *    happens to fit this adapter's maxima can fail validation elsewhere.
 *  - 'minimal': the WebGPU defaults plus only `ENGINE_REQUIRED_LIMITS`
 *    (what MagentaEngine needs; see there). What works on such a device
 *    works on every WebGPU device that can hold the weights. The demo, the
 *    model benchmark and EngineHost use this.
 *  - an explicit record: exactly these limits (each must be <= the
 *    adapter's), everything else at the default.
 */
export type LimitsMode = 'max' | 'minimal' | Partial<Record<keyof GPUSupportedLimits, number>>;

export interface CreateGpuOptions {
  powerPreference?: GPUPowerPreference;
  /** Device limits to request (default 'max'). */
  limits?: LimitsMode;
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

/**
 * The WebGPU default limits (spec, "Limits" table) that this runtime
 * depends on; a device created without requiredLimits has exactly these.
 */
export const WEBGPU_DEFAULT_LIMITS = {
  maxBufferSize: 268435456,
  maxStorageBufferBindingSize: 134217728,
  maxUniformBufferBindingSize: 65536,
  maxStorageBuffersPerShaderStage: 8,
  maxUniformBuffersPerShaderStage: 12,
  maxComputeWorkgroupStorageSize: 16384,
  maxComputeInvocationsPerWorkgroup: 256,
  maxComputeWorkgroupSizeX: 256,
  maxComputeWorkgroupSizeY: 256,
  maxComputeWorkgroupSizeZ: 64,
  maxComputeWorkgroupsPerDimension: 65535,
  maxBindGroups: 4,
  maxBindingsPerBindGroup: 1000,
  minStorageBufferOffsetAlignment: 256,
  minUniformBufferOffsetAlignment: 256,
} as const;

/**
 * Limits MagentaEngine (all variants, all tunings it builds by default)
 * needs above the WebGPU defaults, with the value it needs. Empty: every
 * shader and buffer of the engine fits the defaults (audited against
 * `WEBGPU_DEFAULT_LIMITS`, and test/engine/limits.test.ts builds and runs
 * the engine end to end on a device created with `limits: 'minimal'`):
 *  - weights live in arenas of min(256 MiB, maxBufferSize); the largest
 *    single tensor is the codec quantizer table (64 x 1024 x 256 f32,
 *    64 MiB) and the largest derived one the Depthformer's adapted table
 *    (37.8 MB), both under the 128 MiB default storage binding size;
 *  - no kernel binds more than 8 storage buffers (the fused matvec binds
 *    exactly 8), uses more than 256 invocations or more than 16 KiB of
 *    workgroup memory with its default launch shape / tile;
 *  - dispatch grids fold beyond 65535 workgroups per dimension.
 * Kernels with a tunable launch shape (codec tiles, Depthformer matvec
 * shapes) validate a tuning against `gpu.limits` at load and fall back
 * to the default (codec) or throw a clear error (Depthformer) when it
 * does not fit. Keep this list in sync if a kernel ever needs more.
 */
export const ENGINE_REQUIRED_LIMITS: Partial<Record<keyof GPUSupportedLimits, number>> = {};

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

  const adapterLimits = adapter.limits as unknown as Record<string, number>;
  const requiredLimits: Record<string, number> = {};
  const mode = opts.limits ?? 'max';
  if (mode === 'max') {
    for (const name of MAX_LIMITS) {
      const v = adapterLimits[name];
      if (typeof v === 'number') requiredLimits[name] = v;
    }
  } else {
    const want = (mode === 'minimal' ? ENGINE_REQUIRED_LIMITS : mode) as Record<string, number>;
    for (const [name, v] of Object.entries(want)) {
      const max = adapterLimits[name];
      if (typeof max !== 'number') throw new Error(`createGpu: unknown limit ${name}`);
      const better = name.startsWith('min') ? v >= max : v <= max;
      if (!better) {
        throw new Error(`createGpu: this GPU supports ${name} = ${max}, the engine needs ${v}`);
      }
      requiredLimits[name] = v;
    }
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
    limitsMode: typeof mode === 'string' ? mode : 'custom',
    requestedLimits: {...requiredLimits},
  };
  return gpu;
}

/** A device error reported by `watchGpuErrors`. */
export interface GpuErrorEvent {
  kind: 'validation' | 'out-of-memory' | 'internal' | 'lost';
  message: string;
}

/**
 * Makes device problems loud: every uncaptured error (validation, out of
 * memory, internal) and a device loss are passed to `onError` (default:
 * console.error) and counted. Without this, an uncaptured validation error
 * only shows up as a console warning while the GPU silently skips the
 * offending command buffer (the engine would then return stale or zero
 * audio). Returns a handle with the counts and `stop()`. Safe to call
 * several times (each listener is independent). Device loss after
 * `gpu.device.destroy()` is reported with reason 'destroyed' and is not
 * passed to `onError`.
 */
export function watchGpuErrors(
  gpu: Gpu,
  onError: (e: GpuErrorEvent) => void = (e) => console.error(`WebGPU ${e.kind}: ${e.message}`),
): {readonly count: number; readonly first: GpuErrorEvent | null; stop(): void} {
  let stopped = false;
  const state = {count: 0, first: null as GpuErrorEvent | null};
  const report = (e: GpuErrorEvent) => {
    if (stopped) return;
    state.count++;
    state.first ??= e;
    onError(e);
  };
  const listener = (ev: Event) => {
    const err = (ev as GPUUncapturedErrorEvent).error;
    const kind = typeof GPUValidationError !== 'undefined' && err instanceof GPUValidationError
      ? 'validation'
      : typeof GPUOutOfMemoryError !== 'undefined' && err instanceof GPUOutOfMemoryError
        ? 'out-of-memory'
        : 'internal';
    report({kind, message: err.message});
  };
  gpu.device.addEventListener('uncapturederror', listener);
  void gpu.lost.then((info) => {
    if (info.reason !== 'destroyed') report({kind: 'lost', message: `device lost (${info.reason}): ${info.message}`});
  });
  return {
    get count() {
      return state.count;
    },
    get first() {
      return state.first;
    },
    stop() {
      stopped = true;
      gpu.device.removeEventListener('uncapturederror', listener);
    },
  };
}

/**
 * Runs `fn` inside validation + out-of-memory + internal error scopes and
 * throws (with `what` in the message) if any GPU error was raised. Use it
 * around load / build steps so that a bad shader, binding or buffer
 * fails there, with a clear message, instead of at the first dispatch.
 */
export async function withGpuErrorScope<T>(gpu: Gpu, what: string, fn: () => Promise<T>): Promise<T> {
  const d = gpu.device;
  d.pushErrorScope('internal');
  d.pushErrorScope('out-of-memory');
  d.pushErrorScope('validation');
  let result: T | undefined;
  let thrown: unknown = null;
  try {
    result = await fn();
  } catch (e) {
    thrown = e;
  }
  const errs: string[] = [];
  for (const kind of ['validation', 'out-of-memory', 'internal']) {
    const e = await d.popErrorScope();
    if (e) errs.push(`${kind}: ${e.message}`);
  }
  if (thrown) {
    if (errs.length && thrown instanceof Error) thrown.message += `\n(GPU errors during ${what}: ${errs.join('; ')})`;
    throw thrown;
  }
  if (errs.length) throw new Error(`GPU error during ${what} on ${describeGpu(gpu)}:\n  ${errs.join('\n  ')}`);
  return result as T;
}

/** One-line human-readable description, e.g. for test/bench output. */
export function describeGpu(gpu: Pick<Gpu, 'adapterInfo' | 'limits' | 'features'>): string {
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
