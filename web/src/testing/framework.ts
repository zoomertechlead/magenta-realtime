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
 * In-page test framework. Test files call `test(name, fn, opts)` at module
 * load; the harness page (test/index.html, driven headless by
 * scripts/test.mjs or opened in a browser) calls `runTests()`.
 *
 * Every test runs inside GPU error scopes (validation, out-of-memory,
 * internal) and with an `uncapturederror` listener, and waits for the queue
 * to drain before the scopes are popped: any GPU error fails the test, even
 * if the test's own assertions passed. Shader compile errors surface as
 * exceptions from the PipelineCache with the WGSL source excerpt.
 */

import {createGpu, describeGpu, type Gpu} from '../gpu/device.js';
import {createTensor, readTensor, type DType, type Tensor} from '../gpu/buffers.js';
import {SkipError} from './expect.js';

export interface TestOptions {
  /** Per-test timeout in ms (default 60 s, slow tests 600 s). */
  timeout?: number;
  /** Slow tests only run with --slow. */
  slow?: boolean;
  /** Free-form tags; 'probe' tests only run with --probes. */
  tags?: string[];
  skip?: boolean | string;
}

export interface TestContext {
  readonly gpu: Gpu;
  readonly name: string;
  log(...args: unknown[]): void;
  /** Creates a GPU tensor destroyed after the test. */
  tensor(data: ArrayBufferView | number[], shape?: readonly number[], dtype?: DType): Tensor;
  /** Zero-initialized GPU tensor destroyed after the test. */
  zeros(shape: readonly number[], dtype?: DType): Tensor;
  /** Reads a tensor back (slow path). */
  read(t: Tensor): Promise<Float32Array | Int32Array | Uint32Array | Uint16Array>;
  readF32(t: Tensor): Promise<Float32Array>;
  readU32(t: Tensor): Promise<Uint32Array>;
  /** Registers a cleanup callback. */
  defer(fn: () => void): void;
}

export interface TestDef {
  name: string;
  fn: (t: TestContext) => Promise<void> | void;
  opts: TestOptions;
  file?: string;
}

export interface TestResult {
  name: string;
  status: 'pass' | 'fail' | 'skip';
  ms: number;
  error?: string;
  logs: string[];
}

const registry: TestDef[] = [];
let currentFile = '';

/** Called by the generated test entry before importing each file. */
export function setCurrentFile(f: string): void {
  currentFile = f;
}

export function test(name: string, fn: TestDef['fn'], opts: TestOptions = {}): void {
  if (registry.some((t) => t.name === name)) throw new Error(`duplicate test name: ${name}`);
  registry.push({name, fn, opts, file: currentFile});
}

/** Shorthand for a slow test. */
test.slow = (name: string, fn: TestDef['fn'], opts: TestOptions = {}) => test(name, fn, {...opts, slow: true});
test.skip = (name: string, fn: TestDef['fn'], opts: TestOptions = {}) =>
  test(name, fn, {...opts, skip: opts.skip ?? true});

export function listTests(): TestDef[] {
  return registry.slice();
}

// ---------------------------------------------------------------------------

let sharedGpu: Gpu | null = null;
let deviceLost = false;
/** Stack of collectors for uncaptured errors (innermost test first). */
const uncapturedSinks: string[][] = [];

export async function getTestGpu(): Promise<Gpu> {
  if (sharedGpu && !deviceLost) return sharedGpu;
  sharedGpu = await createGpu();
  deviceLost = false;
  const gpu = sharedGpu;
  gpu.device.addEventListener('uncapturederror', (ev) => {
    const msg = `uncaptured GPU error: ${(ev as GPUUncapturedErrorEvent).error.message}`;
    const sink = uncapturedSinks[uncapturedSinks.length - 1];
    if (sink) sink.push(msg);
    else console.error(msg);
  });
  void gpu.lost.then((info) => {
    if (gpu === sharedGpu) deviceLost = true;
    console.error(`GPU device lost: ${info.reason} ${info.message}`);
  });
  return gpu;
}

function withTimeout<T>(p: Promise<T>, ms: number, what: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout>;
  return Promise.race([
    p.finally(() => clearTimeout(timer)),
    new Promise<T>((_, rej) => {
      timer = setTimeout(() => rej(new Error(`timeout after ${ms} ms (${what})`)), ms);
    }),
  ]);
}

function errText(e: unknown): string {
  if (e instanceof Error) {
    const stack = e.stack && !e.stack.includes(e.message) ? `\n${e.stack}` : '';
    const ownStack = e.name === 'AssertionError' || e.name === 'ShaderError' ? '' : stack;
    return `${e.name}: ${e.message}${ownStack}`;
  }
  return String(e);
}

/** Runs one test definition with error scopes; never throws. */
export async function runOne(def: TestDef): Promise<TestResult> {
  const logs: string[] = [];
  const t0 = performance.now();
  if (def.opts.skip) {
    return {name: def.name, status: 'skip', ms: 0, logs, error: typeof def.opts.skip === 'string' ? def.opts.skip : undefined};
  }
  const gpu = await getTestGpu();
  const device = gpu.device;
  const cleanups: Array<() => void> = [];
  const owned: GPUBuffer[] = [];
  const ctx: TestContext = {
    gpu,
    name: def.name,
    log: (...args) => logs.push(args.map((a) => (typeof a === 'string' ? a : JSON.stringify(a))).join(' ')),
    tensor(data, shape, dtype) {
      const arr = Array.isArray(data) ? new Float32Array(data) : data;
      const dt: DType =
        dtype ?? (arr instanceof Uint32Array ? 'u32' : arr instanceof Int32Array ? 'i32' : arr instanceof Uint16Array ? 'f16' : 'f32');
      const n = arr.byteLength / (dt === 'f16' ? 2 : 4);
      const t = createTensor(gpu, shape ?? [n], dt, {init: arr, label: `${def.name}:tensor`});
      owned.push(t.buffer);
      return t;
    },
    zeros(shape, dtype = 'f32') {
      const t = createTensor(gpu, shape, dtype, {label: `${def.name}:zeros`});
      owned.push(t.buffer);
      return t;
    },
    read: (t) => readTensor(gpu, t),
    readF32: async (t) => {
      const a = await readTensor(gpu, t);
      if (!(a instanceof Float32Array)) throw new Error('readF32 on non-f32 tensor');
      return a;
    },
    readU32: async (t) => {
      const a = await readTensor(gpu, t);
      return a instanceof Uint32Array ? a : new Uint32Array(a.buffer, a.byteOffset, a.length);
    },
    defer: (fn) => cleanups.push(fn),
  };
  const uncaptured: string[] = [];
  uncapturedSinks.push(uncaptured);
  device.pushErrorScope('internal');
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  let error: string | undefined;
  let status: TestResult['status'] = 'pass';
  const timeout = def.opts.timeout ?? (def.opts.slow ? 600_000 : 60_000);
  let timedOut = false;
  try {
    await withTimeout(Promise.resolve().then(() => def.fn(ctx)), timeout, def.name);
    await withTimeout(device.queue.onSubmittedWorkDone(), timeout, 'GPU queue drain');
  } catch (e) {
    if (e instanceof SkipError) {
      status = 'skip';
      error = e.message;
    } else {
      status = 'fail';
      error = errText(e);
      timedOut = /^Error: timeout after/.test(error);
    }
  }
  const scopeErrors: string[] = [];
  for (const kind of ['validation', 'out-of-memory', 'internal']) {
    try {
      const e = await withTimeout(device.popErrorScope(), 10_000, 'popErrorScope');
      if (e) scopeErrors.push(`GPU ${kind} error: ${e.message}`);
    } catch (e) {
      scopeErrors.push(`popErrorScope(${kind}) failed: ${errText(e)}`);
    }
  }
  uncapturedSinks.pop();
  for (const f of cleanups.reverse()) {
    try {
      f();
    } catch (e) {
      scopeErrors.push(`cleanup failed: ${errText(e)}`);
    }
  }
  for (const b of owned) b.destroy();
  const gpuErrors = [...scopeErrors, ...uncaptured];
  if (deviceLost) gpuErrors.push('GPU device was lost during the test');
  if (gpuErrors.length) {
    status = 'fail';
    error = [error, ...gpuErrors].filter(Boolean).join('\n');
  }
  if (timedOut) {
    // The test body may still be running; don't let it interfere.
    deviceLost = true;
  }
  return {name: def.name, status, ms: performance.now() - t0, error, logs};
}

export interface RunOptions {
  /** Substring (case-insensitive) or /regex/ on test name or file. */
  filter?: string[];
  slow?: boolean;
  probes?: boolean;
  onResult?: (r: TestResult, def: TestDef) => void;
}

export function selectTests(opts: RunOptions): {run: TestDef[]; skipped: TestDef[]} {
  const pats = (opts.filter ?? []).filter(Boolean).map((f) => {
    const m = /^\/(.*)\/([a-z]*)$/.exec(f);
    return m ? new RegExp(m[1], m[2] || 'i') : f.toLowerCase();
  });
  const run: TestDef[] = [];
  const skipped: TestDef[] = [];
  for (const d of registry) {
    const hay = `${d.file ?? ''} ${d.name}`;
    const match =
      !pats.length || pats.some((p) => (typeof p === 'string' ? hay.toLowerCase().includes(p) : p.test(hay)));
    if (!match) continue;
    const isProbe = d.opts.tags?.includes('probe');
    if ((d.opts.slow && !opts.slow) || (isProbe && !opts.probes)) skipped.push(d);
    else run.push(d);
  }
  return {run, skipped};
}

export async function runTests(opts: RunOptions = {}): Promise<{results: TestResult[]; adapter: string}> {
  const gpu = await getTestGpu();
  const adapter = describeGpu(gpu);
  const {run, skipped} = selectTests(opts);
  const results: TestResult[] = [];
  for (const d of skipped) {
    const r: TestResult = {
      name: d.name,
      status: 'skip',
      ms: 0,
      logs: [],
      error: d.opts.slow ? 'slow (use --slow)' : 'probe (use --probes)',
    };
    results.push(r);
    opts.onResult?.(r, d);
  }
  for (const d of run) {
    const r = await runOne(d);
    results.push(r);
    opts.onResult?.(r, d);
  }
  return {results, adapter};
}
