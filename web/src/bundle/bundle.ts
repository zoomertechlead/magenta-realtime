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
 * Reader for the `mrt-web-bundle` format defined by web/tools/bundle.py
 * (manifest.json + little-endian row-major shards). Used both for weights
 * (`/models/<name>/`) and golden test vectors (`/testdata/<name>/`).
 *
 *   const b = await openBundle('/models/mrt2_small', {cache: true});
 *   // CPU (test vectors):
 *   const t = await b.readTensors(['x', 'y']);          // Map<name, typed array>
 *   // GPU (weights):
 *   const w = await b.upload(gpu, {
 *     dtype: (name, info) => 'f32',                     // or 'f16' / 'keep'
 *     transpose: (name, info) => name.endsWith('/kernel'),
 *     onProgress: (p) => console.log(p.loadedBytes / p.totalBytes),
 *   });
 *   w.get('params/.../kernel')                         // Tensor view
 *
 * Shards are streamed (fetch body reader) into one preallocated buffer per
 * shard; tensors are converted and uploaded as soon as their bytes have
 * arrived, and the shard buffer is dropped right after the shard is done.
 * With `cache: true` shards are stored in the Cache API, keyed by a hash of
 * manifest.json, so a re-export invalidates them and old versions are
 * deleted.
 */

import type {Gpu} from '../gpu/device.js';
import {DTYPE_BYTES, numel, type DType, type Tensor} from '../gpu/buffers.js';
import {f16ToF32, f32ToF16} from './f16.js';

export const BUNDLE_FORMAT = 'mrt-web-bundle';
export const BUNDLE_VERSION = 1;

export type BundleDType = 'float32' | 'float16' | 'int32' | 'uint32' | 'int16' | 'uint16' | 'int8' | 'uint8';

export interface TensorInfo {
  dtype: BundleDType;
  shape: number[];
  shard: number;
  offset: number;
  nbytes: number;
}

export interface Manifest {
  format: string;
  version: number;
  meta: Record<string, unknown>;
  shards: Array<{file: string; bytes: number}>;
  tensors: Record<string, TensorInfo>;
}

export interface Progress {
  loadedBytes: number;
  totalBytes: number;
  /** Bytes that came from the persistent cache. */
  cachedBytes: number;
  shard: number;
  shardCount: number;
}

export type CpuArray = Float32Array | Uint16Array | Int32Array | Uint32Array | Int16Array | Int8Array | Uint8Array;

const BYTES: Record<BundleDType, number> = {
  float32: 4,
  float16: 2,
  int32: 4,
  uint32: 4,
  int16: 2,
  uint16: 2,
  int8: 1,
  uint8: 1,
};

export function validateManifest(m: unknown, where = 'manifest'): Manifest {
  const man = m as Manifest;
  if (!man || man.format !== BUNDLE_FORMAT) throw new Error(`${where}: not a ${BUNDLE_FORMAT} manifest`);
  if (man.version !== BUNDLE_VERSION) throw new Error(`${where}: unsupported version ${man.version}`);
  if (!Array.isArray(man.shards) || typeof man.tensors !== 'object') throw new Error(`${where}: malformed`);
  for (const [name, t] of Object.entries(man.tensors)) {
    if (!(t.dtype in BYTES)) throw new Error(`${where}: tensor ${name} has unsupported dtype ${t.dtype}`);
    const n = t.shape.reduce((a, b) => a * b, 1);
    if (n * BYTES[t.dtype] !== t.nbytes) throw new Error(`${where}: tensor ${name} nbytes mismatch`);
    const shard = man.shards[t.shard];
    if (!shard || t.offset + t.nbytes > shard.bytes) throw new Error(`${where}: tensor ${name} out of shard bounds`);
  }
  return man;
}

/** 53-bit string hash (cyrb53), used to version cache entries. */
export function hashString(s: string): string {
  let h1 = 0xdeadbeef;
  let h2 = 0x41c6ce57;
  for (let i = 0; i < s.length; i++) {
    const ch = s.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(36);
}

/** View of the raw bytes of a tensor as its CPU typed array (no copy). */
export function viewAs(dtype: BundleDType, bytes: Uint8Array): CpuArray {
  const {buffer, byteOffset, byteLength} = bytes;
  // Bundles align tensors to 16 bytes, so views are always aligned.
  switch (dtype) {
    case 'float32':
      return new Float32Array(buffer, byteOffset, byteLength / 4);
    case 'float16':
      return new Uint16Array(buffer, byteOffset, byteLength / 2);
    case 'int32':
      return new Int32Array(buffer, byteOffset, byteLength / 4);
    case 'uint32':
      return new Uint32Array(buffer, byteOffset, byteLength / 4);
    case 'int16':
      return new Int16Array(buffer, byteOffset, byteLength / 2);
    case 'uint16':
      return new Uint16Array(buffer, byteOffset, byteLength / 2);
    case 'int8':
      return new Int8Array(buffer, byteOffset, byteLength);
    case 'uint8':
      return new Uint8Array(buffer, byteOffset, byteLength);
  }
}

export interface OpenBundleOptions {
  /** Use the Cache API for shards (default false). */
  cache?: boolean;
  /** Cache name (default 'mrt-web-bundles'). */
  cacheName?: string;
  fetchInit?: RequestInit;
}

/** Device dtype choice for one tensor: 'keep' = natural mapping. */
export type UploadDType = 'keep' | 'f32' | 'f16';

export interface UploadOptions {
  /** Which tensors to upload (default all). */
  select?: (name: string, info: TensorInfo) => boolean;
  /**
   * Device dtype per tensor. 'keep': float32->f32, float16->f16 (packed),
   * int*->i32, uint*->u32 (8/16-bit ints are widened). 'f32': floats become
   * f32 (f16 expanded). 'f16': floats become packed f16.
   */
  dtype?: (name: string, info: TensorInfo) => UploadDType;
  /**
   * Transpose a tensor while uploading: shape [d0, ...rest] is uploaded as
   * [prod(rest), d0] (e.g. JAX Dense kernel [in, out] -> 'oi' [out, in]).
   */
  transpose?: (name: string, info: TensorInfo) => boolean;
  /** Max bytes per arena buffer (default min(256 MiB, maxBufferSize)). */
  arenaBytes?: number;
  onProgress?: (p: Progress) => void;
  label?: string;
}

export class WeightStore {
  constructor(
    readonly tensors: Map<string, Tensor>,
    readonly buffers: GPUBuffer[],
    /** Uploaded shape of transposed tensors differs from the manifest. */
    readonly transposed: Set<string>,
  ) {}

  get(name: string): Tensor {
    const t = this.tensors.get(name);
    if (!t) throw new Error(`WeightStore: no tensor "${name}"`);
    return t;
  }

  has(name: string): boolean {
    return this.tensors.has(name);
  }

  names(): string[] {
    return [...this.tensors.keys()];
  }

  get totalBytes(): number {
    return this.buffers.reduce((a, b) => a + b.size, 0);
  }

  destroy(): void {
    for (const b of this.buffers) b.destroy();
  }
}

export class Bundle {
  private constructor(
    readonly url: string,
    readonly manifest: Manifest,
    readonly version: string,
    private readonly opts: OpenBundleOptions,
  ) {}

  /** Fetches and validates manifest.json under `url` (a directory URL). */
  static async open(url: string, opts: OpenBundleOptions = {}): Promise<Bundle> {
    const base = url.replace(/\/+$/, '');
    const res = await fetch(`${base}/manifest.json`, {cache: 'no-cache', ...opts.fetchInit});
    if (!res.ok) throw new Error(`Bundle ${base}: manifest.json HTTP ${res.status}`);
    const text = await res.text();
    const manifest = validateManifest(JSON.parse(text), `${base}/manifest.json`);
    return new Bundle(base, manifest, hashString(text), opts);
  }

  get meta(): Record<string, unknown> {
    return this.manifest.meta;
  }

  names(): string[] {
    return Object.keys(this.manifest.tensors);
  }

  has(name: string): boolean {
    return name in this.manifest.tensors;
  }

  info(name: string): TensorInfo {
    const t = this.manifest.tensors[name];
    if (!t) throw new Error(`Bundle ${this.url}: no tensor "${name}"`);
    return t;
  }

  /**
   * Streams shard `i` into a new buffer. `onChunk(loadedBytes)` is called as
   * bytes arrive.
   */
  async fetchShard(i: number, onChunk?: (loaded: number, fromCache: boolean) => void): Promise<Uint8Array> {
    const out = new Uint8Array(this.manifest.shards[i].bytes);
    await this.streamShard(i, out, onChunk);
    return out;
  }

  /** Streams shard `i` into `out` (exactly shards[i].bytes long). */
  async streamShard(i: number, out: Uint8Array, onChunk?: (loaded: number, fromCache: boolean) => void): Promise<void> {
    const shard = this.manifest.shards[i];
    if (out.byteLength !== shard.bytes) throw new Error(`streamShard: buffer size ${out.byteLength} != ${shard.bytes}`);
    const url = `${this.url}/${shard.file}`;
    let res: Response | undefined;
    let fromCache = false;
    let cache: Cache | null = null;
    const key = `${url}?v=${this.version}`;
    // The Cache API is an optimization: any failure there (quota exceeded,
    // private browsing, storage disabled) degrades to "not cached" with a
    // warning and never fails the load.
    const warn = (what: string, e: unknown) => console.warn(`Bundle ${this.url}: ${what} failed, continuing without the cache: ${e instanceof Error ? e.message : e}`);
    if (this.opts.cache && typeof caches !== 'undefined') {
      try {
        cache = await caches.open(this.opts.cacheName ?? 'mrt-web-bundles');
        res = (await cache.match(key)) ?? undefined;
        fromCache = !!res;
        if (!res) {
          // Drop other versions of this shard.
          const prefix = new URL(url, location.href).href + '?v=';
          for (const req of await cache.keys()) {
            if (req.url.startsWith(prefix)) await cache.delete(req);
          }
        }
      } catch (e) {
        warn('cache lookup', e);
        cache = null;
        res = undefined;
        fromCache = false;
      }
    }
    if (fromCache && res) {
      try {
        await readInto(res, out, url, (n) => onChunk?.(n, true));
        return;
      } catch (e) {
        // A truncated / corrupt cache entry: drop it and fetch.
        warn(`reading the cached ${shard.file}`, e);
        void cache?.delete(key).catch(() => {});
      }
    }
    res = await fetch(url, this.opts.fetchInit);
    if (!res.ok) throw new Error(`Bundle ${this.url}: ${shard.file} HTTP ${res.status}`);
    await readInto(res, out, url, (n) => onChunk?.(n, false));
    if (cache) {
      // Stored after the shard was read (no tee: a slow put cannot make the
      // stream buffer a whole shard behind it); new Response(bytes) copies
      // `out` (one transient copy of one shard). Failures only warn.
      const headers = new Headers({'Content-Type': 'application/octet-stream'});
      try {
        await cache.put(key, new Response(out as Uint8Array<ArrayBuffer>, {headers}));
      } catch (e) {
        warn(`caching ${shard.file}`, e);
      }
    }
  }

  /**
   * Reads tensors into CPU typed arrays (each its own copy, so shard memory
   * is released). float16 is returned as raw Uint16Array bits unless
   * `expandF16` (then Float32Array).
   */
  async readTensors(
    names?: string[],
    opts: {expandF16?: boolean; onProgress?: (p: Progress) => void} = {},
  ): Promise<Map<string, CpuArray>> {
    const want = names ?? this.names();
    const byShard = new Map<number, string[]>();
    for (const n of want) {
      const t = this.info(n);
      byShard.set(t.shard, [...(byShard.get(t.shard) ?? []), n]);
    }
    const out = new Map<string, CpuArray>();
    const shards = [...byShard.keys()].sort((a, b) => a - b);
    const total = shards.reduce((a, s) => a + this.manifest.shards[s].bytes, 0);
    let done = 0;
    let cached = 0;
    for (const s of shards) {
      let fromCache = false;
      const bytes = await this.fetchShard(s, (loaded, fc) => {
        fromCache = fc;
        opts.onProgress?.({
          loadedBytes: done + loaded,
          totalBytes: total,
          cachedBytes: cached + (fc ? loaded : 0),
          shard: s,
          shardCount: this.manifest.shards.length,
        });
      });
      if (fromCache) cached += bytes.byteLength;
      for (const n of byShard.get(s)!) {
        const t = this.info(n);
        const raw = bytes.slice(t.offset, t.offset + t.nbytes);
        const arr = viewAs(t.dtype, raw);
        out.set(n, t.dtype === 'float16' && opts.expandF16 ? f16ToF32(arr as Uint16Array) : arr);
      }
      done += this.manifest.shards[s].bytes;
    }
    return out;
  }

  /** Convenience: one tensor as Float32Array (float16 expanded). */
  async readF32(name: string): Promise<Float32Array> {
    const m = await this.readTensors([name], {expandF16: true});
    const a = m.get(name)!;
    if (a instanceof Float32Array) return a;
    return Float32Array.from(a as ArrayLike<number>);
  }

  /** Uploads (selected) tensors into packed GPU arena buffers. */
  async upload(gpu: Gpu, opts: UploadOptions = {}): Promise<WeightStore> {
    const sel = Object.entries(this.manifest.tensors).filter(([n, t]) => !opts.select || opts.select(n, t));
    // ---- plan the layout ----
    const alignB = Math.max(256, gpu.limits.minStorageBufferOffsetAlignment);
    const arenaMax = Math.min(opts.arenaBytes ?? 256 * 1024 * 1024, gpu.limits.maxBufferSize);
    interface Placement {
      name: string;
      info: TensorInfo;
      dtype: DType;
      shape: number[];
      transpose: boolean;
      arena: number;
      offset: number;
      bytes: number;
    }
    const placements: Placement[] = [];
    const arenaSizes: number[] = [];
    for (const [name, info] of sel) {
      const choice = opts.dtype?.(name, info) ?? 'keep';
      const dtype = deviceDtype(info.dtype, choice, name);
      const transpose = opts.transpose?.(name, info) ?? false;
      let shape = info.shape.slice();
      if (transpose) {
        if (shape.length < 2) throw new Error(`upload: cannot transpose ${name} with shape [${shape}]`);
        shape = [numel(shape.slice(1)), shape[0]];
      }
      const bytes = numel(info.shape) * DTYPE_BYTES[dtype];
      if (bytes > gpu.limits.maxStorageBufferBindingSize) {
        throw new Error(`upload: ${name} (${bytes} B) exceeds maxStorageBufferBindingSize`);
      }
      let a = arenaSizes.length - 1;
      if (a < 0 || Math.ceil(arenaSizes[a] / alignB) * alignB + bytes > arenaMax) {
        arenaSizes.push(0);
        a++;
      }
      const offset = Math.ceil(arenaSizes[a] / alignB) * alignB;
      arenaSizes[a] = offset + bytes;
      placements.push({name, info, dtype, shape, transpose, arena: a, offset, bytes});
    }
    const label = opts.label ?? this.url.split('/').pop() ?? 'weights';
    const buffers = arenaSizes.map((size, i) =>
      gpu.device.createBuffer({
        label: `${label}.arena${i}`,
        size: Math.max(16, Math.ceil(size / 16) * 16),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      }),
    );
    const tensors = new Map<string, Tensor>();
    const transposed = new Set<string>();
    for (const p of placements) {
      tensors.set(p.name, {buffer: buffers[p.arena], byteOffset: p.offset, shape: p.shape, dtype: p.dtype, label: p.name});
      if (p.transpose) transposed.add(p.name);
    }
    // ---- stream shards and upload as tensors complete ----
    const byShard = new Map<number, Placement[]>();
    for (const p of placements) byShard.set(p.info.shard, [...(byShard.get(p.info.shard) ?? []), p]);
    for (const list of byShard.values()) list.sort((x, y) => x.info.offset - y.info.offset);
    const shards = [...byShard.keys()].sort((a, b) => a - b);
    const total = shards.reduce((a, s) => a + this.manifest.shards[s].bytes, 0);
    let done = 0;
    let cached = 0;
    for (const s of shards) {
      const list = byShard.get(s)!;
      let next = 0;
      // One shard-sized buffer at a time; tensors are converted and uploaded
      // as soon as their bytes have arrived, then the buffer is dropped.
      const shardBytes = new Uint8Array(this.manifest.shards[s].bytes);
      const pump = (loaded: number) => {
        while (next < list.length && list[next].info.offset + list[next].info.nbytes <= loaded) {
          const p = list[next++];
          uploadOne(gpu, buffers[p.arena], p.offset, p.info, p.dtype, p.transpose,
            shardBytes.subarray(p.info.offset, p.info.offset + p.info.nbytes));
        }
      };
      let fromCache = false;
      await this.streamShard(s, shardBytes, (loaded, fc) => {
        fromCache = fc;
        pump(loaded);
        opts.onProgress?.({
          loadedBytes: done + loaded,
          totalBytes: total,
          cachedBytes: cached + (fc ? loaded : 0),
          shard: s,
          shardCount: this.manifest.shards.length,
        });
      });
      pump(Infinity);
      done += this.manifest.shards[s].bytes;
      if (fromCache) cached += this.manifest.shards[s].bytes;
    }
    return new WeightStore(tensors, buffers, transposed);
  }
}

async function readInto(res: Response, out: Uint8Array, url: string, onChunk: (n: number) => void): Promise<void> {
  if (!res.body) {
    const ab = new Uint8Array(await res.arrayBuffer());
    if (ab.byteLength !== out.byteLength) throw new Error(`${url}: expected ${out.byteLength} B, got ${ab.byteLength}`);
    out.set(ab);
    onChunk(out.byteLength);
    return;
  }
  const reader = res.body.getReader();
  let pos = 0;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    if (pos + value.byteLength > out.byteLength) throw new Error(`${url}: more bytes than the manifest says (${out.byteLength})`);
    out.set(value, pos);
    pos += value.byteLength;
    onChunk(pos);
  }
  if (pos !== out.byteLength) throw new Error(`${url}: expected ${out.byteLength} B, got ${pos}`);
}

function deviceDtype(src: BundleDType, choice: UploadDType, name: string): DType {
  const isFloat = src === 'float32' || src === 'float16';
  if (choice !== 'keep' && !isFloat) throw new Error(`upload: cannot convert ${src} tensor ${name} to ${choice}`);
  if (choice === 'f32') return 'f32';
  if (choice === 'f16') return 'f16';
  switch (src) {
    case 'float32':
      return 'f32';
    case 'float16':
      return 'f16';
    case 'int32':
    case 'int16':
    case 'int8':
      return 'i32';
    default:
      return 'u32';
  }
}

function uploadOne(
  gpu: Gpu,
  buffer: GPUBuffer,
  offset: number,
  info: TensorInfo,
  dtype: DType,
  transpose: boolean,
  raw: Uint8Array,
): void {
  // Bytes in a fresh aligned copy only when conversion is needed.
  let src: CpuArray = viewAs(info.dtype, raw);
  let data: ArrayBufferView;
  if (dtype === 'f32') {
    src = info.dtype === 'float16' ? f16ToF32(src as Uint16Array) : (src as Float32Array);
    data = transpose ? transpose2d(src as Float32Array, info.shape[0], numel(info.shape) / info.shape[0]) : src;
  } else if (dtype === 'f16') {
    let h = info.dtype === 'float32' ? f32ToF16(src as Float32Array) : (src as Uint16Array);
    if (transpose) h = transpose2d(h, info.shape[0], numel(info.shape) / info.shape[0]);
    data = h;
  } else {
    let w: Int32Array | Uint32Array =
      info.dtype === 'int32' || info.dtype === 'uint32'
        ? (src as Int32Array | Uint32Array)
        : dtype === 'i32'
          ? Int32Array.from(src as ArrayLike<number>)
          : Uint32Array.from(src as ArrayLike<number>);
    if (transpose) w = transpose2d(w, info.shape[0], numel(info.shape) / info.shape[0]);
    data = w;
  }
  // writeBuffer needs a 4-byte multiple; f16 tensors with odd counts are padded.
  if (data.byteLength % 4 !== 0) {
    const padded = new Uint8Array(Math.ceil(data.byteLength / 4) * 4);
    padded.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    data = padded;
  }
  gpu.queue.writeBuffer(buffer, offset, data.buffer, data.byteOffset, data.byteLength);
}

/** [rows, cols] -> [cols, rows] for any typed array. */
export function transpose2d<T extends Float32Array | Uint16Array | Int32Array | Uint32Array>(
  src: T,
  rows: number,
  cols: number,
): T {
  const out = new (src.constructor as new (n: number) => T)(src.length);
  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    for (let c = 0; c < cols; c++) out[c * rows + r] = src[base + c];
  }
  return out;
}

export function openBundle(url: string, opts?: OpenBundleOptions): Promise<Bundle> {
  return Bundle.open(url, opts);
}
