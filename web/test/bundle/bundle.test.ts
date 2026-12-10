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
 * Bundle loader tests against synthetic bundles written by the JS writer
 * (scripts/fixtures.mjs) and by web/tools/bundle.py itself.
 */

import spec from '../fixtures/bundle_spec.json';
import {openBundle, type Bundle, type Progress} from '../../src/bundle/bundle.js';
import {f16ToF32} from '../../src/bundle/f16.js';
import {readTensor} from '../../src/gpu/buffers.js';
import {assert, expectClose, expectEqual, skip, test, type TestContext} from '../../src/testing/index.js';

interface Spec {
  name: string;
  dtype: string;
  shape: number[];
  a: number;
  b: number;
  mod: number;
}

function expected(s: Spec): number[] {
  const n = s.shape.reduce((a, b) => a * b, 1);
  return Array.from({length: n}, (_, i) => {
    const v = (i % s.mod) * s.a + s.b;
    return s.dtype === 'float32' ? Math.fround(v) : v;
  });
}

async function open(name: string): Promise<Bundle> {
  try {
    return await openBundle(`/dist/fixtures/${name}`);
  } catch (e) {
    if (name === 'py_small' && /404/.test(String(e))) skip('py_small fixture missing (needs ../.venv with numpy)');
    throw e;
  }
}

async function checkCpu(t: TestContext, b: Bundle): Promise<void> {
  assert(JSON.stringify(b.meta) === JSON.stringify(spec.meta), 'meta round-trips');
  assert(b.manifest.shards.length > 1, 'fixture spans several shards');
  const all = await b.readTensors();
  for (const s of spec.tensors as Spec[]) {
    const info = b.info(s.name);
    assert(JSON.stringify(info.shape) === JSON.stringify(s.shape), `${s.name} shape`);
    assert(info.dtype === s.dtype, `${s.name} dtype`);
    const arr = all.get(s.name)!;
    if (s.dtype === 'float16') {
      assert(arr instanceof Uint16Array, 'f16 returned as raw bits');
      expectClose(f16ToF32(arr as Uint16Array), expected(s), {atol: 0, rtol: 0, label: s.name});
    } else {
      expectClose(Array.from(arr), expected(s), {atol: 0, rtol: 0, label: s.name});
    }
  }
  const f = await b.readTensors(['f16_odd'], {expandF16: true});
  assert(f.get('f16_odd') instanceof Float32Array, 'expandF16');
  expectClose(await b.readF32('f16_matrix'), expected((spec.tensors as Spec[])[2]), {atol: 0});
  t.log(`${b.names().length} tensors in ${b.manifest.shards.length} shards`);
}

async function checkGpu(t: TestContext, b: Bundle): Promise<void> {
  const progress: Progress[] = [];
  // Tiny arenas force several buffers; f16_matrix expanded to f32 and
  // transposed; f32_matrix compressed to packed f16; ints widened.
  const w = await b.upload(t.gpu, {
    arenaBytes: 2048,
    dtype: (name) => (name === 'f16_matrix' ? 'f32' : name === 'f32_matrix' ? 'f16' : 'keep'),
    transpose: (name) => name === 'f16_matrix' || name === 'big_kernel',
    select: (name) => name !== 'u8_vec',
    onProgress: (p) => progress.push(p),
  });
  t.defer(() => w.destroy());
  assert(!w.has('u8_vec') && w.has('i8_vec'), 'select');
  assert(w.buffers.length > 1, `expected several arenas, got ${w.buffers.length}`);
  const align = t.gpu.limits.minStorageBufferOffsetAlignment;
  for (const n of w.names()) assert(w.get(n).byteOffset % align === 0, `${n} aligned`);
  for (const s of spec.tensors as Spec[]) {
    if (s.name === 'u8_vec') continue;
    const g = w.get(s.name);
    const got = await readTensor(t.gpu, g);
    let exp = expected(s);
    if (s.name === 'f16_matrix' || s.name === 'big_kernel') {
      const [r, c] = [s.shape[0], s.shape.slice(1).reduce((a, x) => a * x, 1)];
      assert(JSON.stringify(g.shape) === JSON.stringify([c, r]), `${s.name} transposed shape ${g.shape}`);
      const tr = new Array(exp.length);
      for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) tr[j * r + i] = exp[i * c + j];
      exp = tr;
    }
    if (s.name === 'f32_matrix') {
      assert(g.dtype === 'f16', 'compressed to f16');
      expectClose(f16ToF32(got as Uint16Array), exp, {atol: 0, label: s.name});
    } else if (s.name === 'f16_odd') {
      assert(g.dtype === 'f16', 'kept as f16');
      expectClose(f16ToF32(got as Uint16Array), exp, {atol: 0, label: s.name});
    } else if (s.dtype.startsWith('float')) {
      assert(g.dtype === 'f32', `${s.name} f32`);
      expectClose(got, exp, {atol: 0, label: s.name});
    } else {
      assert(g.dtype === (s.dtype.startsWith('int') ? 'i32' : 'u32'), `${s.name} widened int dtype ${g.dtype}`);
      expectEqual(got, exp, s.name);
    }
  }
  const last = progress[progress.length - 1];
  assert(last && last.loadedBytes === last.totalBytes, 'progress reaches total');
  for (let i = 1; i < progress.length; i++) assert(progress[i].loadedBytes >= progress[i - 1].loadedBytes, 'progress monotonic');
}

test('bundle: JS-written fixture, CPU read of every dtype', async (t) => checkCpu(t, await open('js_small')));
test('bundle: tools/bundle.py-written fixture, CPU read of every dtype', async (t) => checkCpu(t, await open('py_small')));
test('bundle: GPU upload (arenas, alignment, f16<->f32, transpose, int widening, progress)', async (t) => {
  await checkGpu(t, await open('js_small'));
  await checkGpu(t, await open('py_small'));
});

test('bundle: persistent Cache API (second load served from cache)', async (t) => {
  const cacheName = `mrt-test-${Date.now()}`;
  t.defer(() => void caches.delete(cacheName));
  const b1 = await openBundle('/dist/fixtures/js_small', {cache: true, cacheName});
  const last: {p1?: Progress; p2?: Progress} = {};
  await b1.readTensors(undefined, {onProgress: (p) => (last.p1 = p)});
  const b2 = await openBundle('/dist/fixtures/js_small', {cache: true, cacheName});
  const m = await b2.readTensors(undefined, {onProgress: (p) => (last.p2 = p)});
  const {p1, p2} = last;
  assert(p1 && p1.cachedBytes === 0, 'first load from network');
  assert(p2 && p2.cachedBytes === p2.totalBytes, `second load from cache (${JSON.stringify(p2)})`);
  expectClose(Array.from(m.get('i32_vec')!), expected((spec.tensors as Spec[])[3]), {atol: 0});
  const keys = await (await caches.open(cacheName)).keys();
  assert(keys.length === b1.manifest.shards.length, `one cache entry per shard (${keys.length})`);
});

test('bundle: missing manifest gives a clear error', async () => {
  let msg = '';
  try {
    await openBundle('/dist/fixtures/does_not_exist');
  } catch (e) {
    msg = String(e);
  }
  assert(/manifest\.json HTTP 404/.test(msg), msg);
});

test('bundle: a failing Cache API (quota, private mode) degrades to uncached loading, never a failed load', async (t) => {
  const cacheName = `mrt-test-fail-${Date.now()}`;
  t.defer(() => void caches.delete(cacheName));
  const proto = Cache.prototype as unknown as {put: Cache['put']};
  const put = proto.put;
  const warn = console.warn;
  const warnings: string[] = [];
  proto.put = () => Promise.reject(new DOMException('quota exceeded (test)', 'QuotaExceededError'));
  console.warn = (...a: unknown[]) => void warnings.push(a.map(String).join(' '));
  try {
    const ref = await (await openBundle('/dist/fixtures/js_small', {cache: false})).readTensors();
    const b = await openBundle('/dist/fixtures/js_small', {cache: true, cacheName});
    const got = await b.readTensors();
    for (const [k, v] of ref) expectEqual(got.get(k)!, v, k);
    assert(warnings.some((w) => /quota exceeded \(test\)/.test(w)), `expected a cache warning, got ${JSON.stringify(warnings)}`);
  } finally {
    proto.put = put;
    console.warn = warn;
  }
  // and a cache that cannot even be opened
  const open = caches.open;
  (caches as {open: CacheStorage['open']}).open = () => Promise.reject(new DOMException('storage disabled (test)', 'SecurityError'));
  console.warn = () => {};
  try {
    const b = await openBundle('/dist/fixtures/js_small', {cache: true, cacheName});
    assert((await b.readTensors()).size > 0, 'loaded without a cache');
  } finally {
    (caches as {open: CacheStorage['open']}).open = open;
    console.warn = warn;
  }
});
