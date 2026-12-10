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

// Writes synthetic mrt-web-bundle fixtures into dist/fixtures/ for the
// bundle-loader tests: a JS writer mirroring web/tools/bundle.py, plus (if
// the repo's Python venv exists) a bundle written by bundle.py itself so the
// loader is tested against the real contract.

import fs from 'node:fs';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {WEB, DIST} from './build.mjs';

const ALIGN = 16;
const ARRAYS = {
  float32: Float32Array,
  int32: Int32Array,
  uint32: Uint32Array,
  int16: Int16Array,
  uint16: Uint16Array,
  int8: Int8Array,
  uint8: Uint8Array,
};

function f16bits(x) {
  // Exact for the fixture values (small multiples of 1/8).
  const f = new Float32Array([x]);
  const b = new Uint32Array(f.buffer)[0];
  const sign = (b >>> 16) & 0x8000;
  const exp = ((b >>> 23) & 0xff) - 127 + 15;
  const mant = (b >>> 13) & 0x3ff;
  if (x === 0) return sign;
  return sign | (exp << 10) | mant;
}

function tensorBytes(t) {
  const n = t.shape.reduce((a, b) => a * b, 1);
  const vals = Array.from({length: n}, (_, i) => (i % t.mod) * t.a + t.b);
  if (t.dtype === 'float16') return new Uint8Array(new Uint16Array(vals.map(f16bits)).buffer);
  return new Uint8Array(new ARRAYS[t.dtype](vals).buffer);
}

/** Minimal JS port of tools/bundle.py BundleWriter. */
export function writeBundle(dir, tensors, meta, shardBytes) {
  fs.rmSync(dir, {recursive: true, force: true});
  fs.mkdirSync(dir, {recursive: true});
  const shards = [];
  const entries = {};
  let chunks = null;
  let pos = 0;
  const close = () => {
    if (!chunks) return;
    const name = `data_${String(shards.length).padStart(3, '0')}.bin`;
    fs.writeFileSync(path.join(dir, name), Buffer.concat(chunks));
    shards.push({file: name, bytes: pos});
    chunks = null;
  };
  for (const t of tensors) {
    const data = tensorBytes(t);
    if (!chunks || (pos > 0 && pos + data.byteLength > shardBytes)) {
      close();
      chunks = [];
      pos = 0;
    }
    const pad = (ALIGN - (pos % ALIGN)) % ALIGN;
    chunks.push(Buffer.alloc(pad));
    pos += pad;
    entries[t.name] = {dtype: t.dtype, shape: t.shape, shard: shards.length, offset: pos, nbytes: data.byteLength};
    chunks.push(Buffer.from(data));
    pos += data.byteLength;
  }
  close();
  const manifest = {format: 'mrt-web-bundle', version: 1, meta, shards, tensors: entries};
  fs.writeFileSync(path.join(dir, 'manifest.json'), JSON.stringify(manifest, null, 1));
}

export function makeFixtures({quiet = false} = {}) {
  const spec = JSON.parse(fs.readFileSync(path.join(WEB, 'test/fixtures/bundle_spec.json'), 'utf8'));
  const root = path.join(DIST, 'fixtures');
  writeBundle(path.join(root, 'js_small'), spec.tensors, spec.meta, spec.shard_bytes);
  const py = path.join(WEB, '..', '.venv', 'bin', 'python');
  const pyOut = path.join(root, 'py_small');
  fs.rmSync(pyOut, {recursive: true, force: true});
  if (fs.existsSync(py)) {
    const r = spawnSync(py, [path.join(WEB, 'test/fixtures/make_py_fixture.py'), pyOut], {encoding: 'utf8'});
    if (r.status !== 0) {
      console.warn(`warning: bundle.py fixture failed (tests using it will skip):\n${r.stderr}`);
    } else if (!quiet) {
      console.log('fixtures: dist/fixtures/js_small (JS writer), dist/fixtures/py_small (tools/bundle.py)');
    }
  } else if (!quiet) {
    console.log('fixtures: dist/fixtures/js_small (no ../.venv; bundle.py fixture skipped)');
  }
  // Golden conv outputs from sequence_layers itself (slow: imports JAX), so
  // generated once and kept until dist/ is cleaned.
  const convOut = path.join(root, 'jax_conv');
  if (fs.existsSync(py) && !fs.existsSync(path.join(convOut, 'manifest.json'))) {
    const r = spawnSync(py, [path.join(WEB, 'test/fixtures/make_jax_conv_fixture.py'), convOut], {encoding: 'utf8'});
    if (r.status !== 0) console.warn(`warning: JAX conv fixture failed (test will skip):\n${r.stderr.slice(-2000)}`);
  }
}
