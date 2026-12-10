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
 * Harness self-tests. The "probe:" tests deliberately fail (compile error,
 * validation error, numeric mismatch, timeout); they only run with
 * `npm test -- --probes` to show what failures look like. The "harness:"
 * tests run them through the runner and assert they are reported as
 * failures, so the guarantee "GPU errors never pass silently" is itself
 * tested on every run.
 */

import {buildDispatch} from '../../src/kernels/common.js';
import {createTensor} from '../../src/gpu/buffers.js';
import {Plan} from '../../src/gpu/plan.js';
import {assert, expectClose, runOne, test, type TestDef} from '../../src/testing/index.js';

const brokenShader: TestDef = {
  name: 'probe: WGSL compile error',
  opts: {tags: ['probe']},
  fn: async (t) => {
    await t.gpu.pipelines.get({
      label: 'deliberately_broken',
      code: `@group(0) @binding(0) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(1)
fn main() {
  let x: u32 = 1.5;   // type error on line 4
  Y[0] = f32(x);
}`,
      bindings: ['rw'],
    });
  },
};

const validationError: TestDef = {
  name: 'probe: GPU validation error (out-of-bounds copy), no exception thrown',
  opts: {tags: ['probe']},
  fn: async (t) => {
    const a = t.zeros([4]);
    const b = t.zeros([4]);
    const enc = t.gpu.device.createCommandEncoder();
    enc.copyBufferToBuffer(a.buffer, 0, b.buffer, 0, 4096); // 4 KiB from a 16 B buffer
    t.gpu.queue.submit([enc.finish()]);
  },
};

const bindingError: TestDef = {
  name: 'probe: storage binding conflict inside a dispatch',
  opts: {tags: ['probe']},
  fn: async (t) => {
    const y = createTensor(t.gpu, [64], 'f32');
    t.defer(() => y.buffer.destroy());
    // Same buffer bound read-only and read_write: invalid usage scope at dispatch.
    const d = await buildDispatch(t.gpu, {
      label: 'alias',
      code: `@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(1) fn main() { Y[0] = X[1]; }`,
      bindings: ['read', 'rw'],
      resources: [y.buffer, y.buffer],
      workgroups: [1],
    });
    new Plan().add(d).run(t.gpu);
  },
};

const numericFail: TestDef = {
  name: 'probe: numeric mismatch diff output',
  opts: {tags: ['probe']},
  fn: () => {
    expectClose([1, 2, 3, 4.5, 5], [1, 2, 3, 4, 5], {atol: 1e-3, label: 'demo', shape: [5]});
  },
};

const timeoutProbe: TestDef = {
  name: 'probe: per-test timeout',
  opts: {tags: ['probe'], timeout: 200},
  fn: () => new Promise((r) => setTimeout(r, 2000)),
};

for (const p of [brokenShader, validationError, bindingError, numericFail, timeoutProbe]) {
  test(p.name, p.fn, p.opts);
}

test('harness: WGSL compile errors fail the test with numbered source', async () => {
  const r = await runOne(brokenShader);
  assert(r.status === 'fail', `expected fail, got ${r.status}`);
  assert(/WGSL compilation failed/.test(r.error!), r.error);
  assert(/\s4\|\s+let x: u32 = 1\.5;/.test(r.error!), `numbered source missing:\n${r.error}`);
});

test('harness: validation errors without exceptions fail the test', async () => {
  for (const p of [validationError, bindingError]) {
    const r = await runOne(p);
    assert(r.status === 'fail', `${p.name}: expected fail, got ${r.status}`);
    assert(/GPU validation error|uncaptured GPU error/.test(r.error!), `${p.name}: ${r.error}`);
  }
});

test('harness: numeric mismatch reports max error and first mismatch', async () => {
  const r = await runOne(numericFail);
  assert(r.status === 'fail');
  assert(/1\/5 elements not close/.test(r.error!) && /first mismatch at 3/.test(r.error!), r.error);
});
