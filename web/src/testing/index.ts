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
 * Test utilities for kernel and model tests (imported by *.test.ts files).
 *
 *   import {test, expectClose, loadTestBundle} from '../../src/testing/index.js';
 */

import {openBundle, type Bundle} from '../bundle/bundle.js';
import type {Gpu} from '../gpu/device.js';
import type {Plan} from '../gpu/plan.js';
import {skip} from './expect.js';

export * from './framework.js';
export * from './expect.js';
export * from './ref.js';

/**
 * Opens `/testdata/<name>/` (golden vectors written by web/tools). If the
 * bundle is missing the test is *skipped* (not failed), with a hint.
 */
export async function loadTestBundle(name: string): Promise<Bundle> {
  try {
    return await openBundle(`/testdata/${name}`);
  } catch (e) {
    if (/HTTP 404/.test(String(e))) skip(`testdata bundle "${name}" not found (generate it with web/tools)`);
    throw e;
  }
}

/** Opens `/models/<name>/`, skipping the test if absent. */
export async function loadModelBundle(name: string, opts?: {cache?: boolean}): Promise<Bundle> {
  try {
    return await openBundle(`/models/${name}`, opts);
  } catch (e) {
    if (/HTTP 404/.test(String(e))) skip(`model bundle "${name}" not found under web/models/`);
    throw e;
  }
}

/** Encodes + submits a plan once and waits for the GPU. */
export async function runPlan(gpu: Gpu, plan: Plan): Promise<void> {
  plan.run(gpu);
  await gpu.queue.onSubmittedWorkDone();
}
