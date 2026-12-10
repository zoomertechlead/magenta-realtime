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
 * Browser side of the test harness (test/index.html). Loads every test file,
 * runs the selection given by the URL (?grep=a&grep=b&slow=1&probes=1),
 * renders results in the page and, when driven by scripts/test.mjs, streams
 * them to Node through `window.__mrtReport`.
 */

import {describeGpu} from '../gpu/device.js';
import {getTestGpu, listTests, runTests, type TestResult} from './framework.js';

export {setCurrentFile} from './framework.js';

declare global {
  interface Window {
    __mrtReport?: (json: string) => Promise<void>;
    __mrtResults?: TestResult[];
  }
}

function report(ev: unknown): void {
  if (window.__mrtReport) void window.__mrtReport(JSON.stringify(ev));
}

function el(tag: string, text: string, cls?: string): HTMLElement {
  const e = document.createElement(tag);
  e.textContent = text;
  if (cls) e.className = cls;
  return e;
}

export async function startHarness(load: () => Promise<void>): Promise<void> {
  const out = document.getElementById('results') ?? document.body;
  const status = document.getElementById('status') ?? out;
  try {
    await load();
    const params = new URLSearchParams(location.search);
    const filter = params.getAll('grep').flatMap((g) => g.split(','));
    const slow = params.get('slow') === '1';
    const probes = params.get('probes') === '1';
    const gpu = await getTestGpu();
    const adapter = describeGpu(gpu);
    status.textContent = `Adapter: ${adapter}`;
    report({type: 'start', adapter, total: listTests().length});
    const counts = {pass: 0, fail: 0, skip: 0};
    const {results} = await runTests({
      filter,
      slow,
      probes,
      onResult: (r, def) => {
        counts[r.status]++;
        report({type: 'result', file: def.file, ...r});
        const row = el('div', `${r.status.toUpperCase().padEnd(4)} ${r.name} (${r.ms.toFixed(0)} ms)`, r.status);
        if (r.error) row.appendChild(el('pre', r.error));
        for (const l of r.logs) row.appendChild(el('pre', l, 'log'));
        out.appendChild(row);
      },
    });
    window.__mrtResults = results;
    status.textContent += ` | ${counts.pass} passed, ${counts.fail} failed, ${counts.skip} skipped`;
    report({type: 'done', counts});
  } catch (e) {
    const msg = e instanceof Error ? `${e.name}: ${e.message}\n${e.stack ?? ''}` : String(e);
    out.appendChild(el('pre', msg, 'fail'));
    report({type: 'fatal', error: msg});
  }
}
