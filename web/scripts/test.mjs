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

// npm test [-- [patterns...] [--slow] [--probes] [--headed] [--list]]
//
// Builds the tests, serves web/ on localhost, runs every test file inside
// headless Chromium against the real WebGPU device and prints per-test
// results. Exit code 1 if any test failed (or the run crashed).
//   patterns  substring (case-insensitive) or /regex/ on "file name"
//   --slow    include tests marked slow
//   --probes  include harness probe tests (they are *meant* to fail)

import {buildTests, WEB} from './build.mjs';
import {makeFixtures} from './fixtures.mjs';
import {serve} from './server.mjs';
import {launchBrowser} from './browser.mjs';

const args = process.argv.slice(2);
const flags = new Set(args.filter((a) => a.startsWith('--')));
const patterns = args.filter((a) => !a.startsWith('--'));

const c = process.stdout.isTTY
  ? {red: (s) => `\x1b[31m${s}\x1b[0m`, green: (s) => `\x1b[32m${s}\x1b[0m`, dim: (s) => `\x1b[2m${s}\x1b[0m`}
  : {red: (s) => s, green: (s) => s, dim: (s) => s};

async function main() {
  const t0 = Date.now();
  makeFixtures({quiet: true});
  await buildTests();
  const {server, url} = await serve(WEB);
  const browser = await launchBrowser({headed: flags.has('--headed')});
  let exitCode = 0;
  try {
    const page = await browser.newPage();
    const failures = [];
    const counts = {pass: 0, fail: 0, skip: 0};
    let resolveDone;
    const done = new Promise((r) => (resolveDone = r));
    await page.exposeFunction('__mrtReport', (json) => {
      const ev = JSON.parse(json);
      if (ev.type === 'start') {
        console.log(`WebGPU adapter: ${ev.adapter}`);
        console.log(`${ev.total} tests registered\n`);
      } else if (ev.type === 'result') {
        counts[ev.status]++;
        const tag = ev.status === 'pass' ? c.green('PASS') : ev.status === 'fail' ? c.red('FAIL') : c.dim('SKIP');
        const why = ev.status === 'skip' && ev.error ? c.dim(` (${ev.error})`) : '';
        console.log(`${tag} ${ev.name} ${c.dim(`${ev.ms.toFixed(0)} ms  ${ev.file ?? ''}`)}${why}`);
        if (ev.status === 'fail') {
          failures.push(ev);
          console.log(indent(ev.error ?? '', '     '));
        }
        if (ev.logs?.length && (ev.status === 'fail' || flags.has('--verbose'))) {
          console.log(indent(ev.logs.join('\n'), '     | '));
        }
      } else if (ev.type === 'done' || ev.type === 'fatal') {
        if (ev.type === 'fatal') {
          console.log(c.red(`FATAL: ${ev.error}`));
          exitCode = 1;
        }
        resolveDone();
      }
    });
    page.on('pageerror', (e) => console.log(c.red(`page error: ${e.message}`)));
    page.on('console', (m) => {
      // Chromium logs every HTTP error as "Failed to load resource" without
      // the URL; those are reported (with URL) by the response handler below.
      if (m.type() === 'error' && /^Failed to load resource/.test(m.text())) return;
      if (m.type() === 'error' || flags.has('--verbose')) console.log(c.dim(`[browser ${m.type()}] ${m.text()}`));
    });
    page.on('response', (r) => {
      if (r.status() < 400) return;
      const p = new URL(r.url()).pathname;
      // Deliberate: test/bundle "missing manifest gives a clear error".
      const expected = p.startsWith('/dist/fixtures/does_not_exist/');
      if (!expected || flags.has('--verbose')) console.log(c.dim(`[browser http ${r.status()}] ${p}${expected ? ' (expected)' : ''}`));
    });
    page.on('crash', () => {
      console.log(c.red('page crashed'));
      exitCode = 1;
      resolveDone();
    });
    const q = new URLSearchParams();
    for (const p of patterns) q.append('grep', p);
    if (flags.has('--slow')) q.set('slow', '1');
    if (flags.has('--probes')) q.set('probes', '1');
    await page.goto(`${url}/test/index.html?${q}`);
    await done;
    console.log(
      `\n${counts.pass} passed, ${counts.fail} failed, ${counts.skip} skipped ` +
        `(${((Date.now() - t0) / 1000).toFixed(1)} s)`,
    );
    if (failures.length) {
      console.log(c.red(`\nFailed tests:\n${failures.map((f) => `  ${f.name}`).join('\n')}`));
      exitCode = 1;
    }
    if (counts.pass + counts.fail === 0 && patterns.length) {
      console.log(c.red('no tests matched'));
      exitCode = 1;
    }
  } finally {
    await browser.close();
    server.close();
  }
  return exitCode;
}

function indent(s, p) {
  return s
    .split('\n')
    .map((l) => p + l)
    .join('\n');
}

main().then(
  (code) => process.exit(code),
  (e) => {
    console.error(e);
    process.exit(1);
  },
);
