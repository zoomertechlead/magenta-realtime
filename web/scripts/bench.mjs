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

// npm run bench [-- --quick] [-- --only=matvec,readback] [-- --headed]
// Builds bench/bench.ts, serves web/, runs bench/index.html in headless
// Chromium and prints the results table and JSON (also written to
// dist/bench/results.json).

import fs from 'node:fs';
import path from 'node:path';
import {buildBench, DIST, WEB} from './build.mjs';
import {serve} from './server.mjs';
import {launchBrowser} from './browser.mjs';

const args = process.argv.slice(2);
const q = new URLSearchParams();
if (args.includes('--quick')) q.set('quick', '1');
const only = args.find((a) => a.startsWith('--only='));
if (only) q.set('only', only.slice(7));

await buildBench();
const {server, url} = await serve(WEB);
const browser = await launchBrowser({headed: args.includes('--headed')});
let code = 0;
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log(`page error: ${e.message}`));
  await page.goto(`${url}/bench/index.html?${q}`);
  await page.waitForFunction(() => window.__mrtBench !== undefined, null, {timeout: 30 * 60 * 1000, polling: 500});
  const text = await page.locator('#out').textContent();
  console.log(text);
  const result = await page.evaluate(() => window.__mrtBench);
  if (result.error) code = 1;
  fs.mkdirSync(path.join(DIST, 'bench'), {recursive: true});
  fs.writeFileSync(path.join(DIST, 'bench', 'results.json'), JSON.stringify(result, null, 2));
} catch (e) {
  console.error(e);
  code = 1;
} finally {
  await browser.close();
  server.close();
}
process.exit(code);
