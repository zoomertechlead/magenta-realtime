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

// npm run bench:model [-- --frames=1 --warmup=1 --variants=q8,f16,f32 --ab=1
//                        --abVariant=f16 --parity=1 --parityFrames=2
//                        --calibrate=0|1|quick --limits=minimal|max --headed]
// Builds and serves web/, runs bench/model.html (autostart) in headless
// Chromium, prints the log and the result JSON (also written to
// dist/bench/model-results.json and, with a calibration, the tuning to
// dist/bench/tuning.json). Defaults are tiny (1 frame after 1 warm-up, q8
// only, 2 parity frames) because a headless run here is usually on the
// SwiftShader CPU adapter at 5-20 s per frame; in a real browser the page
// defaults to 30 frames after 5 warm-up for q8, f16 and f32.

import fs from 'node:fs';
import path from 'node:path';
import {buildBench, DIST, WEB} from './build.mjs';
import {serve} from './server.mjs';
import {launchBrowser} from './browser.mjs';

const args = process.argv.slice(2);
const arg = (name, def) => args.find((a) => a.startsWith(`--${name}=`))?.split('=')[1] ?? def;
const q = new URLSearchParams({
  frames: arg('frames', '1'),
  warmup: arg('warmup', '1'),
  variants: arg('variants', 'q8'),
  ab: arg('ab', '1'),
  abVariant: arg('abVariant', 'f16'),
  parity: arg('parity', '1'),
  parityFrames: arg('parityFrames', '2'),
  calibrate: arg('calibrate', '0'),
  limits: arg('limits', 'minimal'),
  cache: '0',
  autostart: '1',
});
if (arg('calVariant', '')) q.set('calVariant', arg('calVariant', ''));

await buildBench();
const {server, url} = await serve(WEB);
const browser = await launchBrowser({headed: args.includes('--headed')});
let code = 0;
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log(`page error: ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error' || m.type() === 'warning') console.log(`[browser ${m.type()}] ${m.text()}`);
  });
  await page.goto(`${url}/bench/model.html?${q}`);
  await page.waitForFunction(() => window.__mrtModelBench !== undefined, null, {timeout: 3 * 60 * 60 * 1000, polling: 1000});
  console.log(await page.locator('#out').textContent());
  const result = await page.evaluate(() => window.__mrtModelBench);
  console.log('\nJSON:\n' + JSON.stringify(result));
  if (result.error || result.variants?.some((v) => v.error) || result.calibration?.error || result.gpuErrors?.length) code = 1;
  fs.mkdirSync(path.join(DIST, 'bench'), {recursive: true});
  fs.writeFileSync(path.join(DIST, 'bench', 'model-results.json'), JSON.stringify(result, null, 2));
  if (result.calibration?.tuning) fs.writeFileSync(path.join(DIST, 'bench', 'tuning.json'), JSON.stringify(result.calibration.tuning, null, 2));
} catch (e) {
  console.error(e);
  code = 1;
} finally {
  await browser.close();
  server.close();
}
process.exit(code);
