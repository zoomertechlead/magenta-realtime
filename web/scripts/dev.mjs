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

// npm run dev [-- --port=8080]
// esbuild watch (library, tests, benchmarks, demo) + static server for web/.
//   http://localhost:8080/demo/              the demo (needs exported weights)
//   http://localhost:8080/bench/model.html   model benchmark
//   http://localhost:8080/bench/index.html   micro-benchmarks
//   http://localhost:8080/test/index.html    tests in your browser
// Reload the page after saving; rebuilds take ~100 ms.

import * as esbuild from 'esbuild';
import {benchBuildOptions, demoBuildOptions, libBuildOptions, testBuildOptions, WEB} from './build.mjs';
import {makeFixtures} from './fixtures.mjs';
import {serve} from './server.mjs';

const portArg = process.argv.find((a) => a.startsWith('--port='));
const port = portArg ? Number(portArg.slice(7)) : 8080;

makeFixtures({quiet: true});
// Note: new *.test.ts files are picked up on restart (the test entry is generated).
const ctxs = await Promise.all([libBuildOptions(), testBuildOptions(), benchBuildOptions(), demoBuildOptions()].map((o) => esbuild.context(o)));
await Promise.all(ctxs.map((c) => c.watch()));
const {url} = await serve(WEB, {port});
console.log(
  `serving ${WEB}\n  ${url}/demo/              demo\n  ${url}/bench/model.html   model benchmark\n` +
    `  ${url}/bench/index.html   micro-benchmarks\n  ${url}/test/index.html    tests\nwatching for changes (Ctrl-C to stop)`,
);
