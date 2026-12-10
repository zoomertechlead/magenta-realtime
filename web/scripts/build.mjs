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

// Build (esbuild): library bundle, test bundle, benchmark pages, demo page,
// engine Worker and AudioWorklet modules.
//   node scripts/build.mjs            build everything into dist/
// Also exports helpers used by test.mjs / bench.mjs / dev.mjs.

import * as esbuild from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

export const WEB = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const DIST = path.join(WEB, 'dist');

const common = {
  bundle: true,
  format: 'esm',
  target: 'es2022',
  sourcemap: 'linked',
  logLevel: 'warning',
  absWorkingDir: WEB,
};

/** All test files: test/**\/*.test.ts and src/**\/*.test.ts (sorted). */
export function findTestFiles() {
  const out = [];
  const walk = (dir) => {
    if (!fs.existsSync(dir)) return;
    for (const e of fs.readdirSync(dir, {withFileTypes: true})) {
      const p = path.join(dir, e.name);
      if (e.isDirectory()) walk(p);
      else if (e.name.endsWith('.test.ts')) out.push(path.relative(WEB, p).split(path.sep).join('/'));
    }
  };
  walk(path.join(WEB, 'test'));
  walk(path.join(WEB, 'src'));
  return out.sort();
}

/** Generated entry: harness + every test file (lazily, to record file names). */
export function testEntrySource(files) {
  const lines = [
    `import {startHarness, setCurrentFile} from './src/testing/page.ts';`,
    `startHarness(async () => {`,
  ];
  for (const f of files) {
    lines.push(`  setCurrentFile(${JSON.stringify(f)});`);
    lines.push(`  await import(${JSON.stringify('./' + f)});`);
  }
  lines.push(`  setCurrentFile('');`, `});`);
  return lines.join('\n');
}

export function testBuildOptions() {
  return {
    ...common,
    stdin: {contents: testEntrySource(findTestFiles()), resolveDir: WEB, sourcefile: 'test-entry.ts', loader: 'ts'},
    outfile: path.join(DIST, 'test', 'tests.js'),
  };
}

export function benchBuildOptions() {
  return {
    ...common,
    entryPoints: {'bench/bench': path.join(WEB, 'bench', 'bench.ts'), 'bench/model': path.join(WEB, 'bench', 'model.ts')},
    outdir: DIST,
  };
}

/** Demo page, engine Worker and AudioWorklet modules. */
export function demoBuildOptions() {
  return {
    ...common,
    entryPoints: {
      'demo/demo': path.join(WEB, 'demo', 'demo.ts'),
      'engine/engine-worker': path.join(WEB, 'src', 'engine', 'worker.ts'),
      'engine/player-worklet': path.join(WEB, 'src', 'engine', 'player-worklet.ts'),
    },
    outdir: DIST,
  };
}

export function libBuildOptions() {
  return {...common, entryPoints: [path.join(WEB, 'src', 'index.ts')], outfile: path.join(DIST, 'mrt-web.js')};
}

export async function buildTests() {
  await esbuild.build(testBuildOptions());
}

export async function buildBench() {
  await esbuild.build(benchBuildOptions());
}

export async function buildDemo() {
  await esbuild.build(demoBuildOptions());
}

export async function buildAll() {
  const t0 = Date.now();
  await Promise.all([esbuild.build(libBuildOptions()), buildTests(), buildBench(), buildDemo()]);
  return Date.now() - t0;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const ms = await buildAll();
  const files = [
    'mrt-web.js', 'test/tests.js', 'bench/bench.js', 'bench/model.js', 'demo/demo.js',
    'engine/engine-worker.js', 'engine/player-worklet.js',
  ].map((f) => {
    const st = fs.statSync(path.join(DIST, f));
    return `dist/${f} (${(st.size / 1024).toFixed(0)} KiB)`;
  });
  console.log(`built in ${ms} ms: ${files.join(', ')}`);
}
