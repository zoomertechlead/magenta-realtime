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
 * Codec conv tuning and on-device calibration.
 *
 *  - (default) every conv layer on a non-default kernel variant reproduces
 *    the codec_short golden frames 0-2: tuning changes speed, not results;
 *  - (slow) quick calibration of three layers + decode with its tuning;
 *  - (slow) hardware-independent cost table, phase-2 tiles vs defaults;
 *  - (slow, real GPU only) FULL CALIBRATION. On a machine with a GPU:
 *
 *      cd web && npm run dev
 *      # Chrome: http://localhost:8080/test/index.html?grep=calibrate%3A%20full&slow=1
 *      # or headless/headed: npm test -- "/codec calibrate: full/" --slow --verbose [--headed]
 *
 *    The log prints the per-layer table and the tuning JSON between
 *    "TUNING JSON BEGIN/END" lines: save it and pass it as
 *    `Codec.load(gpu, url, {tokens, tuning})`. Check the adapter line: it
 *    must not say "swiftshader" (the test skips itself on a software
 *    adapter).
 */

import {calibrateCodec, formatCalibration} from '../../src/codec/calibrate.js';
import {Codec, uploadCodecWeights, type CodecMeta, type CodecTuning} from '../../src/codec/codec.js';
import {convCandidates, defaultTile, gpuConvLimits, normalizeTile, type ConvGeometry, type TileConfig} from '../../src/codec/conv.js';
import {maxAbsDiff, snrDb} from '../../src/codec/debug.js';
import {createTensor, writeTensor} from '../../src/gpu/buffers.js';
import {GpuProfiler} from '../../src/gpu/timing.js';
import {assert, loadModelBundle, loadTestBundle, runPlan, skip, test, type TestContext} from '../../src/testing/index.js';

const F32 = 'mrt2_small/codec';

async function setup(t: TestContext) {
  const mb = await loadModelBundle(F32);
  const weights = await uploadCodecWeights(t.gpu, mb);
  t.defer(() => weights.destroy());
  const meta = mb.meta as unknown as CodecMeta;
  const tokens = createTensor(t.gpu, [meta.rvq.num_levels], 'u32', {label: 'test/codec_tokens'});
  t.defer(() => tokens.buffer.destroy());
  return {weights, meta, tokens};
}

/** Decodes codec_short frames 0..n-1 and checks output spectra + audio. */
async function checkShort(t: TestContext, codec: Codec, tokens: ReturnType<typeof createTensor>, meta: CodecMeta, n: number) {
  const b = await loadTestBundle('codec_short');
  const toks = (await b.readTensors(['tokens'])).get('tokens')!;
  const audio = await b.readF32('audio');
  const Q = meta.rvq.num_levels;
  const spf = meta.samples_per_frame * meta.num_audio_channels;
  const fails: string[] = [];
  for (let s = 0; s < n; s++) {
    writeTensor(t.gpu, tokens, Uint32Array.from({length: Q}, (_, k) => toks[s * Q + k]));
    await runPlan(t.gpu, codec.plan);
    const got = (await codec.readIntermediate('audio')).data;
    const ref = audio.subarray(s * spf, (s + 1) * spf);
    const ma = maxAbsDiff(got, ref);
    const snr = snrDb(got, ref);
    const lines = [`frame ${s}: audio max abs ${ma.toExponential(2)}, SNR ${snr.toFixed(1)} dB`];
    if (!(ma <= 2e-4) || (s > 0 && !(snr >= 85))) fails.push(lines[0]);
    for (const name of ['block2', 'block6', 'output']) {
      const r = await b.readF32(`f${s}/${name}`);
      const g = (await codec.readIntermediate(name)).data;
      let peak = 0;
      for (const v of r) peak = Math.max(peak, Math.abs(v));
      const rel = maxAbsDiff(g, r) / peak;
      lines.push(`  ${name}: max abs / peak ${rel.toExponential(2)}`);
      if (!(rel <= 1e-5)) fails.push(`f${s}/${name}: ${rel}`);
    }
    t.log(lines.join('\n'));
  }
  assert(fails.length === 0, fails.join('\n'));
}

/** A non-default candidate, cycling through the variants from layer to layer. */
function alternative(geo: ConvGeometry, current: TileConfig, limits: ReturnType<typeof gpuConvLimits>, i: number): TileConfig {
  const cur = JSON.stringify(normalizeTile(current, geo));
  const c = convCandidates(geo, {limits}).filter((x) => JSON.stringify(normalizeTile({...x, splitK: undefined}, geo)) !== cur);
  const modes = ['tiled', 'halo', 'direct'] as const;
  for (let k = 0; k < 3; k++) {
    const m = c.filter((x) => x.mode === modes[(i + k) % 3]);
    if (m.length) return m[(i * 5) % m.length];
  }
  return current;
}

test('codec tuning: every conv layer on a non-default kernel variant matches codec_short frames 0-2', async (t) => {
  const {weights, meta, tokens} = await setup(t);
  const limits = gpuConvLimits(t.gpu);
  let i = 0;
  const codec = await Codec.create(t.gpu, weights, meta, {tokens, tileFn: (name, geo, cur) => alternative(geo, cur, limits, i++)});
  t.defer(() => codec.destroy());
  t.log(codec.layers.flatMap((l) => l.parts ?? [l]).filter((l) => l.stats).map((l) => `${l.name}: ${l.stats!.mode} ${l.tile} S${l.splitK}`).join('\n'));
  // the tuning round-trips through JSON and reproduces the same tiles
  const tuning = JSON.parse(JSON.stringify(codec.tuning())) as CodecTuning;
  for (const c of codec.convLayers) assert(JSON.stringify(tuning.layers[c.name]) === JSON.stringify(c.built.tile), `tuning entry ${c.name}`);
  await checkShort(t, codec, tokens, meta, 3);
}, {timeout: 600_000});

test.slow('codec calibrate (quick): 3 layers, 3 candidates each, then decode with the tuning', async (t) => {
  const {weights, meta, tokens} = await setup(t);
  const res = await calibrateCodec(t.gpu, weights, meta, {
    layers: ['input/b2', 'block6/conv', 'output/conv'], maxCandidates: 3, samples: 1, minMs: 0, onProgress: (m) => t.log(m),
  });
  t.log(formatCalibration(res));
  assert(Object.keys(res.tuning.layers).length === 3, 'three layers tuned');
  for (const l of res.report) {
    assert(l.candidates.length >= 1 && l.candidates.every((c) => c.ms !== undefined || c.error), `${l.layer}: every candidate timed or failed`);
    assert(l.candidates.some((c) => c.ms !== undefined), `${l.layer}: some candidate ran`);
  }
  const tuning = JSON.parse(JSON.stringify(res.tuning)) as CodecTuning;
  const codec = await Codec.create(t.gpu, weights, meta, {tokens, tuning});
  t.defer(() => codec.destroy());
  for (const c of codec.convLayers) assert(c.tuned === c.name in tuning.layers, `${c.name} uses its tuning entry`);
  await checkShort(t, codec, tokens, meta, 2);
}, {timeout: 1_800_000});

/** The phase-2 tiles and split rule (target 256 workgroups, >= 64 channels per split). */
function legacy(name: string, geo: ConvGeometry): TileConfig {
  const tile = defaultTile(geo.cout);
  const base = Math.ceil(geo.positionsPerPhase / (tile.ty * tile.pm)) * (geo.cout / (tile.tx * tile.pn)) * geo.phases;
  let S = 1;
  if (base < 256) {
    while (S * 2 <= Math.ceil(256 / base)) S *= 2;
    while (S > 1 && (geo.cin % S !== 0 || geo.cin / S < 64)) S >>= 1;
  }
  return {...tile, splitK: S};
}

test.slow('codec A/B profile on this adapter: phase-2 tiles vs defaults, alternating frames', async (t) => {
  const {weights, meta, tokens} = await setup(t);
  const b = await loadTestBundle('codec_long');
  const toks = (await b.readTensors(['tokens'])).get('tokens')!;
  const Q = meta.rvq.num_levels;
  const variants = [] as Array<{name: string; codec: Codec; prof: GpuProfiler}>;
  for (const [name, fn] of [['phase-2', legacy], ['default', undefined]] as const) {
    const codec = await Codec.create(t.gpu, weights, meta, {tokens, tileFn: fn, label: `ab_${name}`});
    t.defer(() => codec.destroy());
    const prof = new GpuProfiler(t.gpu);
    t.defer(() => prof.destroy());
    variants.push({name, codec, prof});
  }
  const frames = 4;
  for (let s = 0; s < frames + 1; s++) {
    for (const v of variants) {
      writeTensor(t.gpu, tokens, Uint32Array.from({length: Q}, (_, k) => toks[s * Q + k]));
      const enc = t.gpu.device.createCommandEncoder();
      v.prof.beginFrame();
      v.codec.plan.encode(enc, s > 0 ? v.prof : null);
      if (s > 0) v.prof.resolve(enc);
      t.gpu.queue.submit([enc.finish()]);
      if (s > 0) await v.prof.collect();
      await t.gpu.queue.onSubmittedWorkDone();
    }
  }
  const st = variants.map((v) => new Map(v.prof.summary().map((x) => [x.label.replace(/^ab_[^/]+\//, ''), x.meanMs])));
  const lines = [`${'segment'.padEnd(20)} ${variants.map((v) => v.name.padStart(10)).join(' ')}   ratio`];
  const labels = [...st[0].keys()].filter((k) => !k.endsWith('+'));
  for (const k of labels) {
    const a = st[0].get(k) ?? NaN;
    const c = st[1].get(k) ?? NaN;
    lines.push(`${k.padEnd(20)} ${a.toFixed(1).padStart(10)} ${c.toFixed(1).padStart(10)}   ${(c / a).toFixed(2)}`);
  }
  t.log(`${t.gpu.adapterInfo.isFallback ? 'SOFTWARE ADAPTER: weak evidence only. ' : ''}ms per frame (mean of ${frames}), one pass per segment\n${lines.join('\n')}`);
}, {timeout: 3_600_000});

test.slow('codec tile report: hardware-independent costs, phase-2 tiles vs defaults', async (t) => {
  const {weights, meta, tokens} = await setup(t);
  const lines: string[] = [];
  for (const [which, fn] of [['phase-2', legacy], ['default', undefined]] as const) {
    const codec = await Codec.create(t.gpu, weights, meta, {tokens, tileFn: fn});
    const tot = {disp: codec.plan.dispatchCount, l2: 0, bar: 0, issued: 0, macs: 0, scratch: 0};
    lines.push(`---- ${which}: ${codec.plan.dispatchCount} dispatches/frame, activations+state+scratch ${(codec.activationBytes / 1048576).toFixed(2)} MiB`);
    lines.push(`${'layer'.padEnd(16)} mode    thr  tile${' '.repeat(40)}  S   wg     ldX/MAC ldW/MAC smem/MAC ld/FMA bar/wg  L2 MB  util  elu/in`);
    for (const l of codec.layers.flatMap((x) => x.parts ?? [x])) {
      const s = l.stats;
      if (!s) continue;
      tot.l2 += s.l2Bytes;
      tot.bar += s.barriersPerWorkgroup * s.workgroups;
      tot.issued += s.issuedMacs;
      tot.macs += s.macs;
      tot.scratch += s.scratchBytes;
      lines.push(`${l.name.padEnd(16)} ${s.mode.padEnd(6)} ${String(s.threadsPerWorkgroup).padStart(4)}  ${s.tile.padEnd(44)} ${String(s.splitK).padStart(2)} ${String(s.workgroups).padStart(5)}  ${s.xLoadsPerMac.toFixed(4)}  ${s.wLoadsPerMac.toFixed(4)}  ${s.smemLoadsPerMac.toFixed(3)}  ${s.loadInstrPerFma.toFixed(3)} ${String(s.barriersPerWorkgroup).padStart(5)} ${(s.l2Bytes / 1e6).toFixed(1).padStart(6)}  ${(s.macs / s.issuedMacs).toFixed(2)}  ${s.eluPerInput.toFixed(1)}`);
    }
    lines.push(`total convs: L2->SM traffic ${(tot.l2 / 1e6).toFixed(0)} MB/frame, barriers ${tot.bar} (sum over workgroups), issued/real MACs ${(tot.issued / tot.macs).toFixed(3)}, split-K scratch traffic ${(tot.scratch / 1e6).toFixed(1)} MB`);
    codec.destroy();
  }
  t.log(lines.join('\n'));
}, {timeout: 1_800_000});

test.slow('codec calibrate: full on-device run (real GPU only; prints the tuning JSON)', async (t) => {
  if (t.gpu.adapterInfo.isFallback) skip('software adapter: calibrate on the target GPU (see file comment)');
  const {weights, meta} = await setup(t);
  const res = await calibrateCodec(t.gpu, weights, meta, {onProgress: (m) => console.log(`[calibrate] ${m}`)});
  t.log(formatCalibration(res));
  t.log(`TUNING JSON BEGIN\n${JSON.stringify(res.tuning)}\nTUNING JSON END`);
  console.log(`TUNING JSON BEGIN\n${JSON.stringify(res.tuning)}\nTUNING JSON END`);
}, {timeout: 7_200_000});
