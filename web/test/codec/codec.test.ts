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
 * The full streaming codec against the golden vectors written by
 * web/tools/codec_make_testdata.py (codec_golden.py, float32):
 *  - codec_short (default suite): every layer output and every state tensor
 *    after frames 0-2, audio of all 6 frames (frame 0 exact silence);
 *  - f16 weights on codec_short + reset() reproducibility (default suite);
 *  - codec_long (slow): 100 frames through the production path (StepRunner,
 *    one submit + one readback per frame): SNR / max abs / int16 agreement;
 *  - f16 codec_long and a per-layer profile (slow).
 */

import type {Bundle} from '../../src/bundle/bundle.js';
import {createTensor, writeTensor, type Tensor} from '../../src/gpu/buffers.js';
import {regionOf} from '../../src/gpu/readback.js';
import {StepRunner} from '../../src/gpu/runner.js';
import {GpuProfiler} from '../../src/gpu/timing.js';
import {Codec, uploadCodecWeights, type CodecMeta, type CodecWeightPrecision} from '../../src/codec/codec.js';
import {convTCarryFromHistory, maxAbsDiff, snrDb} from '../../src/codec/debug.js';
import {floatToInt16} from '../../src/codec/istft.js';
import {
  assert,
  diffStats,
  loadModelBundle,
  loadTestBundle,
  runPlan,
  test,
  type TestContext,
} from '../../src/testing/index.js';

const F32 = 'mrt2_small/codec';
const F16 = 'mrt2_small/codec_f16';

async function buildCodec(t: TestContext, bundleName: string, opts: {int16?: boolean; precision?: CodecWeightPrecision} = {}) {
  const mb = await loadModelBundle(bundleName);
  const t0 = performance.now();
  const weights = await uploadCodecWeights(t.gpu, mb, {precision: opts.precision});
  t.defer(() => weights.destroy());
  const t1 = performance.now();
  const meta = mb.meta as unknown as CodecMeta;
  const tokens = createTensor(t.gpu, [meta.rvq.num_levels], 'u32', {label: 'test/codec_tokens'});
  t.defer(() => tokens.buffer.destroy());
  const codec = await Codec.create(t.gpu, weights, meta, {tokens, int16: opts.int16});
  t.defer(() => codec.destroy());
  t.log(`${bundleName}: upload ${(t1 - t0).toFixed(0)} ms (${(weights.totalBytes / 1048576).toFixed(1)} MiB), build ${(performance.now() - t1).toFixed(0)} ms, ` +
    `${codec.plan.dispatchCount} dispatches, activations+state ${(codec.activationBytes / 1048576).toFixed(2)} MiB`);
  return {codec, tokens, mb, meta, weights};
}

function tokenFrame(all: ArrayLike<number>, i: number, q: number): Uint32Array {
  return Uint32Array.from({length: q}, (_, k) => all[i * q + k]);
}

/** Error of `got` vs `ref` relative to the reference's peak magnitude. */
function relPeakErr(got: ArrayLike<number>, ref: ArrayLike<number>): {maxAbs: number; peak: number; rel: number} {
  let peak = 0;
  for (let i = 0; i < ref.length; i++) peak = Math.max(peak, Math.abs(ref[i]));
  const maxAbs = maxAbsDiff(got, ref);
  return {maxAbs, peak, rel: maxAbs / Math.max(peak, 1e-30)};
}

// Tolerance for "float32 round-off": max |diff| <= REL * peak|ref| for every
// layer/state tensor in the STFT domain (measured: <= 3e-6). The iSTFT turns
// spectra of magnitude up to ~1e4 into audio of magnitude ~1 (heavy
// cancellation, worst in the start-up transient of frame 1), so the
// time-domain tensors (istft_frames, audio, ola_tail) are held to an
// absolute bound instead: AUDIO_ATOL (~3 int16 LSB; golden vs JAX was 5e-5)
// and a per-frame SNR of at least AUDIO_SNR dB.
const REL = 1e-5;
const AUDIO_ATOL = 2e-4;
const AUDIO_SNR = 85;
const TIME_DOMAIN = new Set(['istft_frames', 'audio', 'istft/ola_tail']);
const ok = (name: string, d: {maxAbs: number; rel: number}) => (TIME_DOMAIN.has(name) ? d.maxAbs <= AUDIO_ATOL : d.rel <= REL || d.maxAbs <= 1e-6);

test('codec f32 codec_short: every layer + state after frames 0-2, audio of 6 frames', async (t) => {
  const {codec, tokens, mb, meta} = await buildCodec(t, F32);
  const b = await loadTestBundle('codec_short');
  const bm = b.meta as {intermediate_frames: number; intermediate_names: string[]; state_names: string[]};
  const toks = await b.readTensors(['tokens']).then((m) => m.get('tokens')!);
  const audio = await b.readF32('audio');
  const Q = meta.rvq.num_levels;
  const nFrames = toks.length / Q;
  const spf = meta.samples_per_frame * meta.num_audio_channels;
  const cpuW = new Map<string, Float32Array>();
  const worst: string[] = [];
  const failures: string[] = [];
  for (let s = 0; s < nFrames; s++) {
    writeTensor(t.gpu, tokens, tokenFrame(toks, s, Q));
    const t0 = performance.now();
    await runPlan(t.gpu, codec.plan);
    const ms = performance.now() - t0;
    const got = (await codec.readIntermediate('audio')).data;
    const ref = audio.subarray(s * spf, (s + 1) * spf);
    const e = relPeakErr(got, ref);
    t.log(`frame ${s}: ${ms.toFixed(0)} ms; audio max abs ${e.maxAbs.toExponential(2)} (peak ${e.peak.toFixed(3)}), SNR ${snrDb(got, ref).toFixed(1)} dB`);
    if (s === 0) assert(got.every((v) => v === 0), 'frame 0 must be exact silence');
    if (!(e.maxAbs <= AUDIO_ATOL)) failures.push(`frame ${s} audio: max abs ${e.maxAbs} > ${AUDIO_ATOL}`);
    if (s > 0 && !(snrDb(got, ref) >= AUDIO_SNR)) failures.push(`frame ${s} audio: SNR ${snrDb(got, ref)} < ${AUDIO_SNR} dB`);
    if (s >= bm.intermediate_frames) continue;
    // ---- every layer output ----
    for (const name of bm.intermediate_names) {
      const r = await b.readF32(`f${s}/${name}`);
      const g = (await codec.readIntermediate(name)).data;
      assert(g.length === r.length, `${name}: length ${g.length} vs ${r.length}`);
      const d = relPeakErr(g, r);
      worst.push(`f${s}/${name}: max abs ${d.maxAbs.toExponential(2)} / peak ${d.peak.toExponential(2)} = ${d.rel.toExponential(2)}`);
      if (!ok(name, d)) failures.push(`f${s}/${name}: max abs ${d.maxAbs} (peak ${d.peak}) out of tolerance`);
    }
    // ---- every state tensor ----
    for (const name of bm.state_names) {
      const r = await b.readF32(`state_after/f${s}/${name}`);
      const st = await codec.readState(name);
      let g = st.data;
      if (st.kind === 'convT_history') {
        const blk = st.block!;
        const wName = `${blk.name}/convT/w`;
        if (!cpuW.has(wName)) cpuW.set(wName, await mb.readF32(wName));
        g = convTCarryFromHistory({
          G: st.shape[0], H: st.shape[1], F: blk.f_in, Cin: blk.cin, Cout: blk.cout,
          kt: blk.convt_kernel[0], kf: blk.convt_kernel[1], st: blk.stride[0], sf: blk.stride[1], pf: blk.convt_pad_f_left,
        }, g, cpuW.get(wName)!);
      }
      assert(g.length === r.length, `state ${name}: length ${g.length} vs ${r.length}`);
      const d = relPeakErr(g, r);
      worst.push(`f${s}/state/${name}${st.kind === 'convT_history' ? ' (from history)' : ''}: max abs ${d.maxAbs.toExponential(2)} / peak ${d.peak.toExponential(2)} = ${d.rel.toExponential(2)}`);
      if (!ok(name, d)) failures.push(`state f${s}/${name}: max abs ${d.maxAbs} (peak ${d.peak}) out of tolerance`);
    }
  }
  t.log(worst.join('\n'));
  assert(failures.length === 0, failures.join('\n'));
}, {timeout: 600_000});

async function decode(t: TestContext, codec: Codec, tokens: Tensor, toks: ArrayLike<number>, n: number, Q: number, spf: number) {
  const out = new Float32Array(n * spf);
  for (let s = 0; s < n; s++) {
    writeTensor(t.gpu, tokens, tokenFrame(toks, s, Q));
    await runPlan(t.gpu, codec.plan);
    out.set((await codec.readIntermediate('audio')).data, s * spf);
  }
  return out;
}

test('codec f16 codec_short: SNR vs f32 golden; reset() reproduces the stream bit-exactly', async (t) => {
  const {codec, tokens, meta} = await buildCodec(t, F16);
  const b = await loadTestBundle('codec_short');
  const toks = (await b.readTensors(['tokens'])).get('tokens')!;
  const ref = await b.readF32('audio');
  const Q = meta.rvq.num_levels;
  const spf = meta.samples_per_frame * meta.num_audio_channels;
  const n = Math.min(4, toks.length / Q);
  const a1 = await decode(t, codec, tokens, toks, n, Q, spf);
  const snr = snrDb(a1, ref, spf, n * spf);
  t.log(`f16, frames 1-${n - 1}: SNR ${snr.toFixed(1)} dB, max abs ${maxAbsDiff(a1, ref, 0, n * spf).toExponential(2)}`);
  assert(a1.subarray(0, spf).every((v) => v === 0), 'frame 0 silent');
  assert(snr > 50, `f16 SNR ${snr} dB too low`);
  // reset and decode the same tokens again: identical output
  codec.reset();
  const a2 = await decode(t, codec, tokens, toks, n, Q, spf);
  const diff = diffStats(a2, a1, 0, 0);
  t.log(`after reset(): ${diff.mismatches} differing samples out of ${a1.length}`);
  assert(diff.mismatches === 0, `reset: ${diff.mismatches} samples differ (max abs ${diff.maxAbs})`);
}, {timeout: 600_000});

test.slow('codec f32 bundle with opt-in f16 weights (f16-early, f16): SNR vs f32 golden, frames 1-5', async (t) => {
  const b = await loadTestBundle('codec_short');
  const toks = (await b.readTensors(['tokens'])).get('tokens')!;
  const ref = await b.readF32('audio');
  const lines: string[] = [];
  for (const precision of ['f16-early', 'f16'] as const) {
    const {codec, tokens, meta, weights} = await buildCodec(t, F32, {precision});
    const Q = meta.rvq.num_levels;
    const spf = meta.samples_per_frame * meta.num_audio_channels;
    const n = toks.length / Q;
    const a = await decode(t, codec, tokens, toks, n, Q, spf);
    const snr = snrDb(a, ref, spf, n * spf);
    lines.push(`${precision}: weights ${(weights.totalBytes / 1048576).toFixed(1)} MiB, frames 1-${n - 1}: SNR ${snr.toFixed(1)} dB, max abs ${maxAbsDiff(a, ref, spf, n * spf).toExponential(2)}`);
    assert(snr > 50, `${precision}: SNR ${snr}`);
    codec.destroy();
    weights.destroy();
  }
  t.log(lines.join('\n'));
}, {timeout: 1_800_000});

interface LongResult {
  audio: Float32Array;
  int16: Int16Array;
  frames: number;
  ms: number;
}

/** Production path: StepRunner, one submit + one readback per frame. */
async function runLong(t: TestContext, codec: Codec, tokens: Tensor, toks: ArrayLike<number>, frames: number, Q: number, spf: number, profiler?: GpuProfiler): Promise<LongResult> {
  const runner = new StepRunner(t.gpu, {
    plan: codec.plan,
    readback: [regionOf(codec.audio), ...(codec.audioInt16 ? [regionOf(codec.audioInt16)] : [])],
    profiler: profiler ?? null,
  });
  t.defer(() => runner.destroy());
  const audio = new Float32Array(frames * spf);
  const int16 = new Int16Array(frames * spf);
  const t0 = performance.now();
  const frameData = new Uint32Array(Q);
  for (let s = 0; s < frames; s++) {
    const slot = (await runner.step(() => {
      for (let k = 0; k < Q; k++) frameData[k] = toks[s * Q + k];
      writeTensor(t.gpu, tokens, frameData);
    }))!;
    audio.set(slot.f32(0), s * spf);
    if (codec.audioInt16) int16.set(new Int16Array(slot.u32(1).buffer, slot.u32(1).byteOffset, spf), s * spf);
    slot.release();
  }
  return {audio, int16, frames, ms: performance.now() - t0};
}

const LONG_FRAMES = 100;

async function longTest(t: TestContext, bundle: string) {
  const {codec, tokens, meta} = await buildCodec(t, bundle, {int16: true});
  const b: Bundle = await loadTestBundle('codec_long');
  const toks = (await b.readTensors(['tokens'])).get('tokens')!;
  const Q = meta.rvq.num_levels;
  const spf = meta.samples_per_frame * meta.num_audio_channels;
  const frames = Math.min(LONG_FRAMES, toks.length / Q);
  const ref = await b.readF32('audio');
  const ref16 = (await b.readTensors(['audio_int16'])).get('audio_int16') as Int16Array;
  const sys16 = (await b.readTensors(['audio_int16_system'])).get('audio_int16_system') as Int16Array;
  const realFrames = (b.meta as {token_source: {frames_real: [number, number]}}).token_source.frames_real[1];
  const r = await runLong(t, codec, tokens, toks, frames, Q, spf);
  const n = frames * spf;
  const lines = [`${bundle}: ${frames} frames in ${(r.ms / 1000).toFixed(1)} s (${(r.ms / frames).toFixed(0)} ms/frame, SwiftShader)`];
  const seg = (name: string, a: number, e: number) => {
    const s0 = a * spf;
    const s1 = Math.min(e, frames) * spf;
    if (s1 <= s0) return;
    lines.push(`  ${name} frames [${a}, ${Math.min(e, frames)}): SNR ${snrDb(r.audio, ref, s0, s1).toFixed(1)} dB, max abs ${maxAbsDiff(r.audio, ref, s0, s1).toExponential(2)}`);
  };
  seg('all (excl. silent frame 0)', 1, frames);
  seg('real tokens', 1, realFrames);
  seg('random tokens', realFrames, frames);
  // last 20 real frames + random: steady state
  seg('steady state real', Math.max(1, realFrames - 20), realFrames);
  // int16: GPU path and CPU helper vs golden int16
  const cpu16 = floatToInt16(r.audio, codec.int16Spec);
  let gpuMax = 0;
  let cpuMax = 0;
  let gpuNe = 0;
  let sysMax = 0;
  for (let i = 0; i < n; i++) {
    const dg = Math.abs(r.int16[i] - ref16[i]);
    gpuMax = Math.max(gpuMax, dg);
    if (dg) gpuNe++;
    cpuMax = Math.max(cpuMax, Math.abs(cpu16[i] - ref16[i]));
    if (i < Math.min(realFrames, frames) * spf && i < sys16.length) sysMax = Math.max(sysMax, Math.abs(r.int16[i] - sys16[i]));
  }
  lines.push(`  int16 (GPU kernel) vs golden: max ${gpuMax} LSB, ${gpuNe}/${n} samples differ; CPU helper vs golden: max ${cpuMax} LSB; vs JAX system int16 (real frames): max ${sysMax} LSB`);
  t.log(lines.join('\n'));
  return {r, ref, gpuMax, cpuMax, spf, frames, realFrames};
}

test.slow('codec f32 codec_long: 100 frames, production path, SNR / int16', async (t) => {
  const {r, ref, gpuMax, cpuMax, spf, frames} = await longTest(t, F32);
  assert(r.audio.subarray(0, spf).every((v) => v === 0), 'frame 0 silent');
  const snr = snrDb(r.audio, ref, spf, frames * spf);
  assert(snr > 90, `SNR ${snr}`);
  assert(gpuMax <= 1 && cpuMax <= 1, `int16 off by ${gpuMax} / ${cpuMax} LSB`);
}, {timeout: 3_600_000});

test.slow('codec f16 codec_long: SNR vs f32 golden', async (t) => {
  const {r, ref, spf, frames, realFrames} = await longTest(t, F16);
  const snr = snrDb(r.audio, ref, spf, Math.min(realFrames, frames) * spf);
  assert(snr > 50, `f16 SNR on real tokens ${snr}`);
}, {timeout: 3_600_000});

test.slow('codec profile: per-layer GPU time (timestamp queries) vs MACs', async (t) => {
  const {codec, tokens, meta, weights} = await buildCodec(t, F32);
  const b = await loadTestBundle('codec_long');
  const toks = (await b.readTensors(['tokens'])).get('tokens')!;
  const Q = meta.rvq.num_levels;
  const spf = meta.samples_per_frame * meta.num_audio_channels;
  const prof = new GpuProfiler(t.gpu);
  t.defer(() => prof.destroy());
  const frames = 6;
  await runLong(t, codec, tokens, toks, 2, Q, spf); // warm-up (pipelines, first-touch)
  const r = await runLong(t, codec, tokens, toks, frames, Q, spf, prof);
  const stats = new Map(prof.summary().map((s) => [s.label, s]));
  const total = stats.get('(sum of passes)')?.meanMs ?? 0;
  const lines: string[] = [];
  lines.push(`adapter mode ${prof.mode}; ${frames} frames, wall ${(r.ms / frames).toFixed(0)} ms/frame (profiled: one pass per layer)`);
  lines.push(`${'layer'.padEnd(20)} ${'MMAC'.padStart(8)} ${'%MAC'.padStart(6)} ${'ms'.padStart(9)} ${'%time'.padStart(6)} ${'GMAC/s'.padStart(7)} ${'disp'.padStart(4)} ${'wg'.padStart(6)} ${'thr'.padStart(4)} ${'splitK'.padStart(6)}  ${'minMB'.padStart(6)} ${'wMB'.padStart(6)}  tile`);
  let macs = 0;
  let bytes = 0;
  let wbytes = 0;
  for (const l of codec.layers) {
    const s = stats.get(l.name);
    const ms = s?.meanMs ?? NaN;
    macs += l.macs;
    bytes += l.minBytes;
    wbytes += l.weightBytes;
    const tile = l.parts ? l.parts.map((p) => `${p.name}: ${p.stats?.mode} ${p.tile}`).join('; ') : l.stats ? `${l.stats.mode} ${l.tile}` : '';
    const thr = l.stats?.threadsPerWorkgroup ?? '';
    const sk = l.parts ? l.parts.map((p) => p.splitK).join('/') : (l.splitK ?? '');
    lines.push(`${l.name.padEnd(20)} ${(l.macs / 1e6).toFixed(1).padStart(8)} ${((100 * l.macs) / meta.total_macs_per_step).toFixed(1).padStart(6)} ${ms.toFixed(1).padStart(9)} ${((100 * ms) / total).toFixed(1).padStart(6)} ${(l.macs / 1e6 / ms).toFixed(2).padStart(7)} ${String(l.dispatches).padStart(4)} ${String(l.workgroups).padStart(6)} ${String(thr).padStart(4)} ${String(sk).padStart(6)}  ${(l.minBytes / 1e6).toFixed(2).padStart(6)} ${(l.weightBytes / 1e6).toFixed(2).padStart(6)}  ${tile}`);
  }
  lines.push(`total: ${(macs / 1e6).toFixed(1)} MMAC (meta.total_macs_per_step ${(meta.total_macs_per_step / 1e6).toFixed(1)}), sum of passes ${total.toFixed(0)} ms, min bytes touched ${(bytes / 1e6).toFixed(1)} MB/frame (weights ${(wbytes / 1e6).toFixed(1)} MB, activations/state ${((bytes - wbytes) / 1e6).toFixed(1)} MB)`);
  const ops = codec.plan.ops();
  lines.push(`per frame: ${codec.plan.dispatchCount} dispatches, ${ops.length - codec.plan.dispatchCount} copies/clears, 1 compute pass (unprofiled), 1 submit, 1 readback of ${regionOf(codec.audio).bytes} B`);
  lines.push(`GPU memory: weights ${(weights.totalBytes / 1048576).toFixed(1)} MiB, activations+state+scratch ${(codec.activationBytes / 1048576).toFixed(2)} MiB`);
  t.log(lines.join('\n'));
  assert(macs === meta.total_macs_per_step, `MAC count ${macs} != meta ${meta.total_macs_per_step}`);
}, {timeout: 3_600_000});
