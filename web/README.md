# mrt-web: Magenta RealTime in the browser on WebGPU

A hand-written WebGPU port of `mrt2_small`, the smallest Magenta RealTime
model, built for real-time streaming: every 40 ms frame, the Depthformer
turns the conditioning (style, notes, drums, guidance) into 12 codec tokens,
and the SpectroStream decoder turns them into 1920 samples of 48 kHz stereo.
All compute is WGSL compute shaders written for this project (no ML
framework). Real time means one frame in at most 40 ms (25 frames/s).

What is here:

- **Engine** (`src/engine/`): `MagentaEngine` loads both weight bundles and
  runs a frame as one GPU submit; `EngineClient` runs it in a Worker;
  `AudioPlayer` plays it through an AudioWorklet.
- **Demo** (`demo/`): pick a style, play notes, adjust sampling and
  guidance, and watch the live metrics.
- **Model benchmark** (`bench/model.html`): answers "is it real time on
  this GPU?" and gives a JSON result to paste back.
- **Model halves** (`src/depthformer/`, `src/codec/`), the **runtime and
  kernel library** (`src/gpu/`, `src/kernels/`), **NumPy golden models and
  exporters** (`tools/`) and a **browser test harness** (`src/testing/`,
  `test/`).

## Running it on your machine (real GPU)

You need Node 22, Python 3 with the repo's venv (only to export weights), the
`mrt2_small` checkpoint, and Chrome or Edge 113 or newer with a hardware GPU.
Other browsers with WebGPU should work too, but only Chromium has been tested.

```sh
# 1. Export the weights once, from the repo root (needs the checkpoint, by default
#    ~/Documents/Magenta/magenta-rt-v3/checkpoints/mrt2_small.safetensors;
#    use --checkpoint PATH for another location).
source .venv/bin/activate
python web/tools/depthformer_export.py     # web/models/mrt2_small/depthformer{,_f16}/  852 + 426 MB
python web/tools/codec_export.py           # web/models/mrt2_small/codec{,_f16}/        152 +  78 MB

# 2. Build and serve
cd web
npm install
npm run dev                                 # http://localhost:8080
```

Then open, in Chrome on the same machine (WebGPU needs `localhost` or https):

| URL | what |
|---|---|
| `http://localhost:8080/demo/` | the demo: **Load model**, then **Start** |
| `http://localhost:8080/bench/model.html` | model benchmark (f16 and f32, 50 frames each, ~1 min on a GPU) |
| `http://localhost:8080/bench/index.html` | runtime micro-benchmarks |
| `http://localhost:8080/test/index.html` | the test suite in your browser (`?grep=engine`) |

**Please send back** the JSON from the model benchmark page (it has a
Copy button). It contains the adapter, the features, ms/frame for the
Depthformer, the codec and the engine, the real-time factor, and the
per-segment GPU times. Also tell us what the demo's metrics show after about
30 s of playing: ms/frame, real-time factor, and underruns, which should stay
at 0 if it keeps up. Mention any audible glitches.
Before you run the benchmark, close other GPU-heavy tabs and keep its tab in
the foreground.

The first load downloads 504 MB (f16) or 1004 MB (f32). After that the shards
come from the browser's Cache API, which is versioned by a hash of each
manifest. Use **f16** unless you are comparing: it halves the weight traffic
and its output is within float32 round-off of an f16 golden model.

## Quick reference (development)

```sh
cd web
npm install          # esbuild, typescript, @webgpu/types (no other deps)
npm run typecheck    # tsc --noEmit, strict
npm run build        # dist/: mrt-web.js, test/, bench/, demo/, engine/ (worker + worklet)
npm test             # all default tests in headless Chromium on real WebGPU
npm test -- engine   # filter (substring or /regex/ on "file test-name")
npm test -- --slow   # include tests marked slow
npm test -- --verbose  # also print t.log() output and browser console
npm run bench        # runtime micro-benchmarks (headless); -- --quick, -- --only=matvec
npm run bench:model  # model benchmark headless (default 3 frames, f16+f32); -- --frames=10 --variants=f16
npm run demo:check   # drives the demo headless: load, play, style change, key press
                     #   -- --port (no SharedArrayBuffer) --main-thread --screenshot=/tmp/x.png
npm run dev          # watch + serve web/ on http://localhost:8080 (see the table above)
```

Tests and benchmarks use the globally installed Playwright and Chromium
(`require('playwright')`), launched with `--enable-unsafe-webgpu`; nothing is
downloaded. In a container without a GPU, Chromium uses the SwiftShader
software adapter. Everything can be tested there, but timings are CPU
emulation: one frame takes about 10-15 s, roughly 300x slower than real time.
The first line of the test output shows which adapter ran.

`web/` is served at the server root, so `models/` and `testdata/` are at
`/models/<name>/` and `/testdata/<name>/`. The server sends
COOP/COEP headers, so pages are cross-origin isolated and the player can use
a `SharedArrayBuffer`.

### Golden test vectors

```sh
source .venv/bin/activate     # from the repo root
python web/tools/depthformer_make_testdata.py   # testdata/depthformer_* (also checks vs JAX)
python web/tools/codec_make_testdata.py         # testdata/codec_*
python web/tools/e2e_make_testdata.py           # testdata/e2e_{short,long}_{f32,f16} (~15 s)
python web/tools/make_styles.py                 # models/styles.json (MusicCoCa; demo/styles.json is the committed copy)
```

Tests whose bundles are missing are skipped, not failed.

## Layout

```
src/engine/     MagentaEngine, controls, stream, Worker host/client, player + worklet
src/depthformer/  Depthformer (conditioning -> 12 tokens/frame, sampling on the GPU)
src/codec/      SpectroStream decoder (12 tokens -> 1920 x 2 samples)
src/gpu/        runtime core (device, buffers, plans, step runner, readback, profiler)
src/bundle/     weight/test-vector bundle loader (Cache API, streaming GPU upload)
src/kernels/    WGSL kernels, one file per family, each with a TS builder
src/testing/    test framework, expectClose, CPU references, page harness
src/index.ts    public entry (dist/mrt-web.js): everything above
demo/           demo page (index.html, demo.ts, demo.css, styles.json)
bench/          index.html micro-benchmarks, model.html model benchmark
test/           *.test.ts (engine/, depthformer/, codec/, gpu/, kernels/, bundle/, ...)
scripts/        build / test / bench / bench_model / demo_check / dev / server (Node)
tools/          Python: exporters, golden models, test-vector generators, bundle.py
models/ testdata/   exported bundles (gitignored)
```

## Architecture

```
 main thread (UI)                 engine Worker                         audio thread
 ┌─────────────┐  control msgs   ┌──────────────────────────────┐     ┌──────────────────┐
 │ demo.ts     │ ──────────────► │ EngineHost                   │     │ AudioWorklet     │
 │ EngineClient│ ◄────────────── │  MagentaEngine + EngineStream│     │ 'mrt-player'     │
 │ AudioPlayer │  status ~5 Hz   │   per frame: 1 submit ──► GPU│     │  ring -> output  │
 └─────────────┘                 │   1 readback (15 KB) ◄── GPU │     │  underrun count  │
                                 │   write audio ───────────────┼──►  │                  │
                                 └──────────────────────────────┘ ring└──────────────────┘
                                  SharedArrayBuffer (or MessagePort chunks)
```

**One frame on the GPU** is one pre-recorded `Plan`: the Depthformer plan
(encoder, 12 temporal layers, 12 depth levels each with an on-GPU sampler
that feeds the next level), then the codec plan; together a few hundred
dispatches (`engine.info.dispatchesPerFrame`, 296 at the time of writing). The codec reads the Depthformer's `codecTokens` buffer directly.
`StepRunner` encodes the plan into one command encoder, appends the copy of
the audio (and the 12 token ids) into a staging buffer from a small ring,
submits once, and maps the staging buffer asynchronously. All state (KV
rings, conv histories, the overlap-add tail, step counters) stays on the GPU.
Per frame the CPU writes at most a few hundred bytes: the 144 conditioning ids
when they change, and the sampling uniforms when they change. No GPU objects
are created per frame. The tests check this, and they check one submit and
one compute pass per frame.

**Pipelining.** `nextFrame()` keeps `inFlight` frames (default 2) submitted, so
the GPU starts frame n+1 while frame n is read back. A control change
therefore takes effect `inFlight - 1` frames later, plus the player's
buffer. `onBeforeSubmit(frameIndex)` lets a sequencer set controls
frame-accurately.

**Threading decision: generation runs in a dedicated Worker.** The demo
uses this by default; with `?worker=0`, the same host runs on the main thread.
WebGPU is available in workers. Moving the engine there takes these off the
UI thread: encoding (a few hundred dispatches per frame), the readback callbacks, and
the 25 Hz pump loop. Main-thread jank (layout, GC, input handling) then
cannot delay a submit or a ring write. Audio never touches the UI thread:
the Worker writes the AudioWorklet's ring directly. With 2 frames in flight
and a 120-240 ms buffer, a stall shorter than the lead is inaudible in
either configuration, so the Worker buys robustness, not throughput.
`MagentaEngine` itself uses no DOM and does not care where it runs.

**Playback** (`AudioPlayer` + `player-worklet.ts`). The AudioContext runs at
48 kHz. The ring is a `SharedArrayBuffer` when the page is cross-origin
isolated, with positions published through `Atomics`. Otherwise frames are
transferred to the worklet over a MessagePort, and the worklet reports back
how much it consumed. `EngineStream` generates while the buffered audio is
below the target lead (the demo slider, default 6 frames = 240 ms) and
otherwise sleeps. The worklet waits for `startFrames` of buffered audio before
it plays. If it runs dry while playing, that is one underrun: the missing
samples are output as silence, the worklet re-buffers until `startFrames` are
available again, and every inserted silent sample is counted (`underruns`,
`starvedSamples`). On a GPU slower than real time you therefore hear short
bursts with counted gaps, never garbled audio. `reset()` flushes the ring and
does not count an underrun. The output is `clamp(0.5 * x, -1, 1)`, the gain
the Python system applies before int16 conversion (`EngineInfo.outputGain`).

## Engine API

```ts
import {createGpu, MagentaEngine, EngineClient, AudioPlayer} from './dist/mrt-web.js';

// Direct use (main thread or your own Worker):
const gpu = await createGpu();
const engine = await MagentaEngine.load(gpu, {
  variant: 'f16',                 // or 'f32'; bundles under modelBaseUrl ('/models/mrt2_small')
  cache: true,                    // Cache API for the shards (default)
  onProgress: (p) => {},          // {phase, loadedBytes, totalBytes, cachedBytes} over both bundles
  inFlight: 2, readTokens: true, temperature: 1.3, topK: 40, seed: 0,
});
engine.setStyle(tokens12);        // raw MusicCoCa tokens [0, 1024) (-1 = masked), or null
engine.noteOn(60); engine.noteOff(60);   // live keys: onset on the next frame, then held
engine.setNotes(states128 | null);       // explicit pianoroll (-1/0/1/2/3), or null = masked
engine.setNotesMode('masked' | 'keys');
engine.setDrums(-1 | 0 | 1); engine.drumHit();   // drumHit = 1 for one frame
engine.setCfg({musiccoca: 3, notes: 1, drums: 1});
engine.setSampling({temperature: 1.3, topK: 40, seed: 0});  // topK clamped to [1, 1024]
engine.reset();                   // frame 0 again (silent: the codec's 40 ms lookahead)
const f = await engine.nextFrame();      // {index, audio: Float32Array(3840) L R L R, tokens, submittedAt, readyAt}
engine.metrics();                 // msPerFrame, realtimeFactor (= 40 / msPerFrame), latencyMs, deliveredFps, ...
engine.setProfiling(true); engine.gpuTiming();   // per-segment GPU ms (timestamp-query) + per-half sums
engine.info;                      // dispatchesPerFrame, submitsPerFrame (1), readbackBytesPerFrame, outputGain, ...
await engine.destroy();

// Worker + playback (what the demo does):
const client = EngineClient.create();             // {worker: false} to run on this thread
const ready = await client.load({variant: 'f16'}, onProgress);
const player = await AudioPlayer.create();        // after a user gesture
player.setGain(ready.info.outputGain);
client.attachPlayer(player);
client.onStatus = (s) => {};                       // engine metrics, lead, GPU timing, last tokens, cond ids
player.onStats = (s) => {};                        // state, bufferedSamples, underruns, starvedSamples, peak
client.setStyle(tokens12); client.noteOn(60);      // same control methods, fire-and-forget
client.start(6); await player.start();             // target lead 6 frames
client.stop(); player.stop();
```

The defaults match the Python system: temperature 1.3, top-k 40, CFG 3.0 for
style, 1.0 for notes and 1.0 for drums, and all conditioning masked until set.
Styles are precomputed token lists. `demo/styles.json` has 32 text prompts
encoded by `tools/make_styles.py` with MusicCoCa.

## Verification status

- `test/engine/engine.test.ts`: the engine runs free (the GPU sampler picks
  the tokens) against `tools/e2e_make_testdata.py`, which chains
  `depthformer_golden.step` and `codec_golden.step`. It runs with the f16
  bundles (against an f16 golden) and with the f32 bundles. It changes the
  conditioning and sampling mid-stream at frame 3. The tokens must be
  identical, and the audio must reach an SNR of 90 dB or more; measured on
  SwiftShader, about 116-123 dB per frame. Frame 0 must be exact silence.
  The test also runs `reset()` and asserts one submit, one compute pass and
  one readback map per frame, and no GPU object creation. A 48-frame run past
  the 41-frame attention horizon, with three conditioning changes, is behind
  `--slow`.
- `npm run demo:check` drives the demo headless. It checks that samples reach
  the worklet and are not silent after frame 0, that a style change and a key
  press reach the conditioning, that metrics are shown and that underruns are
  counted.

## Limitations

- **No MusicCoCa in the browser.** Styles are precomputed RVQ tokens of text
  prompts. Arbitrary text or audio prompts need `tools/make_styles.py`, which
  runs the TFLite text encoder in Python.
- **Tested only in Chromium, on a software adapter.** All correctness tests
  run on SwiftShader. The real-time question can only be answered on real
  hardware (see above). Safari and Firefox are untested.
- Only `mrt2_small`. The audio-to-audio (A2A) models are not supported.
- Sampling uses the web hash RNG from the golden spec, not JAX's threefry,
  so a given seed does not reproduce a JAX run token for token. The sampling
  distribution is the same.
- The output gain is fixed at the system's 0.5; there is no limiter beyond
  clipping.

# Runtime and kernel reference

The building blocks the two model halves are made of.

## Core concepts

**The step plan.** A streaming step is hundreds of tiny dispatches; per-op
allocation or bind-group creation in the hot path would dominate. So:

1. At init, every kernel call (`await matvec(gpu, {...})`, `await attention(...)`,
   ...) compiles (cached) its pipeline, creates its uniform buffer and bind
   group, and returns an immutable `Dispatch {pipeline, bindGroup, workgroups}`.
   Sizes, offsets and strides are baked into that per-dispatch uniform.
2. Dispatches are added, in order, to a `Plan` (optionally grouped in labeled
   segments for profiling).
3. Each step, `StepRunner.submit()` encodes the whole plan into one command
   encoder (one compute pass per run of dispatches, redundant `setPipeline`
   skipped), appends the readback copies, and submits once. No GPU objects
   are created per step.

**State lives on the GPU.** KV rings, conv history, sampled tokens and step
counters are buffers updated by shaders. Kernels that depend on "where are we
in the stream" read a `Counter` (a u32 in a `CounterSet` buffer) at run time,
e.g. `yRing`/`ringWrite` slot = `(counter + staticPos) % capacity`, attention
valid length `min(counter + validAdd, capacity)`, sampling RNG stream, and
overlap-add parity. The plan advances counters itself (`advanceCounters`
dispatch, usually last). The CPU only writes small inputs per step
(`writeTensor` or a `ParamBlock`) and reads back a few bytes asynchronously.

**Tensors are views.** `Tensor = {buffer, byteOffset, shape, dtype, label}`.
Many tensors can share one buffer (weights live in arenas). WebGPU requires
storage-binding offsets aligned to 256 B, so kernels bind an aligned window
(`bindView`) and receive the remaining element offset in their uniform: any
4-byte-aligned view works. Vectorized (vec4) kernel variants are chosen
automatically when offsets/strides are multiples of 4 elements.

**dtypes.** `'f32' | 'f16' | 'i32' | 'u32'`. `'f16'` tensors are packed pairs
of halves in u32 words, decoded in WGSL with `unpack2x16float` (no
`shader-f16` feature needed); kernels accept f16 *weights* (matvec, embed,
conv2d), activations are always f32. f16 tensors must have even element
offsets (pairs).

## API for model engineers

### Device

```ts
import {createGpu, describeGpu} from '../gpu/device.js';
const gpu = await createGpu();              // high-performance adapter, limits raised to adapter max
gpu.features.shaderF16 / .timestampQuery / .subgroups   // detected optional features
gpu.limits.maxStorageBufferBindingSize      // etc.
console.log(describeGpu(gpu));
```

In tests use the shared `t.gpu` instead.

### Loading weights and test vectors (bundle format)

The format is defined by `tools/bundle.py` (`manifest.json` + `shard_*.bin`,
little-endian, row-major; dtypes float32/float16/int32/uint32/int16/uint16/
int8/uint8). `src/bundle/bundle.ts` reads exactly that.

```ts
import {openBundle} from '../bundle/bundle.js';
const b = await openBundle('/models/mrt2_small/depthformer', {cache: true});
b.meta;                      // manifest.meta (free-form, from the exporter)
b.names(); b.info(name);     // {dtype, shape, shard, offset, nbytes}

// CPU arrays (test vectors): one copy per tensor, shard buffers released.
const m = await b.readTensors(['x', 'y'], {expandF16: true});   // Map<string, CpuArray>
const x = await b.readF32('x');

// GPU upload (weights): streamed shard by shard, each tensor uploaded as soon
// as its bytes arrive; no CPU copy is kept alive.
const w = await b.upload(gpu, {
  select: (name) => name.startsWith('temporal/'),
  dtype: (name, info) => (info.shape.length >= 2 ? 'f16' : 'f32'),   // 'keep' | 'f32' | 'f16'
  transpose: (name) => name.endsWith('/kernel'),  // [d0, ...rest] -> [prod(rest), d0] ('io' -> 'oi')
  onProgress: (p) => console.log(p.loadedBytes / p.totalBytes, p.cachedBytes),
});
const wq: Tensor = w.get('temporal/layer_0/q/kernel');
```

- Weights are packed into a few large arena buffers (default
  `min(256 MiB, maxBufferSize)`), every tensor 256-B aligned. Each tensor's
  `Tensor` view is what kernels take. Integer tensors are widened to i32/u32.
- `cache: true` stores shards in the Cache API under a key versioned by a
  hash of `manifest.json`; stale versions are deleted when the manifest
  changes. `Progress.cachedBytes` tells how much came from cache.
- Golden vectors: `loadTestBundle(name)` opens `/testdata/<name>/` and
  *skips* the test (not fails) if it has not been generated;
  `loadModelBundle(name)` likewise for `/models/<name>/`.

### Activations and state

```ts
const reg = new BufferRegistry(gpu, 'temporal/');
const h = reg.alloc('h', [1024]);                 // f32, zero-initialized
const toks = reg.alloc('tokens', [16], 'u32');
const kRing = reg.alloc('l0/k_ring', [42, 1024]);
reg.destroy();                                     // when done

const counters = new CounterSet(gpu, ['frame', 'level']);
const frame = counters.counter('frame');           // Counter {state, index}
counters.reset({frame: 0});
```

`createTensor(gpu, shape, dtype, {init})`, `subview(t, elemOffset, shape)`,
`reshape`, `writeTensor(gpu, t, data, elementStart)` are the primitives.

### Building a plan

Every kernel builder is `async (gpu, args) => Dispatch` (see the doc comment
at the top of each file for exact semantics):

| kernel | file | notes |
|---|---|---|
| `matvec` | matvec.ts | y = act(W x + b) (+y). Layout `'oi'` ([out,in]) or `'io'` ([in,out], JAX Dense); f32/f16 W; batch 1..8; `outRange`; `yRing` (write into ring slot chosen by a counter); `accumulate`. |
| `normResidual`, `norm` | norm.ts | `residual += norm1(x); out = norm2(residual)`; RMS or Layer norm (eps 1e-6 default), either norm optional. Implements the `primer_hybrid` post-norm + next pre-norm in one dispatch. |
| `embed` | embed.ts | gather / gather-sum of table rows for C channels with static channel offsets, `reservedBelow`, scale, accumulate; out-of-range ids contribute 0. |
| `attention` | attention.ts | single-query multi-head attention over a KV ring: valid length from a counter, optional sink K/V per head (logit uses the unscaled query, as in sequence_layers), per-dim or scalar query scale, soft cap, `zeroFullyMasked`, GQA, batch. Order of ring slots does not matter (no positional encoding in mrt2). |
| `ringWrite`, `copy2d`, `advanceCounters`, `CounterSet` | state.ts | append K/V (1 or 2 pairs) into a ring slot; strided 2-D copy/accumulate; counter increments. |
| `sample`, `argmax`, `createSamplingParams` | sample.ts | over logits[start, start+count): soft cap, CFG (`l + s*(l-uncond)`), temperature, exact top-k with `top_k` clamped to [1, count] (0 or less acts as 1, i.e. greedy; it no longer means "off"; use `count` to keep everything), Gumbel-max with the golden counter-hash noise `pcg4d(seed, frame, level, i)` (depthformer_golden.py section 6; bit-exact hash and uniform, noise within a few ulp); greedy when temperature <= 0 or top_k == 1; writes the token id (+`outAdd`) to a token buffer on the GPU, optional teacher forcing and codec-index output. |
| `elementwise`, `add`, `addInPlace`, `scale`, `fill` | elementwise.ts | generated element-wise kernel from a WGSL expression, with broadcast by `div`/`mod`. |
| `conv2d` | conv2d.ts | general `conv_general_dilated` over [T, F, C] with strides, explicit padding, lhs/rhs dilation (=> transposed conv), input pre-activation (ELU), output activation, f32/f16 weights [KT,KF,Cin,Cout] (HWIO, as in the checkpoint). Helpers `transposeConvPadding`, `convOutputSize`, `convShapes`. |
| `overlapAdd`, `upsample2d`, `hannWindow`, `inverseStftWindow`, `irfftBasis` | audio.ts | streaming overlap-add with carried tail on GPU; iSTFT = `matvec` with the `irfftBasis` matrix + `overlapAdd`. |

```ts
const plan = new Plan('depthformer_step');
plan.segment('embed').add(await embed(gpu, {...}));
plan.segment('layer0/attn').add(
  await matvec(gpu, {label: 'l0/q', weight: wq, layout: 'oi', x: pre, y: q}),
  await matvec(gpu, {label: 'l0/k', weight: wk, layout: 'oi', x: pre, y: kRing,
                     yRing: {counter: frame, capacity: 42, slotStride: 1024}}),
  ...
);
plan.segment('head').add(await sample(gpu, {...}), await advanceCounters(gpu, [frame]));
plan.add(otherPlan);            // plans compose
plan.copy(src, dst, bytes);     // buffer copies are plan ops too
```

Labels matter: they appear in validation errors and in profiler output.

### Running steps and reading back

```ts
const sampling = createSamplingParams(gpu, {temperature: 1.1, topK: 40, seed: 1});
const runner = new StepRunner(gpu, {
  plan,
  readback: [regionOf(tokens, 12), regionOf(audio)],  // copied each step into one staging buffer
  slots: 3,                    // steps in flight
  params: [sampling],          // ParamBlocks flushed (if dirty) before each submit
});

// One step: write inputs, encode + submit once; returns immediately.
const pending = await runner.submit(() => writeTensor(gpu, condIn, condIds));
// ...submit the next step here if you want pipelining...
const slot = (await pending.read())!;   // mapped staging buffer
const toks = slot.u32(0);               // views valid until release()
const pcm = slot.f32(1);
consume(toks, pcm);
slot.release();                         // return the staging buffer to the ring
```

`submit()` only waits when all `slots` readbacks are still held (back
pressure). `sampling.set('temperature', 0.9)` changes a parameter for the next
submit with no pipeline rebuild. For tests and one-offs, `runPlan(gpu, plan)`
and `readF32(gpu, tensor)` (or `t.readF32(tensor)` in tests) are the slow, simple paths.

### Profiling

```ts
const prof = new GpuProfiler(gpu);          // 'timestamp' mode if supported, else 'wall'
const runner = new StepRunner(gpu, {plan, profiler: prof});
for (...) (await runner.step())?.release();
console.log(prof.table());                  // mean/min/max ms per plan segment
```

With a profiler, each segment is encoded as its own compute pass with
timestamp writes. Chrome quantizes timestamps to 100 us unless launched with
`--enable-dawn-features=allow_unsafe_apis`. `profileSegmentsWall(gpu, plan)`
times segments by submitting them separately (works everywhere).

## Design decisions that constrain model code

- **At most 8 storage buffers per kernel** (WebGPU default limit is 8 per
  stage; we raise to the adapter max but do not rely on it). Kernels with
  optional inputs bind small dummy buffers.
- **Weights**: arenas of up to 256 MiB, tensors 256-B aligned, one binding
  per tensor view (binding size = tensor size), so nothing depends on
  `maxStorageBufferBindingSize` beyond the largest single tensor (codec
  quantizer embedding [64, 1024, 256], 67 MB f32; decoder embedding
  [12294, 1024], 50 MB f32), which fits the 128 MiB WebGPU default. A tensor
  larger than the arena size gets an arena of its own. Arenas must fit
  `maxBufferSize` (>= 256 MiB on all WebGPU devices).
- **Workgroup sizes**: matvec 256 threads (oi: 256/TPR rows per workgroup, TPR
  32 for K >= 512; io: 64 outputs x 16 K-slices), norm 256 per row,
  attention 64 per (head, batch), sample one workgroup of 256 (count <= 8192),
  conv2d 64, elementwise 256 with 2-D grid folding beyond 65535 workgroups.
- **Matvec layout**: `'oi'` is the expected GPU winner (coalesced, every
  weight read once, 512 workgroups for 4096x1024) and the loader can
  transpose 'io' checkpoint kernels at upload time. This is **not yet
  measured on a real GPU**; on SwiftShader `'io'` is 2-3x faster. Benchmark
  on target hardware (`npm run bench`) before committing to one.
- **Uniforms**: each `Dispatch` owns a small immutable uniform buffer with its
  sizes/offsets. Per-step varying values go through `Counter`s (GPU-updated)
  or `ParamBlock`s (CPU-updated, flushed by `StepRunner`).
- **RNG**: sampling follows the web spec in `tools/depthformer_golden.py`
  section 6: Gumbel noise from a counter-based `pcg4d(seed, frame, level, i)`
  hash (`WGSL_GUMBEL` in sample.ts; CPU twins `hashUniformRef` /
  `gumbelRef` in testing/ref.ts). Given identical logits, a draw differs
  from the NumPy golden model only when the two best scores are within
  ~1e-6, so free-running GPU output reproduces golden tokens exactly. It is
  *not* JAX's threefry: sampled sequences do not match JAX runs token for
  token (the distribution is the same). `rand_uniform` (`WGSL_RNG` in
  common.ts, nested PCG) is a separate generic helper for tests.

## Semantics notes from the model code (read before wiring)

- `mrt2_small` (`MagentaRTMIDISmall`) has **no encoder transformer layers**:
  the encoder body is `sl.Identity`. The checkpoint's encoder is the MuLan
  embedder (sum of 12 `mulan_dequantizer` rows [12372, 768] ->
  `depth_input_adapter` [768, 256]) and a `regular_embedder` [1536, 256]
  (MultiChannelEmbedding, mean over channels), combined by MEAN, then
  `encoder_ln` LayerNorm(eps 1e-6). Check with the exporter engineer.
- Temporal decoder: `primer_hybrid` RMSNorm (eps 1e-6) pre and post each
  sublayer; GELU (tanh approximation, `jax.nn.gelu` default) FFN with biases;
  no RoPE; per-dim query scale `1.442695041/sqrt(D) * softplus(param)`
  (`perDimScale()`); one sink K/V per head in self- and cross-attention;
  41 past frames + current = 42 ring slots; invalid logits -1e9.
- Depth decoder: no sinks, `zeroFullyMasked: true`, state reset per frame,
  final LayerNorm, logits soft cap 30, valid range per level
  `[6 + l*1024, 6 + (l+1)*1024)`, sampling = Gumbel-max after top-k.
- JAX computes in bf16; we compute in f32 (weights optionally f16), so expect
  ~1e-2 relative differences against JAX goldens unless they were produced in
  f32.
- Codec: conv kernels are HWIO; `Conv2DTranspose` is `conv_general_dilated`
  with `lhs_dilation = strides` and an *unflipped* kernel (verified against
  sequence_layers in `test/kernels/conv2d.test.ts`); in step mode the bias is
  added after overlap-add.

## Conventions

- Model code: `src/depthformer/` and `src/codec/` (one directory each, no
  cross-imports between them; shared helpers go to `src/kernels/` or
  `src/gpu/`); `src/engine/` composes them through their public API only
  (`plan`, `codecTokens`, `audio`, `params`, `setConditioning`,
  `setSampling`, `reset`). Tests in `test/depthformer/`, `test/codec/`,
  `test/engine/`.
- Build a model object in an `async create(gpu, weights)` that allocates all
  buffers and returns the plan(s); a `step()` method only writes inputs and
  calls `runner.submit()`.
- Tensor and dispatch labels: `<model>/<layer>/<op>` mirroring checkpoint
  names, e.g. `temporal/layer_3/self_attn/q`.
- Files: `camelCase` functions, `PascalCase` classes, kebab or snake file
  names as already used. New `.ts` files start with the Apache license
  header (copy from any existing file).
- No GPU object creation after init; no `await` on the GPU inside a step
  except the readback.

### Adding a kernel

1. New file (or extend one) in `src/kernels/`: write the WGSL as a template
   string, use `ParamStruct` for its uniform, `wgslLoader()` for f32/f16
   inputs, `bindView()` for every tensor, `buildDispatch()` to compile + bind.
   Document the exact semantics (and which model code they mirror) in the
   file's doc comment.
2. Export it from `src/kernels/index.ts`.
3. Add a CPU reference to `src/testing/ref.ts` and a test in
   `test/kernels/` with random inputs and awkward sizes (size 1, non-multiples
   of the workgroup size, unaligned offsets, f16 weights).
4. To swap an implementation (e.g. a fused or subgroup kernel), keep the
   builder signature; the plan wiring does not change.

### Writing a test

```ts
import {test, expectClose, runPlan, loadTestBundle} from '../../src/testing/index.js';

test('temporal layer 0 matches numpy', async (t) => {
  const b = await loadTestBundle('temporal_layer0');   // skipped if absent
  const x = await b.readF32('x');
  const y = t.zeros([1024]);                           // freed after the test
  const plan = new Plan('t').add(await matvec(t.gpu, {weight: t.tensor(w, [1024, 1024]), layout: 'oi', x: t.tensor(x), y}));
  await runPlan(t.gpu, plan);
  expectClose(await t.readF32(y), await b.readF32('y'), {atol: 1e-4, rtol: 1e-3, label: 'y'});
}, {timeout: 120_000});   // or test.slow(...) / {slow: true}: only with --slow
```

- Any `*.test.ts` under `test/` or `src/` is picked up automatically.
- `expectClose` failures print mismatch count, max abs/rel error with index,
  the first mismatch and a context window. `t.log()` output is shown on
  failure (or with `--verbose`).
- Each test runs inside GPU error scopes, and uncaptured device errors are
  routed to the running test: WGSL compile errors (with numbered source) and
  validation errors always fail the test. Default timeout 60 s (slow: 600 s).
- `test/demo/toy_transformer.test.ts` is the reference pattern: a 2-layer
  streaming transformer with KV rings, sinks, on-GPU sampling fed back as the
  next input, run for 17 steps (> 3x ring capacity) with one submit and one
  readback per step, checked step by step against a CPU model.
- `test/probes/harness.test.ts` holds deliberately failing probes (broken
  WGSL, validation errors, numeric mismatch, timeout), run only with
  `npm test -- --probes probe`; all of them must FAIL.
