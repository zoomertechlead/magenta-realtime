# mrt-web: Magenta RealTime in the browser on WebGPU

A hand-written WebGPU port of `mrt2_small`, the smallest Magenta RealTime
model, built for real-time streaming. Every 40 ms frame, the Depthformer
turns the conditioning (style, notes, drums, guidance) into 12 codec tokens,
and the SpectroStream decoder (the codec) turns them into 1920 samples of
48 kHz stereo. All compute is WGSL compute shaders written for this project
(no ML framework). Real time means one frame in at most 40 ms (25 frames/s).

**Status, in one paragraph.** Everything below is tested for correctness
in headless Chromium on SwiftShader, a CPU software adapter, against NumPy
golden models. **Nothing has been measured on a real GPU.** On SwiftShader a
frame takes about 5-20 s (CPU emulation), so this README contains no
real-time numbers: the only numbers in it are hardware-independent counts
(dispatches, bytes) and SwiftShader correctness results. Whether the model
runs in real time, and which weights, plan and tiles are fastest, is what
the first run on real hardware (next section) has to tell us.

## First run on real hardware: what to do and what to send back

You need Node 22, Python 3 with the repo's venv (to export weights and make
the golden vectors), the `mrt2_small` checkpoint, and Chrome or Edge 113 or
newer on a machine with a hardware GPU.

```sh
# 1. From the repo root: export the weights (once; needs the checkpoint, by default
#    ~/Documents/Magenta/magenta-rt-v3/checkpoints/mrt2_small.safetensors;
#    pass --checkpoint PATH for another location).
source .venv/bin/activate
python web/tools/depthformer_export.py              # depthformer/ (893 MB) + depthformer_f16/ (446 MB)
python web/tools/depthformer_export.py --dtype q8   # depthformer_q8/ (253 MB)
python web/tools/codec_export.py                    # codec/ (159 MB) + codec_f16/ (81 MB)

# 2. Golden vectors for the parity check (short ones only: 5 frames per variant;
#    28 s here on 4 CPU cores; the long ones are only for the slow tests).
python web/tools/e2e_make_testdata.py --kinds short

# 3. Build and serve
cd web
npm install
npm run dev                                         # http://localhost:8080
```

Then, in Chrome on the same machine (WebGPU needs `localhost` or https),
with other GPU-heavy tabs closed and the tab in the foreground:

1. Open `http://localhost:8080/bench/model.html`, tick **Also calibrate**,
   press **Start**. The page says how long it expects to take (an estimate:
   a few minutes plus the first download of 1.8 GB of weights, plus several
   minutes for calibration). It shows the step it is on and the elapsed
   time.
2. When it says *done*, press **Copy** next to "Result JSON" and send us
   the whole JSON. It contains: the adapter, its features and limits (adapter
   and device); for q8, f16 and f32: graded parity with the NumPy golden
   model (see "Parity on real hardware"),
   ms/frame of the Depthformer alone, the codec alone and the composed engine
   (one frame at a time and back to back), streaming with 2 frames in flight,
   and the per-segment GPU time (timestamp queries); an A/B of the
   Depthformer plan (fused vs reference, `fuseNorms`, `adaptedTable`,
   `skipUnchangedConditioning` on/off) and of the codec (reasoned tiles vs the
   phase-2 tile, iSTFT variants); the calibration result and the tuning JSON;
   parity and streaming ms/frame re-checked with that tuning applied; and
   every GPU error, if any.
3. Press **Save for the demo**, then open `http://localhost:8080/demo/`,
   pick the weights the benchmark found fastest (its summary table), press
   **Load model** (the line under it should say the tuning came from this
   browser), then **Start**. After about 30 s of playing, tell us what the
   metrics show (ms/frame, real-time factor, underruns: 0 if it keeps up)
   and whether you hear glitches.
4. If anything shows a red banner (GPU validation error, device lost,
   loading failed), copy its text too; the page keeps it on screen.

If the page cannot finish, the JSON is still filled with what was measured
up to the failure. `?variants=q8` (or `f16`, `f32`) limits the run to one
weights variant; `?frames=10&warmup=2` makes it shorter.

## Quick reference (development)

```sh
cd web
npm install          # esbuild, typescript, @webgpu/types (no other deps)
npm run typecheck    # tsc --noEmit, strict
npm run build        # dist/: mrt-web.js, test/, bench/, demo/, engine/ (worker + worklet)
npm test             # all default tests in headless Chromium on real WebGPU
npm test -- '/engine.e2e.q8/'   # filter: substring or /regex/ on "file test-name"; each argument
                                #   is one pattern; npm may split arguments at spaces, so use . for them
npm test -- --slow   # include tests marked slow (40-90 min each on SwiftShader)
npm test -- --verbose  # also print t.log() output and browser console
npm run bench        # runtime micro-benchmarks (headless); -- --quick, -- --only=matvec
npm run bench:model  # model benchmark headless; tiny defaults (q8, 1 frame); see scripts/bench_model.mjs
npm run demo:check   # drives the demo headless: load, play, style change, key press
                     #   -- --variant=q8 --port (no SharedArrayBuffer) --main-thread --screenshot=/tmp/x.png
npm run dev          # watch + serve web/ on http://localhost:8080
```

| URL (with `npm run dev`) | what |
|---|---|
| `/demo/` | the demo: weights and tuning, **Load model**, then **Start** |
| `/bench/model.html` | the model benchmark and calibration (above) |
| `/bench/index.html` | runtime micro-benchmarks |
| `/test/index.html` | the test suite in your browser (`?grep=engine`) |

Tests and benchmarks use the globally installed Playwright and Chromium
(`require('playwright')`), launched with `--enable-unsafe-webgpu`; nothing is
downloaded. In a container without a GPU, Chromium uses SwiftShader; the
first line of the test output shows which adapter ran.

`web/` is served at the server root, so `models/` and `testdata/` are at
`/models/<name>/` and `/testdata/<name>/` (both gitignored). The server sends
COOP/COEP headers, so pages are cross-origin isolated and the player can use
a `SharedArrayBuffer`.

### Weights and golden vectors

```sh
source .venv/bin/activate     # from the repo root
python web/tools/depthformer_export.py [--dtype q8]   # models/mrt2_small/depthformer{,_f16,_q8}
python web/tools/codec_export.py                       # models/mrt2_small/codec{,_f16}
python web/tools/depthformer_make_testdata.py   # testdata/depthformer_* (also checks vs JAX)
python web/tools/depthformer_quality.py         # testdata/depthformer_q8 (q8 reference + quality table)
python web/tools/codec_make_testdata.py         # testdata/codec_*
python web/tools/e2e_make_testdata.py           # testdata/e2e_{short,long}_{f32,f16,q8}
python web/tools/make_styles.py                 # models/styles.json (MusicCoCa; demo/styles.json is the committed copy)
```

Tests whose bundles are missing are skipped, not failed. Measured here (4
shared CPU cores): `e2e_make_testdata.py --kinds short` (all three variants)
took 28 s; `--variants q8` (short and long) took 8.4 min, most of it the
48-frame long run.

## Weights variants

| variant | Depthformer bundle | codec bundle | download | weights read per frame (computed) |
|---|---|---|---|---|
| `f16` (default) | `depthformer_f16/` | `codec_f16/` | 528 MB | 725 MB (713 MB when the conditioning is unchanged) + 73 MB |
| `q8` | `depthformer_q8/` (int8 matrices, one float32 scale per group of 64; other tensors f16) | `codec_f16/` | 335 MB | 386 MB (379 MB) + 73 MB |
| `f32` | `depthformer/` | `codec/` | 1052 MB | 1450 MB (1425 MB) + 145 MB |

Compute is float32 in every variant; only the stored weights differ. The
codec has no 8-bit export, and q8 exists to minimize weight traffic, so q8
pairs with the f16 codec rather than the f32 one (half the codec bytes per
frame). Quality cost of the Depthformer weights against the float32 golden,
teacher-forced over 64 frames (`depthformer_quality.py`, computed in NumPy):
f16 agrees on the argmax of 99.9% of the 768 draws (mean KL 2.5e-6), q8 on
97.0% (mean KL 1.4e-3, top-40 set overlap 97.8%). Whether q8 is audibly
different has not been judged by a listener.

**Port vs production.** The production Magenta RT system runs this model in
bfloat16; this port reproduces the float32 model (all variants compute in
float32). An independent check by the project's reviewer of the port (f32)
against the bf16 production computation found a KL divergence of about 9e-4
per level (max 2.3e-3) and argmax agreement of 94.8%; bf16 ties also make
production's top-40 keep 41 tokens on average where the port keeps exactly
40. So the port differs from production by about as much as q8 differs from
the float32 model (same order of magnitude of KL; computed in different
setups, not directly comparable). Bytes per frame in the table are computed
from the built plans (`engine.info`) and printed by the tests: they count every weight
byte the plan reads (the depth decoder runs once per level, 12 times per
frame, so its weights count 12 times), which is the weight traffic a GPU
must sustain 25 times per second (q8: 459 MB x 25 = 11.5 GB/s, computed).

## Layout

```
src/engine/     MagentaEngine, controls, stream, Worker host/client, player + worklet,
                tuning (EngineTuning, findTuning), parity (checkParity)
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
 └─────────────┘  errors         │   1 readback (15 KB) ◄── GPU │     │  underrun count  │
                                 │   write audio ───────────────┼──►  │                  │
                                 └──────────────────────────────┘ ring└──────────────────┘
                                  SharedArrayBuffer (or MessagePort chunks)
```

- **Engine** (`src/engine/`): `MagentaEngine` loads both bundles and runs a
  frame as one GPU submit; `EngineClient` runs it in a Worker;
  `AudioPlayer` plays it through an AudioWorklet; `EngineTuning`
  (`tuning.ts`) and `checkParity` (`parity.ts`).
- **Depthformer** (`src/depthformer/`): conditioning + previous tokens ->
  12 tokens per frame, sampling on the GPU. Two plan builders: `'fused'`
  (default) and `'reference'`.
- **Codec** (`src/codec/`): 12 tokens -> 1920 x 2 samples; streaming convs
  with the history kept in ring buffers, three conv kernel variants with
  per-layer tiles, iSTFT synthesis with compensated accumulation.
- **Runtime and kernels** (`src/gpu/`, `src/kernels/`), **NumPy golden
  models and exporters** (`tools/`), **browser test harness**
  (`src/testing/`, `test/`), **demo** (`demo/`), **benchmarks** (`bench/`).

**One frame on the GPU** is one pre-recorded `Plan`: the Depthformer plan
(encoder, 12 temporal layers, 12 depth levels each with an on-GPU sampler
that feeds the next level), then the codec plan
(`engine.info.dispatchesPerFrame`: 289 with the default fused
Depthformer). The codec reads the Depthformer's `codecTokens` buffer
directly. `StepRunner` encodes the plan into one command encoder, appends
the copy of the audio (and the 12 token ids) into a staging buffer from a
small ring, submits once, and maps the staging buffer asynchronously. All
state (KV rings, conv histories, the overlap-add tail, step counters) stays
on the GPU. Per frame the CPU writes at most a few hundred bytes: the 144
conditioning ids when they change, and the sampling uniforms when they
change. No GPU objects are created per frame. The tests check this, and
they check one submit and one compute pass per frame.

**Pipelining.** `nextFrame()` keeps `inFlight` frames (default 2) submitted, so
the GPU starts frame n+1 while frame n is read back. A control change
therefore takes effect `inFlight - 1` frames later, plus the player's
buffer. `onBeforeSubmit(frameIndex)` lets a sequencer set controls
frame-accurately (sampling changes made there apply to that frame:
`StepRunner` flushes parameter blocks after `prepare`).

**Threading decision: generation runs in a dedicated Worker.** The demo
uses this by default; with `?worker=0`, the same host runs on the main thread.
Moving the engine there takes these off the UI thread: encoding (a few
hundred dispatches per frame), the readback callbacks, and the 25 Hz pump
loop. Main-thread jank (layout, GC, input handling) then cannot delay a
submit or a ring write. Audio never touches the UI thread: the Worker writes
the AudioWorklet's ring directly. With 2 frames in flight and a 120-240 ms
buffer, a stall shorter than the lead is inaudible in either configuration,
so the Worker buys robustness, not throughput. `MagentaEngine` itself uses
no DOM and does not care where it runs.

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

Ring details that matter for long sessions (`ring.ts`, CPU-tested in
`test/engine/ring.test.ts`):
- `AudioPlayer` rounds its ring capacity up to a power of two (default 150
  frames = 288000 sample frames -> 524288), and positions are wrapping int32
  counters of sample frames, so the slot index stays continuous when the
  counters pass 2^31 (after 12.4 h at 48 kHz, computed); with the old
  capacity of 288000, which does not divide 2^32, the index jumped there.
- A flush is published by the producer: it records the write position at
  the flush, and the worklet moves its read position there when it next
  runs. Audio written after the flush is kept even if the AudioContext was
  suspended and applies the flush late. In MessagePort mode every flush bumps
  an epoch, and consumption reports from an older epoch are ignored, so
  `buffered()` is never overstated after a flush. (MessagePort mode also had
  a bug where the written count read the length of the already transferred,
  detached chunk, so `buffered()` went negative and the generator never
  throttled; fixed.)
- Stop then start: frames already submitted to the GPU are delivered on the
  next start (the model state has already advanced past them, so dropping
  them would skip audio), but whatever the player had buffered is dropped by
  `player.stop()`, so playback resumes about one lead (default 240 ms) later
  in the piece. Use `reset()` for a fresh start from frame 0.

Shard caching (`bundle.ts`): if the Cache API is unavailable or a write is
rejected (quota, private mode), loading continues uncached with a console
warning; a cache failure never fails a load.

## What was optimized (hardware-independent numbers)

All counts below are computed from the built plans (`engine.info`,
`depthformer.stats`, `codec.layers`) and printed by the tests; none is a
timing.

**Depthformer.** The `'fused'` plan folds every residual add + norm into the
prologue of the next matvec, writes self-attention K/V straight into the
ring slots from the QKV matvec, stacks the 12 cross-attention K/V
projections into one dispatch that is skipped (previous ring slot copied,
bit-identical) when the GPU sees the conditioning unchanged, precomputes the
Gumbel noise of all levels at the start of the frame, and gathers each depth
level's input from a load-time table `dep.adapter @ dec.embed`. Dispatches
per frame: 244 fused vs 425 reference (the engine: 289 vs 470 with the codec). Weight bytes read per frame
(conditioning changed / unchanged): f16 725 / 713 MB, q8 386 / 379 MB,
f32 1450 / 1425 MB (the reference plan: f16 743 MB either way). The `'reference'` plan supports f16 and f32 weights only (no q8). Launch shapes and the three
switches are a `DepthformerTuning`; `calibrateDepthformer` times them on the
device. **Caveat:** on SwiftShader the fused f32 plan was *slower* than the
reference plan (the per-workgroup norm prologues add workgroup barriers,
which are expensive in CPU emulation). It is the default on reasoning
(fewer dependent dispatches, fewer bytes) only; the benchmark's A/B decides
on real hardware. For the record, one headless `npm run bench:model` A/B here
(f16, one warm frame each, measured on SwiftShader, so it says nothing about a
GPU): fused 5.2 s/frame, reference 5.3 s latency but 6.4 s back to back,
`fuseNorms` off 2.5 s, `adaptedTable` off 5.3 s.

**Codec.** Three conv kernel variants (`'direct'` for the weight-streaming
layers with at most 16 positions, `'halo'` with a staged input rectangle,
`'tiled'` implicit GEMM), a per-layer `TileConfig` with split-K, chosen by a
reasoned default (`defaultConvTile`) and overridable by a `CodecTuning` from
`calibrateCodec`; iSTFT synthesis using the basis symmetry (half the
columns) and compensated (Dot2) accumulation, which removed the decoder's
largest error source. Codec dispatches per frame: 45; weight bytes
per frame 73 MB with `codec_f16`, 145 MB with `codec`. Optional `codecWeightPrecision: 'f16-early' | 'f16'`
converts f32 codec weights at upload (lossy; opt-in). **Caveat** from its
author: a different tiling changes the summation order, which can move the
int16 parity check to its edge; that is why the benchmark re-checks parity
after applying a calibrated tuning.

## Tuning: calibrate, save, apply

```ts
const tuning: EngineTuning = {
  version: 1,
  depthformer: {matvec: {...}, fuseNorms: true, adaptedTable: true, skipUnchangedConditioning: true},
  codec: {version: 1, layers: {'block3/conv': {mode: 'halo', ...}, ...}},
  depthformerPipeline: 'fused',          // optional; f16 / f32 only
  source: {adapter: '...', date: '...'},
};
await MagentaEngine.load(gpu, {variant: 'q8', tuning});
```

- The benchmark's Calibrate step runs `calibrateDepthformer` and
  `calibrateCodec` on the fastest variant it measured, builds this JSON,
  reloads the engine with it and re-checks parity and streaming speed.
- **Save for the demo** stores it in `localStorage` (this browser and
  origin). Saving it as `web/models/mrt2_small/tuning.json` applies it for
  every browser. The demo looks in that order (`findTuning`; demo selector
  "Tuning", or `?tuning=auto|stored|file|none`) and shows which one it used.
- Matvec shape keys include the weight kind (`1024x4096:q8:res`), so a
  tuning calibrated on one variant leaves the others' matvecs at the
  defaults. Codec tiles are keyed by layer and apply to both codec bundles
  (calibrated on one of them). A codec tile that does not fit this device's
  limits is ignored with a console warning (default tile used); a
  Depthformer launch shape outside 64/128/256 threads fails the load.
- Every tuning computes the same function up to float32 summation order.

## Portability: device limits and GPU errors

`createGpu()` (default `limits: 'max'`, unchanged) raises a list of limits
to the adapter maximum. That is convenient for kernel work but hides
portability bugs, because SwiftShader's maxima (e.g. 1 GiB storage
bindings, 10 storage buffers per stage) exceed the WebGPU defaults. So:

- `createGpu({limits: 'minimal'})` creates the device with the WebGPU
  defaults plus only `ENGINE_REQUIRED_LIMITS` (`src/gpu/device.ts`), which
  is **empty**: every buffer, binding and shader of the engine fits the
  defaults (largest storage binding: the codec quantizer table, 64 MiB f32
  of the 128 MiB default; at most 8 storage buffers per kernel, the fused
  matvec uses exactly 8; at most 256 invocations and 16 KiB of workgroup
  memory per kernel with the default launch shapes and tiles; grids fold
  above 65535 workgroups). `EngineHost` (so the demo), and the model
  benchmark create their device this way.
- `test/engine/limits.test.ts` checks that such a device really has the
  default limits, then loads and runs q8, f16 and f32 (fused) and f16
  (reference) on it, compares the frames with the golden vectors, checks
  that a codec tile needing more workgroup memory is rejected at load
  (default tile used), and requires zero validation / out-of-memory /
  internal errors.
- Load-time failure, not first-dispatch failure: `MagentaEngine.load` runs
  inside GPU error scopes and throws with the device description if
  anything was rejected; `PipelineCache` refuses a kernel that binds more
  storage buffers than the device allows, naming it; dispatch grids are
  checked against `maxComputeWorkgroupsPerDimension` when built.
- Loud errors at run time: `watchGpuErrors(gpu, onError)` reports every
  uncaptured error and device loss. The engine installs it
  (`onGpuError`, `engine.gpuErrors`); after an error `nextFrame()` rejects
  instead of returning audio from skipped command buffers. `EngineHost`
  forwards errors to the client, the demo shows them in a red banner and
  stops, and the benchmark shows them and lists them in its JSON.

## Engine API

```ts
import {createGpu, MagentaEngine, EngineClient, AudioPlayer, findTuning} from './dist/mrt-web.js';

// Direct use (main thread or your own Worker):
const gpu = await createGpu({limits: 'minimal'});
const engine = await MagentaEngine.load(gpu, {
  variant: 'q8',                  // 'f16' (default) | 'q8' | 'f32'; bundles under modelBaseUrl ('/models/mrt2_small')
  pipeline: 'fused',              // Depthformer plan: 'fused' (default) | 'reference' (f16/f32 only)
  tuning,                         // EngineTuning (optional), e.g. (await findTuning()).tuning
  cache: true,                    // Cache API for the shards (default)
  onProgress: (p) => {},          // {phase, loadedBytes, totalBytes, cachedBytes} over both bundles
  onGpuError: (e) => {},          // {kind: 'validation'|'out-of-memory'|'internal'|'lost', message}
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
engine.info;                      // variant, pipeline, dispatchesPerFrame, bytes per frame, tuned, limitsMode, ...
engine.gpuErrors;                 // {count, first}
await checkParity(engine, '/testdata/e2e_short_q8');   // vs the NumPy golden (benchmark uses it)
await engine.destroy();

// Worker + playback (what the demo does):
const client = EngineClient.create();             // {worker: false} to run on this thread; {limits} (default 'minimal')
const ready = await client.load({variant: 'q8', tuning}, onProgress);
const player = await AudioPlayer.create();        // after a user gesture
player.setGain(ready.info.outputGain);
client.attachPlayer(player);
client.onStatus = (s) => {};                       // engine metrics, lead, GPU timing, last tokens, cond ids
client.onError = (m) => {};                        // engine and GPU errors (validation, device lost)
player.onStats = (s) => {};                        // state, bufferedSamples, underruns, starvedSamples, peak
client.setStyle(tokens12); client.noteOn(60);      // same control methods, fire-and-forget
client.start(6); await player.start();             // target lead 6 frames
client.stop(); player.stop();
```

The defaults match the Python system: temperature 1.3, top-k 40, CFG 3.0 for
style, 1.0 for notes and 1.0 for drums, and all conditioning masked until set.
Styles are precomputed token lists. `demo/styles.json` has 32 text prompts
encoded by `tools/make_styles.py` with MusicCoCa.

## Parity on real hardware (graded)

The test suite demands identical free-running tokens and at least 90 dB of
audio SNR against the NumPy golden. That is right for SwiftShader but can
fail on a real GPU although the engine is fine: one sampled token flips when
the two best scores are within the driver's float32 round-off (WGSL `log` and
`exp` precision is implementation-defined), and every later frame then
differs; and a compiler that contracts or reassociates float operations can
undo the compensated iSTFT summation (about 90 dB instead of about 120 dB).
So `checkParity(engine, goldenUrl)` (`src/engine/parity.ts`), which the
benchmark runs before and after applying a tuning, makes two runs and grades
the result:

| grade | meaning | criterion |
|---|---|---|
| `exact` | what SwiftShader achieves | free-running: identical tokens, SNR >= 90 dB, frame 0 silent (the test suite's check) |
| `within-tolerance` | driver arithmetic differs, engine right | teacher-forced (golden tokens forced, so a flip cannot cascade): SNR >= 60 dB, logits max diff <= 0.05, every CPU replica of a draw from this GPU's logits equals the golden token or differs only at a near tie (score gap <= 1e-3) |
| `distribution-level` | same distribution, draws differ | teacher-forced SNR >= 60 dB, mean KL per level <= 1e-3, golden token in this GPU's top-k for >= 99% of draws |
| `failed` | wrong | anything else |

The thresholds are choices, not measurements: 60 dB is far below what
float32 round-off gives (about 120 dB here, about 90 dB with plain f32
accumulation) and far above an actual bug; 1e-3 KL is below the q8 weights'
own cost against float32 (1.4e-3). The JSON carries the raw numbers (SNRs,
max diffs, KL per level, draw counts) so the grade can be re-judged. On
SwiftShader the check must grade `exact`, and the teacher-forced logits must
match the golden to float32 round-off (`test/engine/parity.test.ts`). It
needs the short golden vectors with logits (`e2e_make_testdata.py --kinds
short`, from this version on).

## Verification status (all on SwiftShader)

- `test/engine/engine.test.ts`: the engine runs free (the GPU sampler picks
  the tokens) against `tools/e2e_make_testdata.py`, which chains
  `depthformer_golden.step` and `codec_golden.step`. Default suite: f16
  (against an f16 golden), f32 and q8 (q8 Depthformer + f16 codec, against
  the NumPy q8 reference, which dequantizes exactly), 5 frames each with a
  conditioning and sampling change at frame 3. Tokens must be identical, the
  audio SNR at least 90 dB, frame 0 exact silence; one submit, one compute
  pass and one readback map per frame, no GPU object creation. f16 also
  checks `reset()`. Measured here: tokens identical, audio SNR 120.8 dB (f16), 120.2 dB (f32),
  120.6 dB (q8) over frames 1-4, per frame 117.9-122.9 dB. `--slow`: 48 frames per
  variant, past the 41-frame attention horizon, three conditioning changes.
- `test/engine/limits.test.ts`: the minimal-limits run above.
- `test/engine/parity.test.ts`: `checkParity` grades q8 `exact` and its
  teacher-forced logits and audio match the golden.
- `test/engine/ring.test.ts` (CPU only): ring continuity across the counter
  wrap, late-applied flush, stale MessagePort reports.
- `test/bundle/bundle.test.ts`: also a failing Cache API (rejected `put`,
  failing `caches.open`) degrading to an uncached load.
- `test/depthformer/`, `test/codec/`, `test/kernels/`: per-model and
  per-kernel goldens (see those files).
- `npm run demo:check` drives the demo headless: samples reach the worklet
  and are not silent after frame 0, a style change and a key press reach the
  conditioning, metrics are shown, underruns are counted, the tuning was
  resolved and the device was created with minimal limits.
- `npm run bench:model` runs the benchmark page headless (tiny settings).

## Limitations and unverified things

- **No real-GPU measurement exists.** Speed, real-time factor, the fused vs
  reference choice and every default tile / launch shape are unverified on
  real hardware; the defaults are reasoned, not measured.
- **Tested only in Chromium on SwiftShader.** Safari and Firefox (other WGSL
  compilers) are untested; so is the minimal-limits device on any adapter
  other than SwiftShader (the limits are the WebGPU defaults, which every
  conforming adapter must offer, but driver-specific validation is
  untested). Parity on a real GPU is checked by the benchmark,
  not by the test suite. The compensated iSTFT summation relies on the shader
  compiler not reassociating float additions; if a driver does (fast-math),
  accuracy falls back towards plain f32 and the parity SNR would show it.
- **No MusicCoCa in the browser.** Styles are precomputed RVQ tokens of text
  prompts. Arbitrary text or audio prompts need `tools/make_styles.py`, which
  runs the TFLite text encoder in Python.
- Only `mrt2_small`. The audio-to-audio (A2A) models are not supported.
- Sampling uses the web hash RNG from the golden spec, not JAX's threefry,
  so a given seed does not reproduce a JAX run token for token. The sampling
  distribution is the same. On another GPU a draw can differ from the golden
  when the two best scores are within float32 round-off; `checkParity`
  grades that (see "Parity on real hardware").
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
const gpu2 = await createGpu({limits: 'minimal'});  // WebGPU defaults + ENGINE_REQUIRED_LIMITS (what apps use)
gpu.features.shaderF16 / .timestampQuery / .subgroups   // detected optional features
gpu.limits.maxStorageBufferBindingSize      // etc.
console.log(describeGpu(gpu));
const w = watchGpuErrors(gpu, (e) => ...);  // uncaptured errors + device loss, loudly
await withGpuErrorScope(gpu, 'build X', async () => ...);   // throws if X raised a GPU error
```

In tests use the shared `t.gpu` instead (created with `'max'`; the
minimal-limits test makes its own device).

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

- **At most 8 storage buffers per kernel** (the WebGPU default per stage;
  `PipelineCache` rejects a kernel that binds more than the device allows,
  by name). Kernels with optional inputs bind small dummy buffers. Every
  limit the engine relies on is the WebGPU default; see "Portability"
  above and `test/engine/limits.test.ts`.
- **Weights**: arenas of up to 256 MiB, tensors 256-B aligned, one binding
  per tensor view (binding size = tensor size), so nothing depends on
  `maxStorageBufferBindingSize` beyond the largest single tensor (codec
  quantizer embedding [64, 1024, 256], 67 MB f32; decoder embedding
  [12294, 1024], 50 MB f32), which fits the 128 MiB WebGPU default. A tensor
  larger than the arena size gets an arena of its own. Arenas must fit
  `maxBufferSize` (>= 256 MiB on all WebGPU devices).
- **Workgroup sizes** (all <= 256 invocations, <= 16 KiB workgroup memory
  with default shapes; codec tiles are validated against `gpu.limits`):
  fused Depthformer matvec 64/128/256 (tunable), matvec 256 threads (oi: 256/TPR rows per workgroup, TPR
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
- Production computes in bf16; this port computes the float32 model
  (weights optionally f16 or q8). Against bf16 the difference is not small
  round-off: an independent check found KL about 9e-4 per level (max 2.3e-3)
  and 94.8% argmax agreement (see "Port vs production"). The goldens here
  are float32 NumPy (the Depthformer golden is checked against float32 JAX
  by `depthformer_make_testdata.py`).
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
