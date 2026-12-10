# mrt-web: WebGPU inference runtime for Magenta RealTime

Hand-written WGSL compute kernels and a small runtime for running
`mrt2_small` (Depthformer token generator + SpectroStream decoder) in the
browser, one streaming step per 40 ms audio frame. No ML framework: every
dispatch, buffer and readback is explicit.

This directory contains the **foundation** (runtime, bundle loader, kernel
library, test harness, benchmarks). Model wiring goes in
`src/depthformer/` and `src/codec/` (see [Conventions](#conventions)).

## Quick start

```sh
cd web
npm install          # esbuild, typescript, @webgpu/types (no other deps)
npm run typecheck    # tsc --noEmit, strict
npm run build        # dist/mrt-web.js, dist/test/tests.js, dist/bench/bench.js
npm test             # all tests in headless Chromium on real WebGPU
npm test -- matvec   # filter (substring or /regex/ on "file test-name")
npm test -- --slow   # include tests marked slow
npm test -- --verbose  # also print t.log() output and browser console
npm run bench        # micro-benchmarks (headless); -- --quick, -- --only=matvec
npm run dev          # watch + serve on http://localhost:8080
                     #   /test/index.html   tests in your browser (?grep=..&slow=1)
                     #   /bench/index.html  benchmarks in your browser
```

Requirements: Node 22. Tests and the bench use the globally installed
Playwright + Chromium (`require('playwright')`), launched with
`--enable-unsafe-webgpu`; nothing is downloaded. In a container without a GPU
Chromium uses the SwiftShader software adapter: everything is testable but
timings are CPU-emulation timings (relative signal only). The test output's
first line shows which adapter ran, e.g.

```
WebGPU adapter: google / swiftshader / ? [software/fallback adapter]; maxBufferSize=1024 MiB, ...; features=[timestampQuery, subgroups]
```

`web/` is served at the server root, so `models/` and `testdata/` are at
`/models/<name>/` and `/testdata/<name>/`.

## Layout

```
src/gpu/        runtime core
  device.ts       createGpu(): adapter/device, max limits, feature flags
  shaders.ts      PipelineCache (async compile, numbered-source errors)
  buffers.ts      Tensor views, createTensor, writeTensor, BufferRegistry, bindView
  params.ts       ParamStruct / ParamBlock: typed uniform structs
  plan.ts         Dispatch, Plan (pre-recorded step), makeDispatch, grid1d
  readback.ts     ReadbackRing / ReadbackSlot: non-blocking staging ring
  runner.ts       StepRunner: one submit + one readback per step, pipelined
  timing.ts       GpuProfiler: per-segment timestamp-query (or wall) timing
src/bundle/     bundle.ts (manifest/shards loader, caching, GPU upload), f16.ts
src/kernels/    WGSL kernels, one file per family, each with a TS builder
src/testing/    test framework, expectClose, CPU references (ref.ts), page harness
test/           *.test.ts (gpu/, kernels/, bundle/, demo/, probes/), fixtures/
bench/          micro-benchmark page
scripts/        build / test / bench / dev / static server / fixtures (Node)
tools/          Python exporters + bundle.py (owned by the model engineers)
models/ testdata/   exported bundles (gitignored)
```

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
const b = await openBundle('/models/mrt2_small_depthformer', {cache: true});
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
| `sample`, `argmax`, `createSamplingParams` | sample.ts | over logits[start, start+count): soft cap, CFG (`l + s*(l-uncond)`), temperature, exact top-k, Gumbel-max sampling with counter-based PCG hash RNG; writes token id (+`outAdd`) to a token buffer on the GPU. |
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
- **RNG**: `rand_uniform(seed, a, b, i)` = nested PCG hash (WGSL_RNG in
  common.ts; CPU twin `randUniformRef` in testing/ref.ts). It is *not* JAX's
  threefry, so sampled sequences will not match JAX bit-for-bit; test the
  sampler against `sampleRef`, and test the model with `argmax`/fixed tokens.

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
  `src/gpu/`). Tests in `test/depthformer/`, `test/codec/`.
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
