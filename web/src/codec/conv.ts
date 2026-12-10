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
 * Streaming 2-D convolution kernel for the SpectroStream decoder: one kernel
 * for the causal Conv2D (stride 1), the causal Conv2DTranspose (any stride)
 * and the 1x1 shortcut convs, with the conv history kept in-place in ring
 * buffers on the GPU (no copies, no zero-stuffing).
 *
 * Semantics (web/tools/codec_golden.py is the spec). Activations are
 * [G, T, F, C] per step; weights [kt, kf, Cin, Cout] (HWIO, unflipped),
 * weights shared by the G groups. For output (g, o_t, o_f, co), o_t < st*T,
 * o_f < sf*F:
 *
 *   y = bias[co] + sum over taps (jt, jf) and ci of act(x[g, i_t, i_f, ci]) * w[jt, jf, ci, co]
 *     i_t = (o_t + jt - (kt-1)) / st   (tap used only if divisible; i_t >= -H)
 *     i_f = (o_f + jf - pf) / sf       (tap used only if divisible, 0 <= i_f < F)
 *   (+ residual[g, o_t / ut, o_f / uf, co] if given: the nearest-upsampled
 *    shortcut of an upsampling residual block, fused into the epilogue).
 *
 * This is the gather form of a correlation of the zero-stuffed input with the
 * unflipped kernel. With stride (1, 1) it is exactly the causal stride-1
 * Conv2D (pf = (kf-1)/2); with stride (st, sf) it is sequence_layers'
 * Conv2DTranspose (time 'causal', freq 'same' with left pad pf). Negative
 * i_t index the previous steps' input frames: the "carry" of the scatter
 * formulation is replaced by H = floor((kt-1)/st) frames of input history
 * (spec: "Either realisation is fine; only the outputs are specified").
 *
 * Phase decomposition: outputs are split into st*sf phases (o_t mod st,
 * o_f mod sf). Each workgroup handles one phase, so its tap set is uniform
 * and only real taps are visited: MACs = the scatter count in meta.ops.
 *
 * Ring buffers. Every activation tensor is a `RingView`: [G][R slots][F][C]
 * f32 holding T new frames per step. Frame t of step s lives in slot
 * (s*T + t) mod R, where s is the codec step counter (read on the GPU). A
 * reader that needs H history frames uses a ring with R >= H + T: the
 * previous steps' frames are still in the other slots. Plain (non-ring)
 * tensors are rings with R = T. The writer of a ring is the layer that
 * produces it; nothing is ever copied to update the state.
 *
 * Work decomposition (implicit GEMM: M = positions of one phase =
 * G*T*F, N = Cout, K = taps*Cin): a workgroup of 64 threads computes a tile of
 * TM positions x TN output channels; each thread PM positions x PN channels.
 * The K loop stages KC input channels of one tap for the TM positions
 * (ELU applied once, at the load) and the matching KC x TN weights in
 * workgroup memory. Weights are read once per (M tile); inputs once per
 * (N tile, tap). When there are too few tiles to fill a GPU (the early,
 * weight-bandwidth-bound layers), K (the Cin range) is split over `splitK`
 * workgroups which write partial sums to a scratch buffer, and a second
 * dispatch (`reduce`) adds them up with the epilogue (bias, residual, write).
 */

import type {Gpu} from '../gpu/device.js';
import {bindView, numel, type Tensor} from '../gpu/buffers.js';
import {ParamStruct} from '../gpu/params.js';
import {grid1d, type Dispatch} from '../gpu/plan.js';
import {buildDispatch, check, checkDtype, checkNoAlias, dummyTensor, wgslLoader, type Counter} from '../kernels/common.js';

/** A streamed activation tensor: [groups][slots][freq][channels] f32. */
export interface RingView {
  readonly t: Tensor;
  readonly groups: number;
  /** Ring capacity in frames (R). R = frames for a plain tensor. */
  readonly slots: number;
  /** New frames written per step (T). */
  readonly frames: number;
  readonly freq: number;
  readonly channels: number;
}

export function ringElements(r: Omit<RingView, 't'>): number {
  return r.groups * r.slots * r.freq * r.channels;
}

/** Slot of frame `t` (may be negative: history) of step `step` in a ring. */
export function ringSlot(r: Pick<RingView, 'slots' | 'frames'>, step: number, t: number): number {
  const R = r.slots;
  return ((((step % R) * r.frames) % R) + R + (t % R)) % R;
}

export interface TileConfig {
  /** Threads along output channels / along positions (tx * ty = 64). */
  tx: number;
  ty: number;
  /** Positions x channels per thread. */
  pm: number;
  pn: 1 | 2 | 4;
  /** Input channels staged per K step (multiple of 4). */
  kc: number;
}

export interface StreamConvArgs {
  label: string;
  /** Input ring; must hold H = floor((kt-1)/st) frames of history. */
  x: RingView;
  /** Apply ELU to the input (at load time). */
  elu: boolean;
  /** [kt, kf, Cin, Cout], f32 or f16. */
  weight: Tensor;
  /** [Cout], f32 or f16. */
  bias: Tensor;
  /** (st, sf); (1, 1) for a plain conv. */
  stride: readonly [number, number];
  /** Frequency left pad pf ((kf-1)/2 for a 'same' stride-1 conv). */
  padF: number;
  /** Output ring. Its groups*channels = x.groups*Cout (channel split:
   * output channel co of group g goes to group g*(Cout/C') + co / C'). */
  y: RingView;
  /** Fused nearest-upsampled residual add (shape [G, T_y/ut, F_y/uf, Cout]). */
  residual?: {src: RingView; upsample: readonly [number, number]};
  /** Step counter (u32), advanced once per step by the plan. */
  counter: Counter;
  /** Split of Cin over workgroups (default: automatic). Needs `scratch`. */
  splitK?: number;
  /** Scratch for split-K partial sums (f32, >= splitK * G*To*Fo*Cout). */
  scratch?: Tensor;
  /** Workgroup count to aim for when choosing splitK (default 256). */
  targetWorkgroups?: number;
  tile?: TileConfig;
}

export interface StreamConvBuilt {
  /** 1 dispatch, or 2 (partials + reduce) with split-K. */
  dispatches: Dispatch[];
  splitK: number;
  tile: TileConfig;
  /** Multiply-accumulates per step (real taps only). */
  macs: number;
  /** Scratch elements needed for this split. */
  scratchElements: number;
}

const ConvParams = new ParamStruct('Params', {
  g: 'u32',
  tin: 'u32',
  fin: 'u32',
  cin: 'u32',
  rx: 'u32',
  x_off: 'u32',
  kt: 'u32',
  kf: 'u32',
  st: 'u32',
  sf: 'u32',
  pf: 'u32',
  cout: 'u32',
  csplit: 'u32',
  ry: 'u32',
  y_off: 'u32',
  w_off: 'u32',
  b_off: 'u32',
  r_off: 'u32',
  rr: 'u32',
  r_frames: 'u32',
  r_freq: 'u32',
  ru_t: 'u32',
  ru_f: 'u32',
  ctr: 'u32',
  kspl: 'u32',
  nsplit: 'u32',
  mtot: 'u32',
  tout: 'u32',
  fout: 'u32',
  p_off: 'u32',
});

/** Default tile for a given Cout (see file comment). */
export function defaultTile(cout: number): TileConfig {
  const pn: 1 | 2 | 4 = cout % 4 === 0 ? 4 : cout % 2 === 0 ? 2 : 1;
  let tx = 16;
  while (tx > 1 && (cout / pn) % tx !== 0) tx >>= 1;
  const ty = 64 / tx;
  const pm = ty >= 16 ? 1 : 4;
  return {tx, ty, pm, pn, kc: 16};
}

function pow2Floor(n: number): number {
  let p = 1;
  while (p * 2 <= n) p *= 2;
  return p;
}

/** Shape bookkeeping shared by the builder and the tests. */
export function streamConvGeometry(a: Pick<StreamConvArgs, 'x' | 'weight' | 'stride'>) {
  const [kt, kf, cin, cout] = a.weight.shape;
  const [st, sf] = a.stride;
  return {
    kt, kf, cin, cout, st, sf,
    hist: Math.floor((kt - 1) / st),
    tout: st * a.x.frames,
    fout: sf * a.x.freq,
    phases: st * sf,
    positionsPerPhase: a.x.groups * a.x.frames * a.x.freq,
  };
}

/**
 * MACs the kernel executes per step: every real tap of every phase
 * (zero-padding taps at the frequency edges included, as in meta.ops).
 */
export function streamConvMacs(a: Pick<StreamConvArgs, 'x' | 'weight' | 'stride' | 'padF'>): number {
  const g = streamConvGeometry(a);
  let taps = 0;
  for (let rt = 0; rt < g.st; rt++) {
    for (let rf = 0; rf < g.sf; rf++) {
      for (let jt = 0; jt < g.kt; jt++) {
        if ((rt + jt - (g.kt - 1)) % g.st !== 0) continue;
        for (let jf = 0; jf < g.kf; jf++) if ((rf + jf - a.padF) % g.sf === 0) taps++;
      }
    }
  }
  return taps * g.positionsPerPhase * g.cin * g.cout;
}

/**
 * Split-K heuristic: if the output tiles alone give fewer than
 * `targetWorkgroups` (default 256) workgroups, split Cin (power of 2) while
 * keeping >= 4 K steps per tap and split.
 */
export function chooseSplitK(
  a: Pick<StreamConvArgs, 'x' | 'weight' | 'stride' | 'targetWorkgroups' | 'tile'>,
  tile: TileConfig = a.tile ?? defaultTile(a.weight.shape[3]),
  allowed = true,
): number {
  const geo = streamConvGeometry(a);
  const baseWg = Math.ceil(geo.positionsPerPhase / (tile.ty * tile.pm)) * Math.ceil(geo.cout / (tile.tx * tile.pn)) * geo.phases;
  const target = a.targetWorkgroups ?? 256;
  if (!allowed || baseWg >= target) return 1;
  let S = pow2Floor(Math.ceil(target / baseWg));
  while (S > 1 && (geo.cin % S !== 0 || geo.cin / S < 4 * tile.kc)) S >>= 1;
  return S;
}

/** Scratch elements a split-K build needs. */
export function splitKScratch(a: Pick<StreamConvArgs, 'x' | 'weight' | 'stride'>, splitK: number): number {
  const geo = streamConvGeometry(a);
  return splitK > 1 ? splitK * a.x.groups * geo.tout * geo.fout * geo.cout : 0;
}

export async function streamConv(gpu: Gpu, a: StreamConvArgs): Promise<StreamConvBuilt> {
  const op = `streamConv(${a.label})`;
  check(a.weight.shape.length === 4, op, 'weight must be [kt, kf, Cin, Cout]');
  const geo = streamConvGeometry(a);
  const {kt, kf, cin, cout, st, sf, hist, tout, fout} = geo;
  const G = a.x.groups;
  checkDtype(a.weight, ['f32', 'f16'], op, 'weight');
  checkDtype(a.bias, ['f32', 'f16'], op, 'bias');
  checkDtype(a.x.t, ['f32'], op, 'x');
  checkDtype(a.y.t, ['f32'], op, 'y');
  check(numel(a.bias.shape) === cout, op, `bias must have ${cout} elements`);
  check(a.x.channels === cin, op, `x channels ${a.x.channels} != Cin ${cin}`);
  check(a.x.slots >= hist + a.x.frames, op, `x ring needs >= ${hist + a.x.frames} slots (history ${hist}), has ${a.x.slots}`);
  check(numel(a.x.t.shape) >= ringElements(a.x), op, 'x tensor smaller than its ring');
  check(cin % 4 === 0, op, 'Cin must be a multiple of 4');
  check(a.padF >= 0 && a.padF < kf + sf, op, 'bad padF');
  const csplit = a.y.channels;
  check(cout % csplit === 0 && a.y.groups === G * (cout / csplit), op,
    `y groups*channels (${a.y.groups}x${a.y.channels}) != G*Cout (${G}x${cout})`);
  check(a.y.frames === tout && a.y.freq === fout, op, `y must be ${tout} frames x ${fout} bins per step`);
  check(a.y.slots >= tout, op, 'y ring too small');
  check(numel(a.y.t.shape) >= ringElements(a.y), op, 'y tensor smaller than its ring');
  const xb = bindView(gpu, a.x.t);
  check(xb.elemOffset % 4 === 0, op, 'x view must be 16-byte aligned');
  if (a.residual) {
    const r = a.residual;
    checkDtype(r.src.t, ['f32'], op, 'residual');
    check(r.src.channels === cout && r.src.groups === G, op, 'residual must be [G, *, *, Cout]');
    check(tout % r.upsample[0] === 0 && fout % r.upsample[1] === 0, op, 'residual upsample must divide output size');
    check(r.src.frames === tout / r.upsample[0] && r.src.freq === fout / r.upsample[1], op, 'residual size mismatch');
    check(a.residual.src.t.buffer !== a.y.t.buffer, op, 'residual and y must be different buffers');
  }
  checkNoAlias(op, [a.y.t], [a.x.t, a.weight, a.bias]);

  const tile = a.tile ?? defaultTile(cout);
  const TN = tile.tx * tile.pn;
  const TM = tile.ty * tile.pm;
  check(tile.tx * tile.ty === 64, op, 'tile must have 64 threads');
  check(cout % TN === 0, op, `Cout ${cout} not a multiple of tile N ${TN}`);
  check(tile.kc % 4 === 0 && cin % tile.kc === 0, op, `Cin ${cin} not a multiple of KC ${tile.kc}`);
  const M = geo.positionsPerPhase;
  const S = a.splitK ?? chooseSplitK(a, tile, !!a.scratch);
  check(S >= 1 && cin % S === 0 && (cin / S) % tile.kc === 0, op, `bad splitK ${S}`);
  const outElems = G * tout * fout * cout;
  if (S > 1) {
    check(!!a.scratch, op, 'splitK > 1 needs a scratch tensor');
    checkDtype(a.scratch!, ['f32'], op, 'scratch');
    check(numel(a.scratch!.shape) >= S * outElems, op, `scratch needs ${S * outElems} elements`);
    checkNoAlias(op, [a.scratch!], [a.x.t, a.weight, a.bias, ...(a.residual ? [a.residual.src.t] : [])]);
  }
  check(ringElements(a.x) < 2 ** 31 && S * outElems < 2 ** 31, op, 'tensor too large for u32 indexing');

  const wb = bindView(gpu, a.weight);
  const bb = bindView(gpu, a.bias);
  const rsrc = a.residual?.src.t ?? dummyTensor(gpu);
  const rb = bindView(gpu, rsrc);
  const cb = bindView(gpu, a.counter.state);
  const yT = S > 1 ? a.scratch! : a.y.t;
  const yb = bindView(gpu, yT);
  const pvals = {
    g: G,
    tin: a.x.frames,
    fin: a.x.freq,
    cin,
    rx: a.x.slots,
    x_off: xb.elemOffset,
    kt, kf, st, sf,
    pf: a.padF,
    cout,
    csplit,
    ry: a.y.slots,
    y_off: S > 1 ? 0 : yb.elemOffset,
    w_off: wb.elemOffset,
    b_off: bb.elemOffset,
    r_off: rb.elemOffset,
    rr: a.residual?.src.slots ?? 1,
    r_frames: a.residual?.src.frames ?? 1,
    r_freq: a.residual?.src.freq ?? 1,
    ru_t: a.residual?.upsample[0] ?? 1,
    ru_f: a.residual?.upsample[1] ?? 1,
    ctr: cb.elemOffset + a.counter.index,
    kspl: cin / S,
    nsplit: S,
    mtot: M,
    tout,
    fout,
    p_off: S > 1 ? yb.elemOffset : 0,
  };
  const params = ConvParams.createBuffer(gpu, pvals, `${a.label}.params`);
  const code = convCode({
    tile,
    wdtype: a.weight.dtype as 'f32' | 'f16',
    bdtype: a.bias.dtype as 'f32' | 'f16',
    elu: a.elu,
    residual: !!a.residual,
    partial: S > 1,
    wvec: wb.elemOffset % 4 === 0 && cout % 4 === 0 && tile.pn === 4,
  });
  const dispatches: Dispatch[] = [];
  dispatches.push(
    await buildDispatch(gpu, {
      label: a.label,
      code,
      bindings: ['uniform', 'read', 'read', 'read', 'read', 'read', 'rw'],
      resources: [params, xb.resource, wb.resource, bb.resource, rb.resource, cb.resource, yb.resource],
      workgroups: [cout / TN, Math.ceil(M / TM), geo.phases * S],
    }),
  );
  if (S > 1) {
    const yb2 = bindView(gpu, a.y.t);
    const params2 = ConvParams.createBuffer(gpu, {...pvals, y_off: yb2.elemOffset}, `${a.label}.reduce.params`);
    dispatches.push(
      await buildDispatch(gpu, {
        label: `${a.label}/reduce`,
        code: reduceCode({bdtype: a.bias.dtype as 'f32' | 'f16', residual: !!a.residual}),
        bindings: ['uniform', 'read', 'read', 'read', 'read', 'rw'],
        resources: [params2, yb.resource, bb.resource, rb.resource, cb.resource, yb2.resource],
        workgroups: grid1d(gpu, Math.ceil(outElems / 256)),
      }),
    );
  }
  return {dispatches, splitK: S, tile, macs: streamConvMacs(a), scratchElements: S > 1 ? S * outElems : 0};
}

/** WGSL helpers shared by the conv and reduce kernels. */
const WGSL_RING = /* wgsl */ `
// Slot base of the current step in a ring with R slots, T frames per step.
fn ring_base(s: u32, R: u32, T: u32) -> u32 { return ((s % R) * T) % R; }
`;

const WGSL_EPILOGUE = /* wgsl */ `
fn out_value(acc: f32, g: u32, ot: u32, fo: u32, co: u32, s: u32) -> f32 {
  var v = acc + ld_Bias(p.b_off + co);
#if RESIDUAL
  let rslot = (ring_base(s, p.rr, p.r_frames) + ot / p.ru_t) % p.rr;
  v += Res[p.r_off + ((g * p.rr + rslot) * p.r_freq + fo / p.ru_f) * p.cout + co];
#endif
  return v;
}
fn y_index(g: u32, ot: u32, fo: u32, co: u32, s: u32) -> u32 {
  let gy = g * (p.cout / p.csplit) + co / p.csplit;
  let slot = (ring_base(s, p.ry, p.tout) + ot) % p.ry;
  return p.y_off + ((gy * p.ry + slot) * p.fout + fo) * p.csplit + co % p.csplit;
}
`;

/** Minimal preprocessor: `#if NAME` / `#else` / `#endif` on their own lines. */
function pp(src: string, defs: Record<string, boolean>): string {
  const out: string[] = [];
  const stack: boolean[] = [];
  for (const line of src.split('\n')) {
    const m = /^\s*#(if|else|endif)\s*(\w*)/.exec(line);
    if (m) {
      if (m[1] === 'if') stack.push(!!defs[m[2]]);
      else if (m[1] === 'else') stack[stack.length - 1] = !stack[stack.length - 1];
      else stack.pop();
      continue;
    }
    if (stack.every(Boolean)) out.push(line);
  }
  return out.join('\n');
}

interface ConvCodeOpts {
  tile: TileConfig;
  wdtype: 'f32' | 'f16';
  bdtype: 'f32' | 'f16';
  elu: boolean;
  residual: boolean;
  partial: boolean;
  wvec: boolean;
}

function convCode(o: ConvCodeOpts): string {
  const {tx, ty, pm, pn, kc} = o.tile;
  const TM = ty * pm;
  const NT = 64;
  const VT = pn === 4 ? 'vec4<f32>' : pn === 2 ? 'vec2<f32>' : 'f32';
  const XV = (TM * kc) / 4; // vec4 loads of the X tile
  const XL = Math.ceil(XV / NT);
  const WV = kc * tx; // VT loads of the W tile
  const WL = Math.ceil(WV / NT);
  const lanes = ['x', 'y', 'z', 'w'];
  const wload = o.wvec
    ? 'ld4_W(wi)'
    : pn === 1
      ? 'ld_W(wi)'
      : `${VT}(${Array.from({length: pn}, (_, j) => `ld_W(wi + ${j}u)`).join(', ')})`;
  const accGet = (i: string, j: number) => (pn === 1 ? `acc[${i}]` : `acc[${i}].${lanes[j]}`);
  const src = `${ConvParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
${wgslLoader('W', 2, o.wdtype, o.wvec ? 4 : 1)}
${wgslLoader('Bias', 3, o.bdtype, 1)}
@group(0) @binding(4) var<storage, read> Res: array<f32>;
@group(0) @binding(5) var<storage, read> Ctr: array<u32>;
@group(0) @binding(6) var<storage, read_write> Y: array<f32>;
${WGSL_RING}
${WGSL_EPILOGUE}
const TX: u32 = ${tx}u;
const TM: u32 = ${TM}u;
const PM: u32 = ${pm}u;
const KC: u32 = ${kc}u;
const NT: u32 = ${NT}u;
var<workgroup> xs: array<f32, ${kc * TM}>;
var<workgroup> ws: array<${VT}, ${WV}>;

fn elu4(v: vec4<f32>) -> vec4<f32> {
  return select(exp(min(v, vec4<f32>(0.0))) - vec4<f32>(1.0), v, v > vec4<f32>(0.0));
}

@compute @workgroup_size(${NT})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n0 = wid.x * ${tx * pn}u;
  let m0 = wid.y * TM;
  let phase = wid.z / p.nsplit;
  let split = wid.z % p.nsplit;
  let rt = phase / p.sf;
  let rf = phase % p.sf;
  let s = Ctr[p.ctr];
  let xbase = ring_base(s, p.rx, p.tin) + p.rx;   // + rx keeps (xbase + i_t) >= 0
  let tx = lid % TX;
  let ty = lid / TX;

  // Positions this thread loads (fixed over the K loop).
  var lm_ok: array<bool, ${XL}>;
  var lm_g: array<u32, ${XL}>;
  var lm_t: array<i32, ${XL}>;
  var lm_f: array<i32, ${XL}>;
  for (var i = 0u; i < ${XL}u; i++) {
    let e = lid + i * NT;
    let m = m0 + e / (KC / 4u);
    lm_ok[i] = e < ${XV}u && m < p.mtot;
    let qf = m % p.fin;
    let r = m / p.fin;
    lm_f[i] = i32(qf);
    lm_t[i] = i32(r % p.tin);
    lm_g[i] = r / p.tin;
  }

  var acc: array<${VT}, ${pm}>;
  let c_begin = split * p.kspl;
  let c_end = c_begin + p.kspl;
  for (var jt = 0u; jt < p.kt; jt++) {
    let at = i32(rt + jt) - i32(p.kt - 1u);
    if (at % i32(p.st) != 0) { continue; }
    let dt = at / i32(p.st);
    for (var jf = 0u; jf < p.kf; jf++) {
      let af = i32(rf + jf) - i32(p.pf);
      if (af % i32(p.sf) != 0) { continue; }
      let df = af / i32(p.sf);
      let wtap = p.w_off + (jt * p.kf + jf) * p.cin * p.cout + n0;
      for (var c0 = c_begin; c0 < c_end; c0 += KC) {
        // ---- stage X tile [KC][TM] (ELU at load) ----
        for (var i = 0u; i < ${XL}u; i++) {
          let e = lid + i * NT;
          if (e < ${XV}u) {
            let ml = e / (KC / 4u);
            let kq = e % (KC / 4u);
            var v = vec4<f32>(0.0);
            let fi = lm_f[i] + df;
            if (lm_ok[i] && fi >= 0 && fi < i32(p.fin)) {
              let slot = u32(i32(xbase) + lm_t[i] + dt) % p.rx;
              let idx = p.x_off + ((lm_g[i] * p.rx + slot) * p.fin + u32(fi)) * p.cin + c0 + kq * 4u;
              v = X[idx >> 2u];
#if ELU
              v = elu4(v);
#endif
            }
            let kb = kq * 4u * TM + ml;
            xs[kb] = v.x;
            xs[kb + TM] = v.y;
            xs[kb + 2u * TM] = v.z;
            xs[kb + 3u * TM] = v.w;
          }
        }
        // ---- stage W tile [KC][TX] of ${VT} ----
        for (var i = 0u; i < ${WL}u; i++) {
          let e = lid + i * NT;
          if (e < ${WV}u) {
            let k = e / TX;
            let wi = wtap + (c0 + k) * p.cout + (e % TX) * ${pn}u;
            ws[e] = ${wload};
          }
        }
        workgroupBarrier();
        // Two-level summation (KC-term partial sums added to acc): keeps the
        // f32 round-off growth ~K/KC + KC instead of ~K for long K loops.
        var part: array<${VT}, ${pm}>;
        for (var i = 0u; i < PM; i++) { part[i] = ${VT}(0.0); }
        for (var k = 0u; k < KC; k++) {
          let w = ws[k * TX + tx];
          let xb = k * TM + ty * PM;
          for (var i = 0u; i < PM; i++) {
            part[i] = fma(${VT}(xs[xb + i]), w, part[i]);
          }
        }
        for (var i = 0u; i < PM; i++) { acc[i] += part[i]; }
        workgroupBarrier();
      }
    }
  }

  // ---- epilogue ----
  for (var i = 0u; i < PM; i++) {
    let m = m0 + ty * PM + i;
    if (m >= p.mtot) { continue; }
    let qf = m % p.fin;
    let r = m / p.fin;
    let qt = r % p.tin;
    let g = r / p.tin;
    let ot = qt * p.st + rt;
    let fo = qf * p.sf + rf;
${Array.from({length: pn}, (_, j) => `    {
      let co = n0 + tx * ${pn}u + ${j}u;
#if PARTIAL
      Y[p.p_off + (((split * p.g + g) * p.tout + ot) * p.fout + fo) * p.cout + co] = ${accGet('i', j)};
#else
      Y[y_index(g, ot, fo, co, s)] = out_value(${accGet('i', j)}, g, ot, fo, co, s);
#endif
    }`).join('\n')}
  }
}
`;
  return pp(src, {ELU: o.elu, RESIDUAL: o.residual, PARTIAL: o.partial});
}

function reduceCode(o: {bdtype: 'f32' | 'f16'; residual: boolean}): string {
  const src = `${ConvParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> P: array<f32>;
${wgslLoader('Bias', 2, o.bdtype, 1)}
@group(0) @binding(3) var<storage, read> Res: array<f32>;
@group(0) @binding(4) var<storage, read> Ctr: array<u32>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
${WGSL_RING}
${WGSL_EPILOGUE}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let idx = gid.x + gid.y * nwg.x * 256u;
  let n = p.g * p.tout * p.fout * p.cout;
  if (idx >= n) { return; }
  let co = idx % p.cout;
  var r = idx / p.cout;
  let fo = r % p.fout;
  r = r / p.fout;
  let ot = r % p.tout;
  let g = r / p.tout;
  var acc = 0.0;
  for (var k = 0u; k < p.nsplit; k++) { acc += P[p.p_off + k * n + idx]; }
  let s = Ctr[p.ctr];
  Y[y_index(g, ot, fo, co, s)] = out_value(acc, g, ot, fo, co, s);
}
`;
  return pp(src, {RESIDUAL: o.residual});
}
