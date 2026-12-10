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
 * generator for the causal Conv2D (stride 1), the causal Conv2DTranspose (any
 * stride), the 1x1 shortcut convs and the input layer's dense layers (1x1
 * convs on one position), with the conv history kept in place in ring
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
 *    shortcut of an upsampling residual block, fused into the epilogue;
 *    then ELU(y) instead of y if `eluOut`: for tensors whose only consumer
 *    applies ELU anyway, so that it is computed once per element).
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
 * and only real taps are visited: MACs = the scatter count in meta.ops. The
 * per-phase tap lists (dt, df, weight tap) are compile-time tables.
 *
 * Ring buffers. Every activation tensor is a `RingView`: [G][R slots][F][C]
 * f32 holding T new frames per step. Frame t of step s lives in slot
 * (s*T + t) mod R, where s is the codec step counter (read on the GPU). A
 * reader that needs H history frames uses a ring with R >= H + T: the
 * previous steps' frames are still in the other slots. Plain (non-ring)
 * tensors are rings with R = T. The writer of a ring is the layer that
 * produces it; nothing is ever copied to update the state.
 *
 * Work decomposition: implicit GEMM per phase, M = positions of the phase
 * (G*T*F, on the input grid), N = Cout, K = taps*Cin. Every shape constant is
 * baked into the WGSL (integer divisions by constants, unrollable loops); the
 * uniform only holds buffer offsets. A workgroup of tx*ty*tk threads computes
 * a tile of TM = ty*pm positions x TN = tx*pn channels; each thread pm
 * positions x pn channels (vec4 when pn = 4), and 1/tk of the K range (the
 * tk partial tiles are summed in workgroup memory at the end). Three
 * variants of the K loop (`TileConfig.mode`):
 *
 *  - 'tiled': per tap, stage kc input channels of the TM positions (ELU at
 *    load) and, if `wsmem`, the kc x TN weights in workgroup memory; two
 *    barriers per (tap, kc chunk). Each input element is loaded from global
 *    memory once per tap (6-9x per N tile). The phase-2 kernel.
 *  - 'halo': the tile is a rectangle of tmt frames x TM/tmt bins of one
 *    group; per kc-channel chunk, the input rectangle plus its time/frequency
 *    halo is staged once (ELU applied once) and serves every tap from
 *    workgroup memory: two barriers per chunk instead of per (tap, chunk),
 *    ~(tmt+H)(TMF+2)/(TM*taps) of the input loads. Weights are read from
 *    global memory (L1, shared by the ty threads of a column) or, with
 *    `wsmem`, staged for all taps of the chunk.
 *  - 'direct': no workgroup memory and no barriers (except the tk
 *    reduction): every thread reads its inputs and weights as vec4 straight
 *    from global memory (caches do the sharing). With pm = positions and
 *    tk K-slices this is a weight-streaming matvec for the early layers
 *    (5-10 positions), where each weight is read once per frame.
 *
 * Accumulation is two-level everywhere (a partial sum over one tap row or
 * chunk, added to the accumulator), then the tk slices, then the split-K
 * partials: summation blocks stay short for f32 accuracy on long K.
 *
 * Split-K: when there are too few tiles to fill a GPU, K (the Cin range) is
 * split over `splitK` workgroups which write partial sums to a scratch
 * buffer, and a second dispatch (`reduce`) adds them up with the epilogue.
 *
 * Every TileConfig field is a per-layer tuning parameter: the best values
 * depend on the device (see calibrate.ts). `convCandidates()` lists the
 * plausible ones for a layer, `defaultConvTile()` picks a reasoned default
 * and `convStats()` gives hardware-independent cost metrics.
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

export type ConvMode = 'tiled' | 'halo' | 'direct';

/**
 * Tile / schedule of one conv layer (JSON-serializable; see file comment).
 * Threads per workgroup = tx * ty * (tk ?? 1).
 */
export interface TileConfig {
  /** K-loop variant (default 'tiled'). */
  mode?: ConvMode;
  /** Threads along output channels (each `pn` channels). */
  tx: number;
  /** Threads along positions (each `pm` positions). */
  ty: number;
  /** Threads along K (partial tiles summed in workgroup memory). Default 1. */
  tk?: number;
  /** Positions x channels per thread. */
  pm: number;
  pn: 1 | 2 | 4;
  /** Input channels staged per chunk ('tiled', 'halo'; multiple of 4*tk). */
  kc: number;
  /** 'halo': frames per tile (divides the layer's frames per step). */
  tmt?: number;
  /** 'tiled' / 'halo': stage weights in workgroup memory (default: true for
   * 'tiled', false for 'halo'). */
  wsmem?: boolean;
  /** Split of Cin over workgroups (default: automatic). */
  splitK?: number;
}

export interface StreamConvArgs {
  label: string;
  /** Input ring; must hold H = floor((kt-1)/st) frames of history. */
  x: RingView;
  /** Apply ELU to the input (at load time). */
  elu: boolean;
  /** Store ELU(y) instead of y (after bias and residual). */
  eluOut?: boolean;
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
  /** Split of Cin over workgroups (overrides tile.splitK; default automatic). Needs `scratch`. */
  splitK?: number;
  /** Scratch for split-K partial sums (f32, >= splitK * G*To*Fo*Cout). */
  scratch?: Tensor;
  /** Parallelism to aim for when choosing splitK automatically, in units of
   * 64-thread workgroups (default 256). */
  targetWorkgroups?: number;
  /** Default: defaultConvTile(). */
  tile?: TileConfig;
}

export interface StreamConvBuilt {
  /** 1 dispatch, or 2 (partials + reduce) with split-K. */
  dispatches: Dispatch[];
  splitK: number;
  /** The normalized tile actually used (splitK included). */
  tile: TileConfig;
  /** Multiply-accumulates per step (real taps only). */
  macs: number;
  /** Scratch elements needed for this split. */
  scratchElements: number;
  stats: ConvStats;
}

// ---------------------------------------------------------------------------
// Geometry.
// ---------------------------------------------------------------------------

export interface Tap {
  /** Input frame offset (<= 0) and frequency offset on the input grid. */
  dt: number;
  df: number;
  /** Weight tap index jt * kf + jf. */
  w: number;
  /** Last tap of its time row in this phase (two-level summation point). */
  flush: boolean;
}

export interface ConvGeometry {
  G: number;
  tin: number;
  fin: number;
  kt: number;
  kf: number;
  cin: number;
  cout: number;
  st: number;
  sf: number;
  pf: number;
  /** Input history frames needed (floor((kt-1)/st)). */
  hist: number;
  tout: number;
  fout: number;
  phases: number;
  /** Positions per phase (G * T * F on the input grid). */
  positionsPerPhase: number;
  /** Per phase (rt * sf + rf), taps sorted by (jt, jf). */
  taps: Tap[][];
  dtMin: number;
  dfMin: number;
  dfMax: number;
}

type GeoArgs = {
  x: Pick<RingView, 'groups' | 'frames' | 'freq'>;
  weight: Pick<Tensor, 'shape'>;
  stride: readonly [number, number];
  padF?: number;
};

export function convGeometry(a: GeoArgs): ConvGeometry {
  const [kt, kf, cin, cout] = a.weight.shape;
  const [st, sf] = a.stride;
  const pf = a.padF ?? (kf - 1) >> 1;
  const taps: Tap[][] = [];
  let dtMin = 0;
  let dfMin = 0;
  let dfMax = 0;
  for (let rt = 0; rt < st; rt++) {
    for (let rf = 0; rf < sf; rf++) {
      const list: Tap[] = [];
      for (let jt = 0; jt < kt; jt++) {
        const at = rt + jt - (kt - 1);
        if (at % st !== 0) continue;
        for (let jf = 0; jf < kf; jf++) {
          const af = rf + jf - pf;
          if (af % sf !== 0) continue;
          const dt = at / st;
          const df = af / sf;
          dtMin = Math.min(dtMin, dt);
          dfMin = Math.min(dfMin, df);
          dfMax = Math.max(dfMax, df);
          list.push({dt, df, w: jt * kf + jf, flush: false});
        }
      }
      for (let i = 0; i < list.length; i++) {
        list[i].flush = i + 1 === list.length || Math.floor(list[i + 1].w / kf) !== Math.floor(list[i].w / kf);
      }
      taps.push(list);
    }
  }
  return {
    G: a.x.groups,
    tin: a.x.frames,
    fin: a.x.freq,
    kt, kf, cin, cout, st, sf, pf,
    hist: Math.floor((kt - 1) / st),
    tout: st * a.x.frames,
    fout: sf * a.x.freq,
    phases: st * sf,
    positionsPerPhase: a.x.groups * a.x.frames * a.x.freq,
    taps,
    dtMin: dtMin + 0,
    dfMin: dfMin + 0,
    dfMax: dfMax + 0,
  };
}

/** Shape bookkeeping shared by the builder and the tests (legacy name). */
export function streamConvGeometry(a: GeoArgs) {
  return convGeometry(a);
}

/**
 * MACs the kernel executes per step: every real tap of every phase
 * (zero-padding taps at the frequency edges included, as in meta.ops).
 */
export function streamConvMacs(a: GeoArgs): number {
  const g = convGeometry(a);
  const taps = g.taps.reduce((s, l) => s + l.length, 0);
  return taps * g.positionsPerPhase * g.cin * g.cout;
}

// ---------------------------------------------------------------------------
// Tiles: normalization, validation, defaults, candidates, cost model.
// ---------------------------------------------------------------------------

/** Workgroup-memory / thread limits a tile must fit. */
export interface ConvLimits {
  maxWorkgroupStorage: number;
  maxThreads: number;
}

/** The WebGPU defaults (what every device supports). */
export const DEFAULT_CONV_LIMITS: ConvLimits = {maxWorkgroupStorage: 16384, maxThreads: 256};

export function gpuConvLimits(gpu: Gpu): ConvLimits {
  return {
    maxWorkgroupStorage: gpu.limits.maxComputeWorkgroupStorageSize,
    maxThreads: Math.min(gpu.limits.maxComputeInvocationsPerWorkgroup, gpu.limits.maxComputeWorkgroupSizeX),
  };
}

/** Fills the optional fields (splitK excluded). */
export function normalizeTile(t: TileConfig, geo: ConvGeometry): Required<Omit<TileConfig, 'splitK'>> & {splitK?: number} {
  const mode = t.mode ?? 'tiled';
  return {
    mode,
    tx: t.tx,
    ty: t.ty,
    tk: t.tk ?? 1,
    pm: t.pm,
    pn: t.pn,
    kc: t.kc,
    tmt: mode === 'halo' ? (t.tmt ?? largestDivisorAtMost(geo.tin, 4)) : 1,
    wsmem: mode === 'direct' ? false : (t.wsmem ?? mode === 'tiled'),
    ...(t.splitK !== undefined ? {splitK: t.splitK} : {}),
  };
}

type NTile = ReturnType<typeof normalizeTile>;

function largestDivisorAtMost(n: number, m: number): number {
  for (let d = Math.min(n, m); d > 1; d--) if (n % d === 0) return d;
  return 1;
}

function pow2Floor(n: number): number {
  let p = 1;
  while (p * 2 <= n) p *= 2;
  return p;
}

const ceilDiv = (a: number, b: number) => Math.ceil(a / b);

/** Derived sizes of a (normalized) tile. */
function tileDims(geo: ConvGeometry, t: NTile) {
  const TM = t.ty * t.pm;
  const TN = t.tx * t.pn;
  const NT = t.tx * t.ty * t.tk;
  const TMF = t.mode === 'halo' ? TM / t.tmt : 0;
  const HT = -geo.dtMin;
  const HF = geo.dfMax - geo.dfMin;
  const mTiles = t.mode === 'halo'
    ? geo.G * (geo.tin / t.tmt) * ceilDiv(geo.fin, TMF)
    : ceilDiv(geo.positionsPerPhase, TM);
  const nTiles = geo.cout / TN;
  const KQ = t.kc / 4;
  const KS4 = KQ % 2 === 0 ? KQ + 1 : KQ; // vec4 stride per staged position (odd: bank-conflict free)
  const HR = t.tmt + HT;
  const HC = TMF + HF;
  const tapMax = Math.max(...geo.taps.map((l) => l.length));
  // workgroup memory in floats
  let smem = 0;
  if (t.mode === 'tiled') {
    smem += t.kc * TM;
    if (t.wsmem) smem += t.kc * TN;
  } else if (t.mode === 'halo') {
    smem += HR * HC * KS4 * 4;
    if (t.wsmem) smem += tapMax * t.kc * TN;
  }
  if (t.tk > 1) smem += (t.tk / 2) * TM * TN;
  return {TM, TN, NT, TMF, HT, HF, HR, HC, KQ, KS4, mTiles, nTiles, tapMax, smemBytes: smem * 4};
}

/** Returns null if the tile is valid for the layer (with split S), else why not. */
export function tileError(geo: ConvGeometry, tile: TileConfig, S: number, limits: ConvLimits = DEFAULT_CONV_LIMITS): string | null {
  const t = normalizeTile(tile, geo);
  const d = tileDims(geo, t);
  const ints = [t.tx, t.ty, t.tk, t.pm, t.kc, t.tmt, S];
  if (!ints.every((v) => Number.isInteger(v) && v >= 1)) return 'tile fields must be positive integers';
  if (![1, 2, 4].includes(t.pn)) return 'pn must be 1, 2 or 4';
  if ((t.tk & (t.tk - 1)) !== 0) return 'tk must be a power of 2';
  if (!['tiled', 'halo', 'direct'].includes(t.mode)) return `unknown mode ${t.mode}`;
  if (d.NT > limits.maxThreads) return `${d.NT} threads > ${limits.maxThreads}`;
  if (geo.cout % d.TN !== 0) return `Cout ${geo.cout} not a multiple of TN ${d.TN}`;
  if (geo.cin % 4 !== 0) return 'Cin must be a multiple of 4';
  if (geo.cin % S !== 0) return `Cin ${geo.cin} not divisible by splitK ${S}`;
  const kspl = geo.cin / S;
  if (t.mode === 'direct') {
    if (kspl % (4 * t.tk) !== 0) return `Cin/splitK ${kspl} not a multiple of 4*tk`;
  } else {
    if (t.kc % (4 * t.tk) !== 0) return `kc ${t.kc} not a multiple of 4*tk`;
    if (kspl % t.kc !== 0) return `Cin/splitK ${kspl} not a multiple of kc ${t.kc}`;
  }
  if (t.mode === 'tiled' && d.TM % 4 !== 0) return 'tiled: TM must be a multiple of 4';
  if (t.mode === 'halo') {
    if (geo.tin % t.tmt !== 0) return `halo: tmt ${t.tmt} must divide frames ${geo.tin}`;
    if (d.TM % t.tmt !== 0) return `halo: TM ${d.TM} not a multiple of tmt`;
  }
  if (d.smemBytes > limits.maxWorkgroupStorage) return `workgroup memory ${d.smemBytes} B > ${limits.maxWorkgroupStorage}`;
  if (d.mTiles > 65535 || d.nTiles > 65535 || geo.phases * S > 65535) return 'grid too large';
  return null;
}

/** Hardware-independent cost metrics of one conv layer with a tile. */
export interface ConvStats {
  mode: ConvMode;
  threadsPerWorkgroup: number;
  /** TM x TN (positions x channels), per thread pm x pn, K slices tk. */
  tile: string;
  workgroups: number;
  threads: number;
  splitK: number;
  dispatches: number;
  /** MACs issued, incl. padding positions of partial tiles (>= macs). */
  issuedMacs: number;
  macs: number;
  /** f32 words requested from global memory (or L1/L2) by the K loop, per
   * MAC: inputs, weights (per thread for unstaged operands: no credit for
   * cache broadcast). */
  xLoadsPerMac: number;
  wLoadsPerMac: number;
  /** f32 words read from workgroup memory per MAC. */
  smemLoadsPerMac: number;
  /** Load instructions (a vec2/vec4 load counts 1) per scalar FMA, per
   * thread in the inner loop (global and workgroup memory together). */
  loadInstrPerFma: number;
  /** Workgroup barriers per workgroup. */
  barriersPerWorkgroup: number;
  workgroupMemoryBytes: number;
  /** Bytes of global memory traffic per frame assuming every staged tile and
   * every weight block of a workgroup comes from L2 once (L2 -> SM traffic). */
  l2Bytes: number;
  /** ELU evaluations per input element (exp() calls / input elements). */
  eluPerInput: number;
  /** Split-K partial bytes written + read. */
  scratchBytes: number;
}

export function convStats(geo: ConvGeometry, tile: TileConfig, S: number, flags: {elu: boolean; wBytes: number} = {elu: true, wBytes: 4}): ConvStats {
  const t = normalizeTile(tile, geo);
  const d = tileDims(geo, t);
  const taps = geo.taps.reduce((s, l) => s + l.length, 0);
  const tapsPerPhase = taps / geo.phases;
  const macs = taps * geo.positionsPerPhase * geo.cin * geo.cout;
  const wgs = d.mTiles * d.nTiles * geo.phases * S;
  const kspl = geo.cin / S;
  const issued = wgs * d.TM * d.TN * tapsPerPhase * kspl;
  // per workgroup, words loaded by the K loop
  let xWg = 0;
  let wWg = 0;
  let smemWg = 0;
  let barriers = t.tk > 1 ? 2 * Math.log2(t.tk) : 0;
  const fmaPerThreadK = t.pm * t.pn; // per k
  const threads = d.NT;
  const kPerWg = tapsPerPhase * kspl;
  if (t.mode === 'tiled') {
    xWg = tapsPerPhase * kspl * d.TM;
    wWg = t.wsmem ? tapsPerPhase * kspl * d.TN : (kPerWg / t.tk) * t.pn * threads;
    smemWg = (kPerWg / t.tk) * threads * (t.pm + (t.wsmem ? t.pn : 0));
    barriers += 2 * tapsPerPhase * (kspl / t.kc);
  } else if (t.mode === 'halo') {
    xWg = (kspl / t.kc) * d.HR * d.HC * t.kc;
    wWg = t.wsmem ? tapsPerPhase * kspl * d.TN : (kPerWg / t.tk) * t.pn * threads;
    smemWg = (kPerWg / t.tk) * threads * (t.pm + (t.wsmem ? t.pn : 0));
    barriers += 2 * (kspl / t.kc);
  } else {
    xWg = (kPerWg / t.tk) * t.pm * threads;
    wWg = (kPerWg / t.tk) * t.pn * threads;
  }
  if (t.tk > 1) smemWg += (t.tk - 1) * d.TM * d.TN * 2;
  void fmaPerThreadK;
  const elemsIn = geo.G * (geo.tin + geo.hist) * geo.fin * geo.cin;
  // L2 traffic: staged tiles once per workgroup; unstaged operands once per
  // workgroup as well (perfect L1 sharing within a workgroup).
  const xL2 = t.mode === 'direct' ? tapsPerPhase * kspl * d.TM : xWg;
  const wL2 = tapsPerPhase * kspl * d.TN;
  const eluLoads = t.mode === 'direct' ? wgs * xWg : wgs * xWg;
  const outElems = geo.G * geo.tout * geo.fout * geo.cout;
  return {
    mode: t.mode,
    threadsPerWorkgroup: threads,
    tile: `${d.TM}x${d.TN} (${t.pm}x${t.pn}${t.tk > 1 ? `, tk ${t.tk}` : ''}${t.mode === 'halo' ? `, ${t.tmt}x${d.TMF}` : ''}${t.mode !== 'direct' ? `, kc ${t.kc}${t.wsmem ? ', W smem' : ''}` : ''})`,
    workgroups: wgs,
    threads: wgs * threads,
    splitK: S,
    dispatches: S > 1 ? 2 : 1,
    issuedMacs: issued,
    macs,
    xLoadsPerMac: (wgs * xWg) / macs,
    wLoadsPerMac: (wgs * wWg) / macs,
    smemLoadsPerMac: (wgs * smemWg) / macs,
    barriersPerWorkgroup: barriers,
    workgroupMemoryBytes: d.smemBytes,
    l2Bytes: wgs * (xL2 * 4 + wL2 * flags.wBytes) + outElems * 4 * (S > 1 ? 1 : 1),
    eluPerInput: flags.elu ? eluLoads / elemsIn : 0,
    loadInstrPerFma: t.mode === 'tiled'
      ? (1 + (t.pm % 4 === 0 ? t.pm / 4 : t.pm)) / (t.pm * t.pn)
      : (4 + t.pm) / (4 * t.pm * t.pn),
    scratchBytes: S > 1 ? 2 * S * outElems * 4 : 0,
  };
}

/** The phase-2 tile (16x64, 64 threads, kc 16, 'tiled'), kept for reference. */
export function defaultTile(cout: number): TileConfig {
  const pn: 1 | 2 | 4 = cout % 4 === 0 ? 4 : cout % 2 === 0 ? 2 : 1;
  let tx = 16;
  while (tx > 1 && (cout / pn) % tx !== 0) tx >>= 1;
  const ty = 64 / tx;
  const pm = ty >= 16 ? 1 : 4;
  return {mode: 'tiled', tx, ty, pm, pn, kc: 16, wsmem: true};
}

function pnFor(cout: number): 1 | 2 | 4 {
  return cout % 4 === 0 ? 4 : cout % 2 === 0 ? 2 : 1;
}

function txFor(cout: number, pn: number, max = 16): number {
  let tx = max;
  while (tx > 1 && (cout / pn) % tx !== 0) tx >>= 1;
  return tx;
}

/**
 * Reasoned default tile (no split; see chooseSplitK) for a layer, valid
 * under the WebGPU default limits:
 *  - <= 16 positions per phase (input layer, iru, block0: weight streaming):
 *    'direct', all positions in registers, 64 channels x 16 (or 8) K slices,
 *    256 threads; every weight vec4 is read by one thread (two for 10
 *    positions), once per frame.
 *  - Cout <= 4 (the 7x7 output conv): 'halo' 4x8 positions, 2 per thread,
 *    4 K slices, pn = Cout: the 49 taps are served from one staged input
 *    rectangle.
 *  - otherwise (blocks 1-6, shortcuts): 'halo', 4 frames x 8 bins x 64
 *    channels (5 or 10 bins where F is 5, 10, 20), 4x4 per thread (2x4 for
 *    10 positions), 64-160 threads, kc 16, weights from L1.
 */
export function defaultConvTile(geo: ConvGeometry): TileConfig {
  const P = geo.positionsPerPhase;
  const pn = pnFor(geo.cout);
  if (P <= 16) {
    const tx = txFor(geo.cout, pn);
    const ty = P <= 8 ? 1 : 2;
    const pm = Math.ceil(P / ty);
    let tk = pow2Floor(256 / (tx * ty));
    const t = (k: number): TileConfig => ({mode: 'direct', tx, ty, tk: k, pm, pn, kc: 16});
    while (tk > 1 && tileError(geo, t(tk), 1)) tk >>= 1;
    return t(tk);
  }
  if (geo.cout <= 4) {
    const tmt = largestDivisorAtMost(geo.tin, 4);
    const tmf = 8;
    const kc = geo.cin % 16 === 0 ? 16 : 4;
    const tk = kc / 4 >= 4 ? 4 : 1;
    const pm = (tmt * tmf) % 2 === 0 ? 2 : 1;
    const t: TileConfig = {mode: 'halo', tx: 1, ty: (tmt * tmf) / pm, tk, pm, pn, kc, tmt, wsmem: false};
    if (!tileError(geo, t, 1)) return t;
    return {...t, tk: 1, kc: 4};
  }
  const tx = txFor(geo.cout, pn);
  const tmt = largestDivisorAtMost(geo.tin, 4);
  // 8 bins per tile; else a divisor of F in 4..10 (F = 5, 10, 20: no
  // partial tiles); else 4 if it wastes clearly less than 8.
  const waste = (f: number) => (Math.ceil(geo.fin / f) * f) / geo.fin;
  const divs = [8, 10, 6, 5, 4, 9, 7].filter((f) => geo.fin % f === 0);
  const tmf = geo.fin < 4 ? geo.fin : divs.length ? divs[0] : waste(4) + 0.1 < waste(8) ? 4 : 8;
  const tm = tmt * tmf;
  const pm = [4, 5, 3, 2].find((q) => tm % q === 0 && tm >= 2 * q) ?? 1;
  if ((tx * tm) / pm > 256) return defaultTile(geo.cout);
  const kc = geo.cin % 16 === 0 ? 16 : geo.cin % 8 === 0 ? 8 : 4;
  // at least 64 threads: split K inside the workgroup if the tile is small
  const tk = (tx * tm) / pm < 64 && kc % 8 === 0 ? 2 : 1;
  const t: TileConfig = {mode: 'halo', tx, ty: tm / pm, tk, pm, pn, kc, tmt, wsmem: false};
  if (!tileError(geo, t, 1)) return t;
  return defaultTile(geo.cout);
}

function nextPow2(n: number): number {
  let p = 1;
  while (p < n) p *= 2;
  return p;
}

/**
 * Split-K heuristic: if the tiles alone give at most half the threads of
 * `targetWorkgroups` 64-thread workgroups (default 256), split Cin by the
 * largest power of 2 not overshooting the target, while the tile stays
 * valid and each split keeps >= 32 channels (>= 2*kc staged channels).
 */
export function chooseSplitK(
  a: GeoArgs & {targetWorkgroups?: number},
  tile?: TileConfig,
  allowed = true,
  limits: ConvLimits = DEFAULT_CONV_LIMITS,
): number {
  const geo = convGeometry(a);
  const t = normalizeTile(tile ?? defaultConvTile(geo), geo);
  const d = tileDims(geo, t);
  const base = (d.mTiles * d.nTiles * geo.phases * d.NT) / 64;
  const target = a.targetWorkgroups ?? 256;
  if (!allowed || base >= target) return 1;
  let S = pow2Floor(target / base);
  const minK = t.mode === 'direct' ? 32 : Math.max(32, 2 * t.kc);
  while (S > 1 && (geo.cin % S !== 0 || geo.cin / S < minK || tileError(geo, t, S, limits))) S >>= 1;
  return S;
}

/**
 * The tile (with splitK) a layer uses: `tuned` if given and valid, else the
 * default with the automatic split. `note` says why a tuned entry was
 * rejected.
 */
export function resolveConvTile(
  geo: ConvGeometry,
  tuned: TileConfig | undefined,
  opts: {targetWorkgroups?: number; limits?: ConvLimits} = {},
): {tile: TileConfig; tuned: boolean; note?: string} {
  const limits = opts.limits ?? DEFAULT_CONV_LIMITS;
  let note: string | undefined;
  if (tuned) {
    const t = normalizeTile(tuned, geo);
    const S = t.splitK ?? 1;
    const err = tileError(geo, t, S, limits);
    if (!err) return {tile: {...t, splitK: S}, tuned: true};
    note = err;
  }
  const def = normalizeTile(defaultConvTile(geo), geo);
  const args = {x: {groups: geo.G, frames: geo.tin, freq: geo.fin}, weight: {shape: [geo.kt, geo.kf, geo.cin, geo.cout]}, stride: [geo.st, geo.sf] as const, padF: geo.pf, targetWorkgroups: opts.targetWorkgroups};
  const S = chooseSplitK(args, def, true, limits);
  return {tile: {...fitTile(geo, def, S, limits), splitK: S}, tuned: false, ...(note ? {note} : {})};
}

/** Shrinks tk, then kc, of a default tile until it is valid with split S. */
function fitTile(geo: ConvGeometry, t: NTile, S: number, limits: ConvLimits): NTile {
  let c = t;
  while (tileError(geo, c, S, limits) && c.tk > 1) c = {...c, tk: c.tk / 2};
  while (tileError(geo, c, S, limits) && c.mode !== 'direct' && c.kc > 4 && c.kc % 8 === 0) c = {...c, kc: c.kc / 2};
  return c;
}

/** Scratch elements a split-K build needs. */
export function splitKScratch(a: GeoArgs, splitK: number): number {
  const geo = convGeometry(a);
  return splitK > 1 ? splitK * geo.G * geo.tout * geo.fout * geo.cout : 0;
}

/**
 * Plausible tiles for a layer (validated against `limits`), for on-device
 * calibration. The default (with its automatic split) comes first. Each
 * entry carries its splitK.
 */
export function convCandidates(geo: ConvGeometry, opts: {limits?: ConvLimits; targetWorkgroups?: number; max?: number} = {}): TileConfig[] {
  const limits = opts.limits ?? DEFAULT_CONV_LIMITS;
  const out: TileConfig[] = [];
  const seen = new Set<string>();
  const add = (t: TileConfig, splits?: number[]) => {
    const n = normalizeTile(t, geo);
    for (const S of splits ?? [1, 2, 4, 8, 16]) {
      if (tileError(geo, n, S, limits)) continue;
      const d = tileDims(geo, n);
      // skip absurd parallelism (> 16k 64-thread workgroups) and K < 32 per split
      if ((d.mTiles * d.nTiles * geo.phases * S * d.NT) / 64 > 16384) continue;
      if (S > 1 && geo.cin / S < 32) continue;
      const c = {...n, splitK: S};
      const key = JSON.stringify(c);
      if (!seen.has(key)) {
        seen.add(key);
        out.push(c);
      }
    }
  };
  const def = defaultConvTile(geo);
  add(def, [chooseSplitK({x: {groups: geo.G, frames: geo.tin, freq: geo.fin}, weight: {shape: [geo.kt, geo.kf, geo.cin, geo.cout]}, stride: [geo.st, geo.sf], padF: geo.pf, targetWorkgroups: opts.targetWorkgroups}, def, true, limits)]);
  const pn = pnFor(geo.cout);
  const P = geo.positionsPerPhase;
  const txs = [16, 8, 4].filter((tx) => (geo.cout / pn) % tx === 0);
  if (P <= 16) {
    for (const tx of txs) {
      for (const ty of [1, 2]) {
        const pm = Math.ceil(P / ty);
        for (const tk of [4, 8, 16, 32]) add({mode: 'direct', tx, ty, tk, pm, pn, kc: 16});
      }
    }
    add(defaultTile(geo.cout));
  } else if (geo.cout <= 4) {
    for (const tmf of [4, 8, 16]) {
      for (const pm of [1, 2, 4]) {
        for (const tk of [1, 2, 4]) {
          for (const kc of [8, 16]) {
            const tmt = largestDivisorAtMost(geo.tin, 4);
            const tm = tmt * tmf;
            if (tm % pm) continue;
            add({mode: 'halo', tx: 1, ty: tm / pm, tk, pm, pn, kc, tmt, wsmem: false}, [1]);
            add({mode: 'halo', tx: 1, ty: tm / pm, tk, pm, pn, kc, tmt, wsmem: true}, [1]);
          }
        }
      }
      for (const tk of [4, 8, 16]) add({mode: 'direct', tx: 1, ty: 64 / tk, tk, pm: 1, pn, kc: 16}, [1]);
    }
  } else {
    // 'tiled': the phase-2 tile and larger ones
    add(defaultTile(geo.cout));
    for (const [tx, ty, pm] of [[8, 8, 4], [16, 8, 4], [16, 16, 4], [8, 16, 4], [16, 8, 8]] as const) {
      for (const kc of [16, 32]) add({mode: 'tiled', tx, ty, pm, pn, kc, wsmem: true});
    }
    // 'halo'
    const tmt = largestDivisorAtMost(geo.tin, 4);
    for (const tx of txs) {
      for (const tmf of [4, 8, 16]) {
        if (tmf > 2 * nextPow2(geo.fin)) continue;
        for (const pm of [2, 4, 8]) {
          const tm = tmt * tmf;
          if (tm % pm || (tx * tm) / pm > 256 || (tx * tm) / pm < 32) continue;
          for (const kc of [8, 16]) {
            add({mode: 'halo', tx, ty: tm / pm, pm, pn, kc, tmt, wsmem: false});
            add({mode: 'halo', tx, ty: tm / pm, pm, pn, kc, tmt, wsmem: true});
          }
        }
      }
    }
    // 'direct'
    for (const tx of txs) {
      for (const [ty, pm] of [[8, 4], [16, 4], [16, 2]] as const) add({mode: 'direct', tx, ty, pm, pn, kc: 16});
    }
  }
  return opts.max ? out.slice(0, opts.max) : out;
}

// ---------------------------------------------------------------------------
// Builder.
// ---------------------------------------------------------------------------

const ConvParams = new ParamStruct('Params', {
  x_off: 'u32',
  w_off: 'u32',
  b_off: 'u32',
  r_off: 'u32',
  y_off: 'u32',
  p_off: 'u32',
  ctr: 'u32',
});

export async function streamConv(gpu: Gpu, a: StreamConvArgs): Promise<StreamConvBuilt> {
  const op = `streamConv(${a.label})`;
  check(a.weight.shape.length === 4, op, 'weight must be [kt, kf, Cin, Cout]');
  const geo = convGeometry(a);
  const {kf, cin, cout, sf, hist, tout, fout} = geo;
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

  const limits = gpuConvLimits(gpu);
  let tile = normalizeTile(a.tile ?? defaultConvTile(geo), geo);
  const S = a.splitK ?? tile.splitK ?? chooseSplitK(a, tile, !!a.scratch, limits);
  if (!a.tile) tile = fitTile(geo, tile, S, limits);
  const err = tileError(geo, tile, S, limits);
  check(!err, op, `bad tile ${JSON.stringify(tile)} / splitK ${S}: ${err}`);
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
    x_off: xb.elemOffset,
    w_off: wb.elemOffset,
    b_off: bb.elemOffset,
    r_off: rb.elemOffset,
    y_off: S > 1 ? 0 : yb.elemOffset,
    p_off: S > 1 ? yb.elemOffset : 0,
    ctr: cb.elemOffset + a.counter.index,
  };
  const params = ConvParams.createBuffer(gpu, pvals, `${a.label}.params`);
  const consts: ConvConsts = {
    geo, S, rx: a.x.slots, ry: a.y.slots, csplit,
    res: a.residual ? {rr: a.residual.src.slots, rframes: a.residual.src.frames, rfreq: a.residual.src.freq, ut: a.residual.upsample[0], uf: a.residual.upsample[1]} : null,
    elu: a.elu,
    eluOut: !!a.eluOut,
    wdtype: a.weight.dtype as 'f32' | 'f16',
    bdtype: a.bias.dtype as 'f32' | 'f16',
    wvec: wb.elemOffset % 4 === 0 && cout % 4 === 0 && tile.pn === 4,
  };
  const d = tileDims(geo, tile);
  const dispatches: Dispatch[] = [];
  dispatches.push(
    await buildDispatch(gpu, {
      label: a.label,
      code: convCode(consts, tile),
      bindings: ['uniform', 'read', 'read', 'read', 'read', 'read', 'rw'],
      resources: [params, xb.resource, wb.resource, bb.resource, rb.resource, cb.resource, yb.resource],
      workgroups: [d.nTiles, d.mTiles, geo.phases * S],
    }),
  );
  if (S > 1) {
    const yb2 = bindView(gpu, a.y.t);
    const params2 = ConvParams.createBuffer(gpu, {...pvals, y_off: yb2.elemOffset}, `${a.label}.reduce.params`);
    const vec = cout % 4 === 0 && csplit % 4 === 0 && yb.elemOffset % 4 === 0;
    dispatches.push(
      await buildDispatch(gpu, {
        label: `${a.label}/reduce`,
        code: reduceCode(consts, vec),
        bindings: ['uniform', 'read', 'read', 'read', 'read', 'rw'],
        resources: [params2, yb.resource, bb.resource, rb.resource, cb.resource, yb2.resource],
        workgroups: grid1d(gpu, Math.ceil(outElems / (vec ? 4 : 1) / 256)),
      }),
    );
  }
  const stats = convStats(geo, tile, S, {elu: a.elu, wBytes: a.weight.dtype === 'f16' ? 2 : 4});
  return {dispatches, splitK: S, tile: {...tile, splitK: S}, macs: streamConvMacs(a), scratchElements: S > 1 ? S * outElems : 0, stats};
}

// ---------------------------------------------------------------------------
// WGSL generation.
// ---------------------------------------------------------------------------

interface ConvConsts {
  geo: ConvGeometry;
  S: number;
  rx: number;
  ry: number;
  csplit: number;
  res: {rr: number; rframes: number; rfreq: number; ut: number; uf: number} | null;
  elu: boolean;
  eluOut: boolean;
  wdtype: 'f32' | 'f16';
  bdtype: 'f32' | 'f16';
  wvec: boolean;
}

const u = (n: number) => `${n}u`;

/** Constants, bindings and helpers shared by the conv and reduce kernels. */
function commonWgsl(c: ConvConsts): string {
  const g = c.geo;
  const r = c.res;
  return `const G: u32 = ${u(g.G)};
const TIN: u32 = ${u(g.tin)};
const FIN: u32 = ${u(g.fin)};
const CIN: u32 = ${u(g.cin)};
const RX: u32 = ${u(c.rx)};
const COUT: u32 = ${u(g.cout)};
const CSPLIT: u32 = ${u(c.csplit)};
const RY: u32 = ${u(c.ry)};
const TOUT: u32 = ${u(g.tout)};
const FOUT: u32 = ${u(g.fout)};
const ST: u32 = ${u(g.st)};
const SF: u32 = ${u(g.sf)};
const M: u32 = ${u(g.positionsPerPhase)};
const NSPLIT: u32 = ${u(c.S)};
const KSPL: u32 = ${u(g.cin / c.S)};
const RR: u32 = ${u(r?.rr ?? 1)};
const RFR: u32 = ${u(r?.rframes ?? 1)};
const RFQ: u32 = ${u(r?.rfreq ?? 1)};
const RUT: u32 = ${u(r?.ut ?? 1)};
const RUF: u32 = ${u(r?.uf ?? 1)};

// Slot base of the current step in a ring with R slots, T frames per step.
fn ring_base(s: u32, R: u32, T: u32) -> u32 { return ((s % R) * T) % R; }
// ELU (alpha 1) with an accurate expm1 for x in (-0.5, 0]: exp(x) - 1
// cancels there (absolute error ~1 ulp of 1.0, i.e. up to ~2^-23 / |x|
// relative), so a degree-9 Taylor polynomial (truncation < 3e-10 relative)
// is used instead; below -0.5, exp(x) - 1 <= -0.39 has no cancellation.
fn expm1_4(x: vec4<f32>) -> vec4<f32> {
  var q = fma(x, vec4<f32>(2.7557319e-6), vec4<f32>(2.4801587e-5));
  q = fma(x, q, vec4<f32>(1.9841270e-4));
  q = fma(x, q, vec4<f32>(1.3888889e-3));
  q = fma(x, q, vec4<f32>(8.3333333e-3));
  q = fma(x, q, vec4<f32>(4.1666667e-2));
  q = fma(x, q, vec4<f32>(1.6666667e-1));
  q = fma(x, q, vec4<f32>(0.5));
  q = fma(x * x, q, x);
  return select(exp(x) - vec4<f32>(1.0), q, x > vec4<f32>(-0.5));
}
fn elu4(v: vec4<f32>) -> vec4<f32> {
  return select(expm1_4(min(v, vec4<f32>(0.0))), v, v > vec4<f32>(0.0));
}
fn elu1(v: f32) -> f32 { return elu4(vec4<f32>(v)).x; }
fn out_value(acc: f32, g: u32, ot: u32, fo: u32, co: u32, s: u32) -> f32 {
  var v = acc + ld_Bias(p.b_off + co);
${r ? `  let rslot = (ring_base(s, RR, RFR) + ot / RUT) % RR;
  v += Res[p.r_off + ((g * RR + rslot) * RFQ + fo / RUF) * COUT + co];` : ''}
${c.eluOut ? '  v = elu1(v);' : ''}
  return v;
}
fn y_index(g: u32, ot: u32, fo: u32, co: u32, s: u32) -> u32 {
  let gy = g * (COUT / CSPLIT) + co / CSPLIT;
  let slot = (ring_base(s, RY, TOUT) + ot) % RY;
  return p.y_off + ((gy * RY + slot) * FOUT + fo) * CSPLIT + co % CSPLIT;
}
`;
}

function convCode(c: ConvConsts, t: NTile): string {
  const g = c.geo;
  const d = tileDims(g, t);
  const {tx: TX, ty: TY, tk: TK, pm: PM, pn: PN, kc: KC} = t;
  const VT = PN === 4 ? 'vec4<f32>' : PN === 2 ? 'vec2<f32>' : 'f32';
  const lanes = ['x', 'y', 'z', 'w'];
  const partial = c.S > 1;
  // weight row of PN channels at element e
  const ldWv = c.wvec
    ? 'return ld4_W(e);'
    : PN === 1
      ? 'return ld_W(e);'
      : `return ${VT}(${Array.from({length: PN}, (_, j) => `ld_W(e + ${j}u)`).join(', ')});`;
  // tap tables
  const NPH = g.phases;
  const TMAX = d.tapMax;
  const tab = (f: (tp: Tap) => number, ty: 'i32' | 'u32') => {
    const vals: string[] = [];
    for (let ph = 0; ph < NPH; ph++) {
      for (let i = 0; i < TMAX; i++) {
        const tp = g.taps[ph][i];
        vals.push(tp ? `${f(tp)}${ty === 'u32' ? 'u' : ''}` : `0${ty === 'u32' ? 'u' : ''}`);
      }
    }
    return `array<${ty}, ${NPH * TMAX}>(${vals.join(', ')})`;
  };
  const tables = `var<private> TAP_DT: array<i32, ${NPH * TMAX}> = ${tab((x) => x.dt, 'i32')};
var<private> TAP_DF: array<i32, ${NPH * TMAX}> = ${tab((x) => x.df, 'i32')};
var<private> TAP_W: array<u32, ${NPH * TMAX}> = ${tab((x) => x.w, 'u32')};
var<private> TAP_FL: array<u32, ${NPH * TMAX}> = ${tab((x) => (x.flush ? 1 : 0), 'u32')};
// taps of phase ph (a select chain, not an array: it bounds loops that
// contain barriers, so it must be visibly uniform)
fn tap_n(ph: u32) -> u32 {
  var n = ${u(g.taps[0].length)};
${g.taps.slice(1).map((l, i) => `  n = select(n, ${u(l.length)}, ph == ${u(i + 1)});`).join('\n')}
  return n;
}`;

  // FMA of one x scalar expression with weight w into part[i]
  const fmaX = (i: string, xs: string, w: string) => `part[${i}] = fma(${VT}(${xs}), ${w}, part[${i}]);`;
  const xload = (idx: string) => (c.elu ? `elu4(X[${idx}])` : `X[${idx}]`);
  const flush = `for (var i = 0u; i < PM; i++) { acc[i] += part[i]; part[i] = ${VT}(0.0); }`;

  let decl = '';
  let body = '';
  let epiPos = '';
  if (t.mode === 'direct') {
    const NQ = g.cin / c.S / (4 * TK);
    body = `
  // thread positions m0 + ty + i*TY
  let m0 = wid.y * TM;
  var pok: array<bool, ${PM}>;
  var pg: array<u32, ${PM}>;
  var pt: array<i32, ${PM}>;
  var pf: array<i32, ${PM}>;
  for (var i = 0u; i < PM; i++) {
    let m = m0 + ty + i * TY;
    pok[i] = m < M;
    pf[i] = i32(m % FIN);
    pt[i] = i32((m / FIN) % TIN);
    pg[i] = m / (FIN * TIN);
  }
  var xi: array<u32, ${PM}>;
  var xok: array<bool, ${PM}>;
  for (var ti = 0u; ti < ntap; ti++) {
    let tp = ph * TMAX + ti;
    let dt = TAP_DT[tp];
    let df = TAP_DF[tp];
    for (var i = 0u; i < PM; i++) {
      let fi = pf[i] + df;
      xok[i] = pok[i] && fi >= 0 && fi < i32(FIN);
      let slot = u32(i32(xbase) + pt[i] + dt) % RX;
      xi[i] = select(0u, (p.x_off + ((pg[i] * RX + slot) * FIN + u32(fi)) * CIN + c_begin) >> 2u, xok[i]);
    }
    let wt = wn + TAP_W[tp] * CIN * COUT + c_begin * COUT;
    for (var j = 0u; j < ${u(NQ)}; j++) {
      let q = tk + j * TK;
      let wr = wt + q * 4u * COUT;
      let w0 = ldWv(wr);
      let w1 = ldWv(wr + COUT);
      let w2 = ldWv(wr + 2u * COUT);
      let w3 = ldWv(wr + 3u * COUT);
      for (var i = 0u; i < PM; i++) {
        let xv = select(vec4<f32>(0.0), ${xload('xi[i] + q')}, xok[i]);
        ${fmaX('i', 'xv.x', 'w0')}
        ${fmaX('i', 'xv.y', 'w1')}
        ${fmaX('i', 'xv.z', 'w2')}
        ${fmaX('i', 'xv.w', 'w3')}
      }
    }
    if (TAP_FL[tp] != 0u) { ${flush} }
  }`;
    epiPos = `
    let m = m0 + ty + i * TY;
    if (m >= M) { continue; }
    let qf = m % FIN;
    let qt = (m / FIN) % TIN;
    let g = m / (FIN * TIN);`;
  } else if (t.mode === 'halo') {
    const XHN = d.HR * d.HC * d.KQ;
    const KQT = d.KQ / TK;
    decl = `const TMT: u32 = ${u(t.tmt)};
const TMF: u32 = ${u(d.TMF)};
const NTB: u32 = ${u(g.tin / t.tmt)};
const NFB: u32 = ${u(Math.ceil(g.fin / d.TMF))};
const HT: i32 = ${-g.dtMin};
const DFMIN: i32 = ${g.dfMin};
const HC: u32 = ${u(d.HC)};
const KQ: u32 = ${u(d.KQ)};
const KS4: u32 = ${u(d.KS4)};
var<workgroup> xh: array<vec4<f32>, ${d.HR * d.HC * d.KS4}>;
${t.wsmem ? `var<workgroup> ws: array<${VT}, ${TMAX * KC * TX}>;` : ''}`;
    body = `
  let g = wid.y / (NTB * NFB);
  let t0 = ((wid.y / NFB) % NTB) * TMT;
  let f0 = (wid.y % NFB) * TMF;
  var pb: array<u32, ${PM}>;
  for (var i = 0u; i < PM; i++) {
    let pp = ty + i * TY;
    pb[i] = (pp / TMF) * HC + pp % TMF;
  }
  for (var c0 = c_begin; c0 < c_begin + KSPL; c0 += KC) {
    // ---- stage the input rectangle + halo [HR][HC][KC] (ELU once) ----
    for (var e = lid; e < ${u(XHN)}; e += NT) {
      let kq = e % KQ;
      let pos = e / KQ;
      let qf = i32(f0 + pos % HC) + DFMIN;
      let qt = i32(t0 + pos / HC) - HT;
      var v = vec4<f32>(0.0);
      if (qf >= 0 && qf < i32(FIN)) {
        let slot = u32(i32(xbase) + qt) % RX;
        v = ${xload('((p.x_off + ((g * RX + slot) * FIN + u32(qf)) * CIN + c0) >> 2u) + kq')};
      }
      xh[pos * KS4 + kq] = v;
    }
${t.wsmem ? `    // ---- stage the weights of every tap of the phase [taps][KC][TX] ----
    for (var e = lid; e < ntap * ${u(KC * TX)}; e += NT) {
      let txi = e % TX;
      let k = (e / TX) % KC;
      let ti = e / ${u(KC * TX)};
      ws[e] = ldWv(p.w_off + TAP_W[ph * TMAX + ti] * CIN * COUT + (c0 + k) * COUT + n0 + txi * PN);
    }` : ''}
    workgroupBarrier();
    for (var ti = 0u; ti < ntap; ti++) {
      let tp = ph * TMAX + ti;
      let xo = u32((TAP_DT[tp] + HT) * i32(HC) + TAP_DF[tp] - DFMIN);
      let wt = wn + TAP_W[tp] * CIN * COUT + c0 * COUT;
      for (var j = 0u; j < ${u(KQT)}; j++) {
        let q = tk * ${u(KQT)} + j;
${t.wsmem ? `        let wr = (ti * KC + q * 4u) * TX + tx;
        let w0 = ws[wr];
        let w1 = ws[wr + TX];
        let w2 = ws[wr + 2u * TX];
        let w3 = ws[wr + 3u * TX];` : `        let wr = wt + q * 4u * COUT;
        let w0 = ldWv(wr);
        let w1 = ldWv(wr + COUT);
        let w2 = ldWv(wr + 2u * COUT);
        let w3 = ldWv(wr + 3u * COUT);`}
        for (var i = 0u; i < PM; i++) {
          let xv = xh[(pb[i] + xo) * KS4 + q];
          ${fmaX('i', 'xv.x', 'w0')}
          ${fmaX('i', 'xv.y', 'w1')}
          ${fmaX('i', 'xv.z', 'w2')}
          ${fmaX('i', 'xv.w', 'w3')}
        }
      }
      if (TAP_FL[tp] != 0u) { ${flush} }
    }
    workgroupBarrier();
  }`;
    epiPos = `
    let pp = ty + i * TY;
    let qt = t0 + pp / TMF;
    let qf = f0 + pp % TMF;
    if (qf >= FIN) { continue; }`;
  } else {
    // 'tiled'
    const TM4 = d.TM / 4;
    const XSN = TM4 * d.KQ;
    const KCT = KC / TK;
    decl = `const TM4: u32 = ${u(TM4)};
const KQ: u32 = ${u(d.KQ)};
var<workgroup> xs: array<vec4<f32>, ${KC * TM4}>;
${t.wsmem ? `var<workgroup> ws: array<${VT}, ${KC * TX}>;` : ''}`;
    const xread = PM % 4 === 0
      ? `for (var q = 0u; q < ${u(PM / 4)}; q++) {
            let xv = xs[k * TM4 + ty * ${u(PM / 4)} + q];
            ${[0, 1, 2, 3].map((r) => fmaX(`q * 4u + ${r}u`, `xv.${lanes[r]}`, 'w')).join('\n            ')}
          }`
      : `for (var i = 0u; i < PM; i++) {
            let mi = ty * PM + i;
            ${fmaX('i', 'xs[k * TM4 + mi / 4u][mi % 4u]', 'w')}
          }`;
    body = `
  let m0 = wid.y * TM;
  for (var ti = 0u; ti < ntap; ti++) {
    let tp = ph * TMAX + ti;
    let dt = TAP_DT[tp];
    let df = TAP_DF[tp];
    let wt = wn + TAP_W[tp] * CIN * COUT;
    for (var c0 = c_begin; c0 < c_begin + KSPL; c0 += KC) {
      // ---- stage X [KC][TM] (4 positions x 4 channels per item, ELU at load) ----
      for (var e = lid; e < ${u(XSN)}; e += NT) {
        let kq = e % KQ;
        let mq = e / KQ;
        var v: array<vec4<f32>, 4>;
        for (var r = 0u; r < 4u; r++) {
          let m = m0 + mq * 4u + r;
          let fi = i32(m % FIN) + df;
          v[r] = vec4<f32>(0.0);
          if (m < M && fi >= 0 && fi < i32(FIN)) {
            let slot = u32(i32(xbase) + i32((m / FIN) % TIN) + dt) % RX;
            v[r] = ${xload('((p.x_off + (((m / (FIN * TIN)) * RX + slot) * FIN + u32(fi)) * CIN + c0) >> 2u) + kq')};
          }
        }
        let kb = kq * 4u * TM4 + mq;
        xs[kb] = vec4<f32>(v[0].x, v[1].x, v[2].x, v[3].x);
        xs[kb + TM4] = vec4<f32>(v[0].y, v[1].y, v[2].y, v[3].y);
        xs[kb + 2u * TM4] = vec4<f32>(v[0].z, v[1].z, v[2].z, v[3].z);
        xs[kb + 3u * TM4] = vec4<f32>(v[0].w, v[1].w, v[2].w, v[3].w);
      }
${t.wsmem ? `      // ---- stage W [KC][TX] ----
      for (var e = lid; e < ${u(KC * TX)}; e += NT) {
        ws[e] = ldWv(p.w_off + TAP_W[tp] * CIN * COUT + (c0 + e / TX) * COUT + n0 + (e % TX) * PN);
      }` : ''}
      workgroupBarrier();
      for (var j = 0u; j < ${u(KCT)}; j++) {
        let k = tk * ${u(KCT)} + j;
        let w = ${t.wsmem ? 'ws[k * TX + tx]' : 'ldWv(wt + (c0 + k) * COUT)'};
        ${xread}
      }
      ${flush}
      workgroupBarrier();
    }
  }`;
    epiPos = `
    let m = m0 + ty * PM + i;
    if (m >= M) { continue; }
    let qf = m % FIN;
    let qt = (m / FIN) % TIN;
    let g = m / (FIN * TIN);`;
  }

  // tk partial tiles: pairwise tree in workgroup memory ((tk/2)*TM*TN words)
  const red = TK > 1 ? `var<workgroup> red: array<${VT}, ${(TK / 2) * TX * TY * PM}>;` : '';
  let reduceTk = '';
  for (let half = TK / 2; half >= 1; half /= 2) {
    reduceTk += `
  if (tk >= ${u(half)} && tk < ${u(2 * half)}) {
    for (var i = 0u; i < PM; i++) { red[(((tk - ${u(half)}) * TY + ty) * TX + tx) * PM + i] = acc[i]; }
  }
  workgroupBarrier();
  if (tk < ${u(half)}) {
    for (var i = 0u; i < PM; i++) { acc[i] += red[((tk * TY + ty) * TX + tx) * PM + i]; }
  }
  workgroupBarrier();`;
  }
  if (TK > 1) reduceTk = `\n  // ---- sum the tk partial tiles (pairwise) ----${reduceTk}\n  if (tk > 0u) { return; }`;
  const accGet = (j: number) => (PN === 1 ? 'acc[i]' : `acc[i].${lanes[j]}`);
  const src = `${ConvParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
${wgslLoader('W', 2, c.wdtype, c.wvec ? 4 : 1)}
${wgslLoader('Bias', 3, c.bdtype, 1)}
@group(0) @binding(4) var<storage, read> Res: array<f32>;
@group(0) @binding(5) var<storage, read> Ctr: array<u32>;
@group(0) @binding(6) var<storage, read_write> Y: array<f32>;
${commonWgsl(c)}
const TX: u32 = ${u(TX)};
const TY: u32 = ${u(TY)};
const TK: u32 = ${u(TK)};
const PM: u32 = ${u(PM)};
const PN: u32 = ${u(PN)};
const TM: u32 = ${u(d.TM)};
const TN: u32 = ${u(d.TN)};
const KC: u32 = ${u(KC)};
const NT: u32 = ${u(d.NT)};
const TMAX: u32 = ${u(TMAX)};
${tables}
${decl}
${red}
fn ldWv(e: u32) -> ${VT} { ${ldWv} }

@compute @workgroup_size(${d.NT})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let tx = lid % TX;
  let ty = (lid / TX) % TY;
  let tk = lid / (TX * TY);
  let n0 = wid.x * TN;
  let ph = wid.z / NSPLIT;
  let split = wid.z % NSPLIT;
  let rt = ph / SF;
  let rf = ph % SF;
  let s = Ctr[p.ctr];
  let xbase = ring_base(s, RX, TIN) + RX;   // + RX keeps (xbase + i_t) >= 0
  let c_begin = split * KSPL;
  let wn = p.w_off + n0 + tx * PN;
  let ntap = tap_n(ph);
  var acc: array<${VT}, ${PM}>;
  var part: array<${VT}, ${PM}>;
  for (var i = 0u; i < PM; i++) { acc[i] = ${VT}(0.0); part[i] = ${VT}(0.0); }
${body}
${reduceTk}

  // ---- epilogue ----
  for (var i = 0u; i < PM; i++) {${epiPos}
    let ot = qt * ST + rt;
    let fo = qf * SF + rf;
${Array.from({length: PN}, (_, j) => `    {
      let co = n0 + tx * PN + ${j}u;
${partial
    ? `      Y[p.p_off + (((split * G + g) * TOUT + ot) * FOUT + fo) * COUT + co] = ${accGet(j)};`
    : `      Y[y_index(g, ot, fo, co, s)] = out_value(${accGet(j)}, g, ot, fo, co, s);`}
    }`).join('\n')}
  }
}
`;
  return src;
}

function reduceCode(c: ConvConsts, vec: boolean): string {
  return `${ConvParams.wgsl}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> P: array<${vec ? 'vec4<f32>' : 'f32'}>;
${wgslLoader('Bias', 2, c.bdtype, 1)}
@group(0) @binding(3) var<storage, read> Res: array<f32>;
@group(0) @binding(4) var<storage, read> Ctr: array<u32>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
${commonWgsl(c)}
const V: u32 = ${vec ? 4 : 1}u;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let iv = gid.x + gid.y * nwg.x * 256u;
  let n = G * TOUT * FOUT * COUT;
  if (iv * V >= n) { return; }
  let idx = iv * V;
  let co = idx % COUT;
  var r = idx / COUT;
  let fo = r % FOUT;
  r = r / FOUT;
  let ot = r % TOUT;
  let g = r / TOUT;
  ${vec ? 'var acc = vec4<f32>(0.0);' : 'var acc = 0.0;'}
  for (var k = 0u; k < NSPLIT; k++) { acc += P[(p.p_off / V) + k * (n / V) + iv]; }
  let s = Ctr[p.ctr];
${vec
    ? `  let yi = y_index(g, ot, fo, co, s);
  Y[yi] = out_value(acc.x, g, ot, fo, co, s);
  Y[yi + 1u] = out_value(acc.y, g, ot, fo, co + 1u, s);
  Y[yi + 2u] = out_value(acc.z, g, ot, fo, co + 2u, s);
  Y[yi + 3u] = out_value(acc.w, g, ot, fo, co + 3u, s);`
    : '  Y[y_index(g, ot, fo, co, s)] = out_value(acc, g, ot, fo, co, s);'}
}
`;
}
