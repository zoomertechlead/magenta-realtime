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
 * CPU references and helpers for testing the codec (straight ports of the
 * per-layer functions of web/tools/codec_golden.py; small sizes only).
 *
 * All arrays are row-major Float32Array:
 *   activations [G, T, F, C], kernels [kt, kf, Cin, Cout].
 */

export function eluRef(x: Float32Array): Float32Array {
  const y = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = x[i] > 0 ? x[i] : Math.expm1(x[i]);
  return y;
}

export interface ConvShape {
  G: number;
  T: number;
  F: number;
  Cin: number;
  Cout: number;
  kt: number;
  kf: number;
}

/**
 * codec_golden.conv2d_causal: x [G,T,F,Cin], hist [G,kt-1,F,Cin] ->
 * {y [G,T,F,Cout], hist}. (Activation, if any, must be applied by the caller.)
 */
export function conv2dCausalRef(s: ConvShape, x: Float32Array, hist: Float32Array, w: Float32Array, b: Float32Array) {
  const {G, T, F, Cin, Cout, kt, kf} = s;
  const H = kt - 1;
  const TE = H + T;
  const pf = (kf - 1) >> 1;
  const xe = new Float32Array(G * TE * F * Cin);
  for (let g = 0; g < G; g++) {
    xe.set(hist.subarray(g * H * F * Cin, (g + 1) * H * F * Cin), g * TE * F * Cin);
    xe.set(x.subarray(g * T * F * Cin, (g + 1) * T * F * Cin), (g * TE + H) * F * Cin);
  }
  const y = new Float32Array(G * T * F * Cout);
  const acc = new Float64Array(Cout);
  for (let g = 0; g < G; g++) {
    for (let t = 0; t < T; t++) {
      for (let f = 0; f < F; f++) {
        acc.fill(0);
        for (let jt = 0; jt < kt; jt++) {
          for (let jf = 0; jf < kf; jf++) {
            const fi = f + jf - pf;
            if (fi < 0 || fi >= F) continue;
            const xo = ((g * TE + t + jt) * F + fi) * Cin;
            const wo = (jt * kf + jf) * Cin * Cout;
            for (let ci = 0; ci < Cin; ci++) {
              const xv = xe[xo + ci];
              if (xv === 0) continue;
              const wr = wo + ci * Cout;
              for (let co = 0; co < Cout; co++) acc[co] += xv * w[wr + co];
            }
          }
        }
        const yo = ((g * T + t) * F + f) * Cout;
        for (let co = 0; co < Cout; co++) y[yo + co] = acc[co] + b[co];
      }
    }
  }
  const newHist = new Float32Array(G * H * F * Cin);
  for (let g = 0; g < G; g++) {
    newHist.set(xe.subarray((g * TE + T) * F * Cin, (g * TE + TE) * F * Cin), g * H * F * Cin);
  }
  return {y, hist: newHist};
}

/**
 * codec_golden.conv2d_transpose_causal (scatter form with pre-bias carry):
 * x [G,T,F,Cin], carry [G,kt-st,F*sf,Cout] -> {y [G,T*st,F*sf,Cout], carry}.
 */
export function convTransposeCausalRef(
  s: ConvShape & {st: number; sf: number; pf: number},
  x: Float32Array,
  carry: Float32Array,
  w: Float32Array,
  b: Float32Array,
) {
  const {G, T, F, Cin, Cout, kt, kf, st, sf, pf} = s;
  const tFull = T * st + (kt - st);
  const Fo = F * sf;
  const acc = new Float64Array(G * tFull * Fo * Cout);
  for (let g = 0; g < G; g++) {
    for (let it = 0; it < T; it++) {
      for (let iff = 0; iff < F; iff++) {
        const xo = ((g * T + it) * F + iff) * Cin;
        for (let jt = 0; jt < kt; jt++) {
          const ot = st * it + (kt - 1) - jt;
          for (let jf = 0; jf < kf; jf++) {
            const of = sf * iff + pf - jf;
            if (of < 0 || of >= Fo) continue;
            const ao = ((g * tFull + ot) * Fo + of) * Cout;
            const wo = (jt * kf + jf) * Cin * Cout;
            for (let ci = 0; ci < Cin; ci++) {
              const xv = x[xo + ci];
              if (xv === 0) continue;
              const wr = wo + ci * Cout;
              for (let co = 0; co < Cout; co++) acc[ao + co] += xv * w[wr + co];
            }
          }
        }
      }
    }
  }
  const nc = kt - st;
  for (let g = 0; g < G; g++) {
    for (let i = 0; i < nc * Fo * Cout; i++) acc[g * tFull * Fo * Cout + i] += carry[g * nc * Fo * Cout + i];
  }
  const y = new Float32Array(G * T * st * Fo * Cout);
  const newCarry = new Float32Array(G * nc * Fo * Cout);
  for (let g = 0; g < G; g++) {
    for (let t = 0; t < tFull; t++) {
      for (let i = 0; i < Fo * Cout; i++) {
        const v = acc[(g * tFull + t) * Fo * Cout + i];
        if (t < T * st) y[(g * T * st + t) * Fo * Cout + i] = v + b[i % Cout];
        else newCarry[(g * nc + t - T * st) * Fo * Cout + i] = v;
      }
    }
  }
  return {y, carry: newCarry};
}

/**
 * The golden pre-bias carry [G, kt-st, F*sf, Cout] that a streaming
 * Conv2DTranspose holds after a step, computed from the equivalent gather
 * state: the last H = floor((kt-1)/st) ELU'd input frames hist [G, H, F, Cin]
 * (valid whenever st*T >= kt-st, true for every codec block).
 */
export function convTCarryFromHistory(
  s: {G: number; H: number; F: number; Cin: number; Cout: number; kt: number; kf: number; st: number; sf: number; pf: number},
  hist: Float32Array,
  w: Float32Array,
): Float32Array {
  const {G, H, F, Cin, Cout, kt, kf, st, sf, pf} = s;
  const nc = kt - st;
  const Fo = F * sf;
  const acc = new Float64Array(G * nc * Fo * Cout);
  for (let g = 0; g < G; g++) {
    for (let h = 0; h < H; h++) {
      const i = h - H; // input time relative to the next step
      for (let iff = 0; iff < F; iff++) {
        const xo = ((g * H + h) * F + iff) * Cin;
        for (let jt = 0; jt < kt; jt++) {
          const ot = st * i + (kt - 1) - jt;
          if (ot < 0 || ot >= nc) continue;
          for (let jf = 0; jf < kf; jf++) {
            const of = sf * iff + pf - jf;
            if (of < 0 || of >= Fo) continue;
            const ao = ((g * nc + ot) * Fo + of) * Cout;
            const wo = (jt * kf + jf) * Cin * Cout;
            for (let ci = 0; ci < Cin; ci++) {
              const xv = hist[xo + ci];
              if (xv === 0) continue;
              const wr = wo + ci * Cout;
              for (let co = 0; co < Cout; co++) acc[ao + co] += xv * w[wr + co];
            }
          }
        }
      }
    }
  }
  return Float32Array.from(acc);
}

/** Signal-to-noise ratio of `test` against `ref` in dB (+Infinity if equal). */
export function snrDb(test: ArrayLike<number>, ref: ArrayLike<number>, start = 0, end = ref.length): number {
  let sig = 0;
  let err = 0;
  for (let i = start; i < end; i++) {
    sig += ref[i] * ref[i];
    const d = test[i] - ref[i];
    err += d * d;
  }
  return err === 0 ? Infinity : 10 * Math.log10(sig / err);
}

export function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>, start = 0, end = a.length): number {
  let m = 0;
  for (let i = start; i < end; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}
