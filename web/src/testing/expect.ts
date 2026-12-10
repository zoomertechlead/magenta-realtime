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

/** Assertions with numeric diffs useful for kernel debugging. */

export class AssertionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'AssertionError';
  }
}

/** Thrown to mark a test as skipped (e.g. missing testdata). */
export class SkipError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SkipError';
  }
}

export function skip(reason: string): never {
  throw new SkipError(reason);
}

export function assert(cond: unknown, msg = 'assertion failed'): asserts cond {
  if (!cond) throw new AssertionError(msg);
}

type Num = ArrayLike<number>;

export interface CloseOptions {
  atol?: number;
  rtol?: number;
  label?: string;
  /** Logical shape, only used to print multi-dim indices in messages. */
  shape?: readonly number[];
}

export interface DiffStats {
  n: number;
  mismatches: number;
  maxAbs: number;
  maxAbsIndex: number;
  maxRel: number;
  maxRelIndex: number;
  firstMismatch: number;
  nanMismatch: number;
}

/** |a - e| <= atol + rtol * |e| elementwise (numpy.isclose). NaN == NaN. */
export function diffStats(actual: Num, expected: Num, atol: number, rtol: number): DiffStats {
  const n = Math.min(actual.length, expected.length);
  const s: DiffStats = {
    n,
    mismatches: 0,
    maxAbs: 0,
    maxAbsIndex: -1,
    maxRel: 0,
    maxRelIndex: -1,
    firstMismatch: -1,
    nanMismatch: 0,
  };
  for (let i = 0; i < n; i++) {
    const a = actual[i];
    const e = expected[i];
    if (Number.isNaN(a) || Number.isNaN(e)) {
      if (Number.isNaN(a) !== Number.isNaN(e)) {
        s.nanMismatch++;
        s.mismatches++;
        if (s.firstMismatch < 0) s.firstMismatch = i;
      }
      continue;
    }
    const d = Math.abs(a - e);
    const r = d / Math.max(Math.abs(e), 1e-30);
    if (d > s.maxAbs) {
      s.maxAbs = d;
      s.maxAbsIndex = i;
    }
    if (r > s.maxRel && d > 0) {
      s.maxRel = r;
      s.maxRelIndex = i;
    }
    if (!(d <= atol + rtol * Math.abs(e))) {
      s.mismatches++;
      if (s.firstMismatch < 0) s.firstMismatch = i;
    }
  }
  return s;
}

function idx(i: number, shape?: readonly number[]): string {
  if (!shape || shape.length < 2 || i < 0) return `${i}`;
  const out: number[] = [];
  let r = i;
  for (let k = shape.length - 1; k >= 0; k--) {
    out.unshift(r % shape[k]);
    r = Math.floor(r / shape[k]);
  }
  return `${i} [${out.join(',')}]`;
}

const fmt = (x: number) => (Number.isFinite(x) ? x.toPrecision(7) : String(x));

/** Throws an AssertionError with a diff summary if arrays are not close. */
export function expectClose(actual: Num, expected: Num, opts: CloseOptions = {}): DiffStats {
  const atol = opts.atol ?? 1e-5;
  const rtol = opts.rtol ?? 1e-4;
  const label = opts.label ? `${opts.label}: ` : '';
  if (actual.length !== expected.length) {
    throw new AssertionError(`${label}length mismatch: actual ${actual.length}, expected ${expected.length}`);
  }
  const s = diffStats(actual, expected, atol, rtol);
  if (s.mismatches) {
    const f = s.firstMismatch;
    const lines = [
      `${label}${s.mismatches}/${s.n} elements not close (atol=${atol}, rtol=${rtol})`,
      `  max abs err ${fmt(s.maxAbs)} at ${idx(s.maxAbsIndex, opts.shape)}: actual ${fmt(actual[s.maxAbsIndex])}, expected ${fmt(expected[s.maxAbsIndex])}`,
      `  max rel err ${fmt(s.maxRel)} at ${idx(s.maxRelIndex, opts.shape)}`,
      `  first mismatch at ${idx(f, opts.shape)}: actual ${fmt(actual[f])}, expected ${fmt(expected[f])}`,
    ];
    if (s.nanMismatch) lines.push(`  ${s.nanMismatch} NaN mismatches`);
    const lo = Math.max(0, f - 2);
    const hi = Math.min(s.n, f + 3);
    const a: string[] = [];
    const e: string[] = [];
    for (let i = lo; i < hi; i++) {
      a.push(fmt(actual[i]));
      e.push(fmt(expected[i]));
    }
    lines.push(`  actual[${lo}:${hi}]   = [${a.join(', ')}]`, `  expected[${lo}:${hi}] = [${e.join(', ')}]`);
    throw new AssertionError(lines.join('\n'));
  }
  return s;
}

/** Exact equality for integer arrays. */
export function expectEqual(actual: Num, expected: Num, label = ''): void {
  const l = label ? `${label}: ` : '';
  if (actual.length !== expected.length) {
    throw new AssertionError(`${l}length mismatch: actual ${actual.length}, expected ${expected.length}`);
  }
  let first = -1;
  let count = 0;
  for (let i = 0; i < actual.length; i++) {
    if (actual[i] !== expected[i]) {
      count++;
      if (first < 0) first = i;
    }
  }
  if (count) {
    const lo = Math.max(0, first - 3);
    const hi = Math.min(actual.length, first + 5);
    throw new AssertionError(
      `${l}${count}/${actual.length} elements differ; first at ${first}: actual ${actual[first]}, expected ${expected[first]}\n` +
        `  actual[${lo}:${hi}]   = [${Array.from(actual).slice(lo, hi).join(', ')}]\n` +
        `  expected[${lo}:${hi}] = [${Array.from(expected).slice(lo, hi).join(', ')}]`,
    );
  }
}
