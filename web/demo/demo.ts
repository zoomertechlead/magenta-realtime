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
 * Demo page (demo/index.html): the engine runs in a dedicated Worker
 * (EngineClient), audio goes worker -> ring -> AudioWorklet (AudioPlayer);
 * this thread only handles the UI. Served by `npm run dev` at /demo/.
 *
 * URL options: variant=f16|q8|f32, tuning=auto|stored|file|none (which saved
 * EngineTuning to apply, see engine/tuning.ts), pipeline=fused|reference,
 * worker=0, port=1, lead=<frames>, startFrames=<frames>, models=<base url>,
 * autoload=1.
 * `window.__mrtDemo` exposes state for automated checks (scripts/demo_check.mjs).
 */

import {EngineClient, type ReadyEvent} from '../src/engine/client.js';
import {FRAME_MS, SAMPLE_RATE, WEIGHTS_VARIANTS, type EngineLoadProgress, type WeightsVariant} from '../src/engine/engine.js';
import {describeTuning, findTuning, type EngineTuning} from '../src/engine/tuning.js';
import type {HostStatus} from '../src/engine/host.js';
import {AudioPlayer} from '../src/engine/player.js';
import type {PlayerStats} from '../src/engine/ring.js';

interface StyleEntry {
  prompt: string;
  tokens: number[];
}

const q = new URLSearchParams(location.search);
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const state = {
  phase: 'init' as 'init' | 'nogpu' | 'idle' | 'loading' | 'ready' | 'running' | 'stopped' | 'error',
  ready: null as ReadyEvent | null,
  status: null as HostStatus | null,
  player: null as PlayerStats | null,
  peakSinceStart: 0,
  framesSeen: 0,
  errors: [] as string[],
  transport: '' as string,
  /** The tuning applied at load and where it came from. */
  tuning: null as {from: string; description: string; tuning: EngineTuning | null} | null,
};
(window as unknown as {__mrtDemo: typeof state}).__mrtDemo = state;

let client: EngineClient | null = null;
let player: AudioPlayer | null = null;
let styles: StyleEntry[] = [];

function showError(msg: string): void {
  state.errors.push(msg);
  const el = $('error');
  el.hidden = false;
  el.textContent = msg;
}

function fmtBytes(n: number): string {
  return n >= 1 << 20 ? `${(n / 1048576).toFixed(0)} MB` : `${(n / 1024).toFixed(0)} KB`;
}

// ---------------------------------------------------------------------------
// WebGPU availability

async function checkWebGpu(): Promise<boolean> {
  const env = $('env');
  const gpu = (navigator as Navigator & {gpu?: GPU}).gpu;
  const fail = (why: string) => {
    state.phase = 'nogpu';
    const el = $('nogpu');
    el.hidden = false;
    el.innerHTML = `<strong>WebGPU is not available.</strong> ${why} This demo needs a browser with WebGPU ` +
      `(Chrome or Edge 113+, recent Safari / Firefox with WebGPU enabled) on https or localhost.`;
    env.textContent = 'WebGPU unavailable';
    ($('load') as HTMLButtonElement).disabled = true;
  };
  if (!gpu) {
    fail('navigator.gpu is undefined.');
    return false;
  }
  const adapter = await gpu.requestAdapter({powerPreference: 'high-performance'}).catch(() => null);
  if (!adapter) {
    fail('No GPU adapter was found (it may be blocklisted or disabled).');
    return false;
  }
  const info = adapter.info;
  const fallback = (info as GPUAdapterInfo & {isFallbackAdapter?: boolean}).isFallbackAdapter || /swiftshader/i.test(`${info.vendor} ${info.architecture} ${info.description}`);
  env.textContent = `${info.vendor || '?'} ${info.architecture || ''} ${info.description || ''}`.trim() + (fallback ? ' (software adapter)' : '');
  if (fallback) {
    const el = $('slow');
    el.hidden = false;
    el.textContent = 'This browser is using a software (CPU) WebGPU adapter. Generation will be hundreds of times slower ' +
      'than real time: audio plays in short bursts separated by long gaps (each gap is counted as an underrun).';
  }
  return true;
}

// ---------------------------------------------------------------------------
// Controls

function bindRange(id: string, fmt: (v: number) => string, onChange: (v: number) => void): () => void {
  const input = $<HTMLInputElement>(id);
  const out = input.parentElement?.querySelector('output') ?? (id === 'lead' ? $('lead-out') : null);
  const apply = () => {
    const v = Number(input.value);
    if (out) out.textContent = fmt(v);
    onChange(v);
  };
  input.addEventListener('input', apply);
  return apply;
}

const applyAll: Array<() => void> = [];

function sendStyle(): void {
  const i = Number($<HTMLSelectElement>('style').value);
  client?.setStyle(i >= 0 ? styles[i].tokens : null);
}

function setupControls(): void {
  const style = $<HTMLSelectElement>('style');
  style.add(new Option('— none (style masked) —', '-1'));
  styles.forEach((s, i) => style.add(new Option(s.prompt, String(i))));
  style.value = String(Math.max(0, styles.findIndex((s) => s.prompt === 'Disco Funk')));
  style.addEventListener('change', sendStyle);
  applyAll.push(sendStyle);

  applyAll.push(bindRange('temperature', (v) => v.toFixed(2), (v) => client?.setSampling({temperature: v})));
  applyAll.push(bindRange('topk', (v) => String(v), (v) => client?.setSampling({topK: v})));
  applyAll.push(bindRange('cfg-style', (v) => v.toFixed(1), (v) => client?.setCfg({musiccoca: v})));
  applyAll.push(bindRange('cfg-notes', (v) => v.toFixed(1), (v) => client?.setCfg({notes: v})));
  applyAll.push(bindRange('cfg-drums', (v) => v.toFixed(0), (v) => client?.setCfg({drums: v})));
  const seed = $<HTMLInputElement>('seed');
  const sendSeed = () => client?.setSampling({seed: Math.max(0, Math.trunc(Number(seed.value) || 0)) >>> 0});
  seed.addEventListener('change', sendSeed);
  applyAll.push(sendSeed);

  const lead = $<HTMLInputElement>('lead');
  if (q.has('lead')) lead.value = q.get('lead')!;
  applyAll.push(bindRange('lead', (v) => `${(v * FRAME_MS).toFixed(0)} ms`, (v) => client?.setTargetLead(v)));

  const notesOn = $<HTMLInputElement>('notes-on');
  const sendNotesMode = () => client?.setNotesMode(notesOn.checked ? 'keys' : 'masked');
  notesOn.addEventListener('change', () => {
    if (!notesOn.checked) releaseAll();
    sendNotesMode();
  });
  applyAll.push(sendNotesMode);

  const drums = $<HTMLSelectElement>('drums');
  const sendDrums = () => client?.setDrums(Number(drums.value));
  drums.addEventListener('change', sendDrums);
  applyAll.push(sendDrums);
  $('hit').addEventListener('click', () => client?.drumHit());

  $<HTMLInputElement>('profile').addEventListener('change', (e) => client?.setProfiling((e.target as HTMLInputElement).checked));
}

// ---------------------------------------------------------------------------
// Keyboard (on-screen + computer keys)

const KB_LOW = 48; // C3
const KB_HIGH = 84; // C6
const isBlack = (p: number) => [1, 3, 6, 8, 10].includes(p % 12);
const NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
const noteName = (p: number) => `${NAMES[p % 12]}${Math.floor(p / 12) - 1}`;
const keyEls = new Map<number, HTMLElement>();
const down = new Set<number>();
let octaveBase = 60;

function noteOn(p: number): void {
  if (down.has(p)) return;
  down.add(p);
  keyEls.get(p)?.classList.add('down');
  const notesOn = $<HTMLInputElement>('notes-on');
  if (!notesOn.checked) notesOn.checked = true; // noteOn switches the engine to keys mode too
  client?.noteOn(p);
}

function noteOff(p: number): void {
  if (!down.delete(p)) return;
  keyEls.get(p)?.classList.remove('down');
  client?.noteOff(p);
}

function releaseAll(): void {
  for (const p of [...down]) noteOff(p);
}

function buildKeyboard(): void {
  const kb = $('keyboard');
  const whites = [];
  for (let p = KB_LOW; p <= KB_HIGH; p++) if (!isBlack(p)) whites.push(p);
  const w = 100 / whites.length;
  let wi = 0;
  for (let p = KB_LOW; p <= KB_HIGH; p++) {
    const el = document.createElement('div');
    el.className = `key ${isBlack(p) ? 'black' : 'white'}`;
    if (isBlack(p)) {
      el.style.left = `${(wi - 0.3) * w}%`;
      el.style.width = `${0.6 * w}%`;
    } else {
      el.style.left = `${wi * w}%`;
      el.style.width = `${w}%`;
      wi++;
      if (p % 12 === 0) el.innerHTML = `<span class="label">${noteName(p)}</span>`;
    }
    el.dataset.pitch = String(p);
    el.addEventListener('pointerdown', (e) => {
      el.setPointerCapture(e.pointerId);
      noteOn(p);
    });
    el.addEventListener('pointerup', () => noteOff(p));
    el.addEventListener('pointercancel', () => noteOff(p));
    keyEls.set(p, el);
    kb.appendChild(el);
  }
  const CODES: Record<string, number> = {
    KeyA: 0, KeyW: 1, KeyS: 2, KeyE: 3, KeyD: 4, KeyF: 5, KeyT: 6, KeyG: 7, KeyY: 8, KeyH: 9,
    KeyU: 10, KeyJ: 11, KeyK: 12, KeyO: 13, KeyL: 14, KeyP: 15, Semicolon: 16,
  };
  const held = new Map<string, number>();
  const editable = (t: EventTarget | null) => t instanceof HTMLInputElement && t.type === 'number';
  window.addEventListener('keydown', (e) => {
    if (e.repeat || e.metaKey || e.ctrlKey || e.altKey || editable(e.target)) return;
    if (e.code === 'KeyZ' || e.code === 'KeyX') {
      octaveBase = Math.max(24, Math.min(96, octaveBase + (e.code === 'KeyZ' ? -12 : 12)));
      $('octave').textContent = noteName(octaveBase);
      return;
    }
    if (e.code === 'Space') {
      e.preventDefault();
      client?.drumHit();
      return;
    }
    const off = CODES[e.code];
    if (off === undefined) return;
    const p = octaveBase + off;
    if (p > 127) return;
    held.set(e.code, p);
    noteOn(p);
  });
  window.addEventListener('keyup', (e) => {
    const p = held.get(e.code);
    if (p === undefined) return;
    held.delete(e.code);
    noteOff(p);
  });
  window.addEventListener('blur', () => {
    held.clear();
    releaseAll();
  });
  $('octave').textContent = noteName(octaveBase);
}

// ---------------------------------------------------------------------------
// Load / transport

function onProgress(p: EngineLoadProgress): void {
  const frac = p.totalBytes ? p.loadedBytes / p.totalBytes : 0;
  $('bar').style.width = `${(frac * 100).toFixed(1)}%`;
  const phase = {manifest: 'Reading manifests', depthformer: 'Loading Depthformer', codec: 'Loading codec', build: 'Compiling shaders', ready: 'Ready'}[p.phase];
  const cached = p.cachedBytes ? `, ${fmtBytes(p.cachedBytes)} from cache` : '';
  $('load-status').textContent = `${phase}: ${fmtBytes(p.loadedBytes)} / ${fmtBytes(p.totalBytes)}${cached}`;
}

async function load(): Promise<void> {
  const btn = $<HTMLButtonElement>('load');
  btn.disabled = true;
  $<HTMLSelectElement>('variant').disabled = true;
  state.phase = 'loading';
  const variant = $<HTMLSelectElement>('variant').value as WeightsVariant;
  $<HTMLSelectElement>('tuning-src').disabled = true;
  client = EngineClient.create({worker: q.get('worker') !== '0'});
  client.onError = (m) => {
    showError(`Engine error: ${m}`);
    // A GPU error stops generation (the engine refuses to return invalid audio).
    if (/^GPU /.test(m) && state.phase === 'running') stop();
  };
  client.onStatus = onStatus;
  const t0 = performance.now();
  try {
    const modelBaseUrl = q.get('models') ?? undefined;
    const prefer = (q.get('tuning') ?? $<HTMLSelectElement>('tuning-src').value) as 'auto' | 'stored' | 'file' | 'none';
    let found: Awaited<ReturnType<typeof findTuning>> = {tuning: null, from: 'none'};
    try {
      found = await findTuning({modelBaseUrl, prefer});
    } catch (e) {
      showError(`Ignoring the saved tuning: ${e instanceof Error ? e.message : String(e)}`);
    }
    state.tuning = {from: found.from, description: describeTuning(found.tuning), tuning: found.tuning};
    $('tuning-status').textContent = `Tuning: ${state.tuning.description}${found.from !== 'none' ? ` (from ${found.from === 'file' ? 'models/…/tuning.json' : 'this browser'})` : ''}`;
    const pipeline = q.get('pipeline');
    const ready = await client.load({
      variant,
      modelBaseUrl,
      tuning: found.tuning ?? undefined,
      ...(pipeline === 'fused' || pipeline === 'reference' ? {pipeline} : {}),
    }, onProgress);
    state.ready = ready;
    state.phase = 'ready';
    const i = ready.info;
    $('load-status').textContent = `Loaded ${variant} in ${((performance.now() - t0) / 1000).toFixed(1)} s · ` +
      `${i.dispatchesPerFrame} dispatches / frame in 1 submit (Depthformer ${i.pipeline}, ${i.depthformerWeights}; codec ${i.codecWeights}) · engine thread: ${ready.thread}`;
    $('bar').style.width = '100%';
    for (const f of applyAll) f();
    for (const id of ['start', 'reset']) $<HTMLButtonElement>(id).disabled = false;
  } catch (e) {
    state.phase = 'error';
    showError(`Loading failed: ${e instanceof Error ? e.message : String(e)}`);
    // The worker may hold a half-initialized device; start from a fresh one.
    void client?.destroy().catch(() => {});
    client = null;
    btn.disabled = false;
    $<HTMLSelectElement>('variant').disabled = false;
    $<HTMLSelectElement>('tuning-src').disabled = false;
  }
}

async function start(): Promise<void> {
  if (!client) return;
  try {
    if (!player) {
      const startFrames = Number(q.get('startFrames') ?? 3);
      player = await AudioPlayer.create({startFrames, forcePort: q.get('port') === '1'});
      state.transport = player.transport;
      player.onStats = onPlayerStats;
      player.setGain(state.ready?.info.outputGain ?? 0.5);
      client.attachPlayer(player);
      $('env').textContent += ` · audio ${player.context.sampleRate} Hz via ${player.transport}`;
    }
    client.start(Number($<HTMLInputElement>('lead').value));
    await player.start();
    state.phase = 'running';
    $<HTMLButtonElement>('start').disabled = true;
    $<HTMLButtonElement>('stop').disabled = false;
  } catch (e) {
    showError(`Could not start audio: ${e instanceof Error ? e.message : String(e)}`);
  }
}

function stop(): void {
  client?.stop();
  player?.stop();
  state.phase = 'stopped';
  $<HTMLButtonElement>('start').disabled = false;
  $<HTMLButtonElement>('stop').disabled = true;
}

// ---------------------------------------------------------------------------
// Metrics

function onStatus(s: HostStatus): void {
  state.status = s;
  const e = s.engine;
  if (s.last) state.framesSeen = Math.max(state.framesSeen, s.last.index + 1);
  $('m-ms').textContent = e.framesGenerated ? e.msPerFrame.toFixed(e.msPerFrame < 100 ? 1 : 0) : '–';
  const rtf = $('m-rtf');
  rtf.textContent = e.framesGenerated ? `${e.realtimeFactor < 0.1 ? e.realtimeFactor.toFixed(4) : e.realtimeFactor.toFixed(2)}×` : '–';
  rtf.className = e.framesGenerated ? (e.realtimeFactor >= 1 ? 'good' : 'bad') : '';
  $('m-frames').textContent = `${e.framesGenerated}`;
  $('m-lat').textContent = e.framesGenerated ? `${e.latencyMs.toFixed(0)} ms` : '–';
  if (s.gpu) {
    $('m-gpu').textContent = s.gpu.mode === 'timestamp'
      ? `GPU: Depthformer ${s.gpu.depthformerMs.toFixed(2)} ms + codec ${s.gpu.codecMs.toFixed(2)} ms = ${s.gpu.totalMs.toFixed(2)} ms / frame`
      : `GPU timestamps unavailable; wall ${s.gpu.totalMs.toFixed(1)} ms / frame`;
  }
  if (s.last) {
    $('m-tokens').textContent = `frame ${s.last.index}: tokens ${s.last.tokens?.join(' ') ?? '-'} · rms ${s.last.rms.toFixed(3)}`;
  }
}

function onPlayerStats(p: PlayerStats): void {
  state.player = p;
  state.peakSinceStart = Math.max(state.peakSinceStart, p.peak);
  const ms = (n: number) => (n / SAMPLE_RATE) * 1000;
  $('m-lead').textContent = `${ms(p.bufferedSamples).toFixed(0)} ms`;
  const u = $('m-under');
  u.textContent = p.underruns ? `${p.underruns} (${(ms(p.starvedSamples) / 1000).toFixed(1)} s)` : '0';
  u.className = p.underruns ? 'bad' : 'good';
  $('m-state').textContent = p.state;
  $('m-level').textContent = p.state === 'playing' ? `${(20 * Math.log10(Math.max(p.peak, 1e-6))).toFixed(0)} dBFS` : '–';
}

// ---------------------------------------------------------------------------

async function main(): Promise<void> {
  try {
    styles = ((await (await fetch('/demo/styles.json')).json()) as {styles: StyleEntry[]}).styles;
  } catch (e) {
    showError(`Could not load styles.json: ${e}`);
  }
  setupControls();
  buildKeyboard();
  const v = q.get('variant');
  if (v && (WEIGHTS_VARIANTS as readonly string[]).includes(v)) $<HTMLSelectElement>('variant').value = v;
  window.addEventListener('unhandledrejection', (e) => showError(`Unhandled error: ${e.reason instanceof Error ? e.reason.message : String(e.reason)}`));
  $('load').addEventListener('click', () => void load());
  $('start').addEventListener('click', () => void start());
  $('stop').addEventListener('click', stop);
  $('reset').addEventListener('click', () => client?.reset());
  if (!(await checkWebGpu())) return;
  state.phase = 'idle';
  if (q.get('autoload') === '1') void load();
}

void main();
