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

// npm run demo:check [-- --frames=4 --port --main-thread --variant=q8|f16|f32
//                       --tuning=auto|none --screenshot=/path/shot.png --headed]
// Drives demo/index.html in headless Chromium: loads the model, starts
// playback, checks that audio reaches the AudioWorklet and is non-silent
// after frame 0, changes the style and presses a key and checks that the
// next frames' conditioning ids reflect both, then stops. Prints the
// metrics; exits 1 on any failure. --port forces the MessagePort audio
// transport; --main-thread runs the engine without a Worker.

import {buildAll, WEB} from './build.mjs';
import {serve} from './server.mjs';
import {launchBrowser} from './browser.mjs';

const args = process.argv.slice(2);
const arg = (name, def) => args.find((a) => a.startsWith(`--${name}=`))?.split('=').slice(1).join('=') ?? def;
const FRAMES = Number(arg('frames', '4'));
const shot = arg('screenshot', '');
const q = new URLSearchParams({startFrames: '1', lead: '3', variant: arg('variant', 'f16'), tuning: arg('tuning', 'auto')});
if (args.includes('--port')) q.set('port', '1');
if (args.includes('--main-thread')) q.set('worker', '0');

const t0 = Date.now();
const log = (s) => console.log(`[${((Date.now() - t0) / 1000).toFixed(0).padStart(4)} s] ${s}`);
const failures = [];
const check = (ok, what) => {
  log(`${ok ? 'ok  ' : 'FAIL'} ${what}`);
  if (!ok) failures.push(what);
};

await buildAll();
const {server, url} = await serve(WEB);
const browser = await launchBrowser({headed: args.includes('--headed')});
try {
  const ctx = await browser.newContext({deviceScaleFactor: 2, viewport: {width: 1120, height: 1000}});
  const page = await ctx.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(`page error: ${e.message}`));
  // An absent models/.../tuning.json is expected (404); every other HTTP
  // error is reported with its URL by the response handler, so Chromium's
  // URL-less "Failed to load resource" console line is not counted twice.
  const optional404 = (u) => /\/tuning\.json$/.test(new URL(u).pathname);
  page.on('console', (m) => m.type() === 'error' && !/^Failed to load resource/.test(m.text()) && errors.push(`console error: ${m.text()}`));
  page.on('requestfailed', (r) => errors.push(`request failed: ${r.url()}`));
  page.on('response', (r) => r.status() >= 400 && !(r.status() === 404 && optional404(r.url())) && errors.push(`HTTP ${r.status()} ${r.url()}`));
  const demo = () => page.evaluate(() => {
    const d = window.__mrtDemo;
    return {phase: d.phase, ready: d.ready, status: d.status, player: d.player, peak: d.peakSinceStart, errors: d.errors, transport: d.transport, tuning: d.tuning};
  });
  const waitFor = async (pred, what, timeoutS) => {
    const end = Date.now() + timeoutS * 1000;
    for (;;) {
      const d = await demo();
      if (d.errors.length) throw new Error(`demo error while waiting for ${what}: ${d.errors.join('; ')}`);
      if (pred(d)) return d;
      if (Date.now() > end) throw new Error(`timeout waiting for ${what}; last state ${JSON.stringify({phase: d.phase, player: d.player, last: d.status?.last})}`);
      await new Promise((r) => setTimeout(r, 500));
    }
  };

  await page.goto(`${url}/demo/?${q}`);
  let d = await waitFor((x) => x.phase !== 'init', 'WebGPU check', 30);
  check(d.phase === 'idle', `WebGPU available (phase ${d.phase}); env: ${await page.locator('#env').textContent()}`);
  check(await page.evaluate(() => crossOriginIsolated), 'page is cross-origin isolated (COOP/COEP)');
  await page.click('#load');
  d = await waitFor((x) => x.phase === 'ready', 'model load', 600);
  log(`loaded: ${await page.locator('#load-status').textContent()}`);
  log(`${await page.locator('#tuning-status').textContent()}`);
  check(d.ready.info.variant === q.get('variant'), `variant ${d.ready.info.variant} loaded (Depthformer ${d.ready.info.depthformerWeights}, ${d.ready.info.pipeline})`);
  check(!!d.tuning, `tuning resolved before load (from ${d.tuning?.from})`);
  check(d.ready.limits !== undefined, `engine device created with minimal limits (raised: ${JSON.stringify(d.ready.limits)})`);
  check(d.ready.thread === (q.get('worker') === '0' ? 'main' : 'worker'), `engine runs on the ${d.ready.thread} thread`);

  await page.click('#start');
  d = await waitFor((x) => x.player && x.player.playedSamples > 0, 'first samples played', 600);
  check(true, `samples reach the AudioWorklet via ${d.transport} (played ${d.player.playedSamples})`);
  d = await waitFor((x) => (x.status?.last?.index ?? -1) >= 1 && x.peak > 0, 'non-silent audio after frame 0', 600);
  check(d.peak > 0.001, `non-silent audio at the worklet after frame 0 (peak ${d.peak.toFixed(3)}, frame 1 rms ${d.status.last.rms.toFixed(3)})`);

  // Style change + note press: the conditioning of later frames must show both.
  const styleIdx = await page.evaluate(() => {
    const sel = document.getElementById('style');
    const opt = [...sel.options].find((o) => o.text === 'Jazz Fusion');
    sel.value = opt.value;
    sel.dispatchEvent(new Event('change'));
    return Number(opt.value);
  });
  const want = await page.evaluate(async (i) => (await (await fetch('/demo/styles.json')).json()).styles[i].tokens, styleIdx);
  await page.keyboard.down('KeyA'); // C4 = 60 (octave base C4)
  const pitch = 60;
  const before = d.status.last.index;
  d = await waitFor((x) => x.status?.condIds?.[12 + pitch] === 9, 'onset of the pressed key in the conditioning', 600);
  check(want.every((t, k) => d.status.condIds[k] === t + 7), 'style change reached the engine (cond ids 0-11 = Jazz Fusion tokens + 7)');
  check(true, 'key press reached the engine as an onset (pianoroll state 2)');
  d = await waitFor((x) => x.status?.condIds?.[12 + pitch] === 8, 'held state of the key on the next frame', 600);
  check(true, 'next frame has the key held (state 1)');
  await page.keyboard.up('KeyA');
  d = await waitFor((x) => (x.status?.last?.index ?? 0) >= Math.max(FRAMES - 1, before + 1), `${FRAMES} frames`, 900);
  const s = d.status;
  log(`metrics: ${s.engine.msPerFrame.toFixed(0)} ms/frame, real-time factor ${s.engine.realtimeFactor.toFixed(4)}x, ` +
    `latency ${s.engine.latencyMs.toFixed(0)} ms, frames ${s.engine.framesGenerated}`);
  log(`player: ${JSON.stringify(d.player)}`);
  const shown = await page.evaluate(() => ['m-ms', 'm-rtf', 'm-lead', 'm-under', 'm-frames', 'm-state'].map((id) => `${id}=${document.getElementById(id).textContent}`).join(' '));
  log(`page metrics: ${shown}`);
  check(!/–/.test(shown.split(' ').filter((x) => !x.startsWith('m-lead')).join(' ')), 'metrics are shown');
  check(d.player.underruns >= 1, `underruns are counted while generation is slower than real time (${d.player.underruns} underruns, ${(d.player.starvedSamples / 48000).toFixed(1)} s of inserted silence)`);
  if (shot) {
    await page.screenshot({path: shot, fullPage: true});
    log(`screenshot: ${shot}`);
  }
  await page.click('#stop');
  await new Promise((r) => setTimeout(r, 1000));
  const fatal = errors.filter((e) => !/favicon/.test(e));
  check(fatal.length === 0, `no page errors / failed requests${fatal.length ? ': ' + fatal.join('; ') : ''}`);
} catch (e) {
  failures.push(String(e));
  log(`FAIL ${e}`);
} finally {
  await browser.close();
  server.close();
}
log(failures.length ? `${failures.length} check(s) failed` : 'all checks passed');
process.exit(failures.length ? 1 : 0);
