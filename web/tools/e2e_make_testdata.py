# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end golden vectors: conditioning -> tokens -> audio.

Usage (after depthformer_export.py [--dtype q8] and codec_export.py):
  python web/tools/e2e_make_testdata.py [--frames_long 48] [--variants f32,f16,q8]
                                        [--kinds short,long]

Composes the two NumPy golden models exactly as the WebGPU engine composes
its two plans: each frame, `depthformer_golden.step` samples 12 unique token
ids with the counter-hash sampler (free running, no teacher forcing), they
are converted to codec indices and `codec_golden.step` decodes them into
1920 x 2 samples. Both models carry their streaming state across frames.

Writes, for each weight variant (compute is float32 in all of them, so each
variant's vectors are what the WebGPU engine must produce from its bundles):

  f32  depthformer/     + codec/       the float32 bundles
  f16  depthformer_f16/ + codec_f16/   the float16 bundles
  q8   depthformer_q8/  + codec_f16/   8-bit Depthformer matrices (dequantized
                                       exactly by depthformer_golden.Weights)
                                       with the float16 codec, the pairing
                                       MagentaEngine uses for variant 'q8'

  e2e_short_{f32,f16,q8}/  5 frames, conditioning + sampling change at frame 3
  e2e_long_{f32,f16,q8}/   --frames_long frames (> 41-frame attention horizon),
                           changes at frames 3, 20 and 36

Tensors (frames on axis 0):
  style        int32 [F, 12]    raw MusicCoCa tokens (-1 = masked)
  notes        int32 [F, 128]   pianoroll states (-1 masked, 0 off, 1 held,
                                2 onset)
  drums        int32 [F]        -1 masked, 0 none, 1 hit
  cfg          float32 [F, 3]   CFG scales (musiccoca, notes, drums)
  temperature  float32 [F]
  top_k        int32 [F]
  cond         int32 [F, 144]   model conditioning ids (build_cond_tokens)
  tokens       int32 [F, 12]    unique token ids
  codec_tokens int32 [F, 12]    codec indices
  audio        float32 [F, 1920, 2]
  logits       float32 [F, 12, 1024] soft-capped logits each draw saw (for
               the graded parity check, src/engine/parity.ts: on another
               GPU it teacher-forces these tokens and compares logits)
meta: seed, variant, bundle paths, change frames, per-segment descriptions.
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bundle  # pylint: disable=g-import-not-at-top
import codec_golden  # pylint: disable=g-import-not-at-top
import depthformer_golden  # pylint: disable=g-import-not-at-top

_WEB = pathlib.Path(__file__).resolve().parents[1]
_MODELS = _WEB / 'models/mrt2_small'
_OUT = _WEB / 'testdata'
SEED = 1234

VARIANTS = {
    'f32': (_MODELS / 'depthformer', _MODELS / 'codec'),
    'f16': (_MODELS / 'depthformer_f16', _MODELS / 'codec_f16'),
    # The codec has no 8-bit export; q8 is the lowest-traffic variant, so it
    # pairs with the f16 codec (half the f32 codec's weight reads).
    'q8': (_MODELS / 'depthformer_q8', _MODELS / 'codec_f16'),
}


def load_styles():
  for path in (_WEB / 'demo/styles.json', _WEB / 'models/styles.json'):
    if path.exists():
      styles = json.loads(path.read_text())['styles']
      return {s['prompt']: s['tokens'] for s in styles}
  raise FileNotFoundError('styles.json (web/demo/ or web/models/)')


def notes_state(onsets=(), held=(), masked=False):
  if masked:
    return [-1] * 128
  n = [0] * 128
  for p in held:
    n[p] = 1
  for p in onsets:
    n[p] = 2
  return n


def schedule(num_frames, styles):
  """Per-frame raw conditioning and sampling parameters."""
  chord_c = (48, 52, 55, 60)
  chord_am = (45, 48, 52, 57)
  segments = [
      (0, 'Disco Funk, C chord (onset f0, held), kick f0, cfg 3/1/1, '
          'T 1.3 k 40'),
      (3, 'Jazz Fusion, notes masked, drums masked, cfg 4/0/2, T 1.0 k 20'),
      (20, 'Ambient, Am chord (onset f20, held) + melody, drums none, '
           'cfg 2/2/1, T 1.1 k 64'),
      (36, 'Synthpop, notes masked, hat every 4 frames, cfg 5/1/3, '
           'T 1.3 k 40'),
  ]
  rows = []
  for f in range(num_frames):
    if f < 3:
      notes = notes_state(onsets=chord_c if f == 0 else (),
                          held=chord_c if f > 0 else ())
      rows.append(dict(style=styles['Disco Funk'], notes=notes,
                       drums=1 if f == 0 else 0, cfg=(3.0, 1.0, 1.0),
                       temperature=1.3, top_k=40))
    elif f < 20:
      rows.append(dict(style=styles['Jazz Fusion'],
                       notes=notes_state(masked=True), drums=-1,
                       cfg=(4.0, 0.0, 2.0), temperature=1.0, top_k=20))
    elif f < 36:
      mel = 69 + (f % 4) * 2  # a new melody note (onset) every frame
      onsets = (chord_am if f == 20 else ()) + (mel,)
      held = chord_am if f > 20 else ()
      rows.append(dict(style=styles['Ambient'],
                       notes=notes_state(onsets=onsets, held=held), drums=0,
                       cfg=(2.0, 2.0, 1.0), temperature=1.1, top_k=64))
    else:
      rows.append(dict(style=styles['Synthpop'],
                       notes=notes_state(masked=True),
                       drums=1 if f % 4 == 0 else 0, cfg=(5.0, 1.0, 3.0),
                       temperature=1.3, top_k=40))
  changes = [s for s, _ in segments if 0 < s < num_frames]
  desc = [d for s, d in segments if s < num_frames]
  return rows, changes, desc


def run(variant, rows):
  df_dir, codec_dir = VARIANTS[variant]
  dw = depthformer_golden.Weights(df_dir)
  cw = codec_golden.Weights(codec_dir)
  dstate = depthformer_golden.init_state(dw)
  cstate = codec_golden.init_state(cw)
  out = {k: [] for k in ('cond', 'tokens', 'codec_tokens', 'audio', 'logits')}
  t0 = time.time()
  for r in rows:
    cond = depthformer_golden.build_cond_tokens(
        style=r['style'], notes=r['notes'], drums=r['drums'],
        cfg_musiccoca=r['cfg'][0], cfg_notes=r['cfg'][1],
        cfg_drums=r['cfg'][2])
    tokens, dstate, inter = depthformer_golden.step(
        dw, dstate, cond, temperature=r['temperature'], top_k=r['top_k'],
        seed=SEED)
    codes = depthformer_golden.to_codec_indices(tokens, dw.meta)
    audio, cstate, _ = codec_golden.step(cw, cstate, codes)
    out['cond'].append(cond)
    out['tokens'].append(tokens)
    out['codec_tokens'].append(codes)
    out['audio'].append(audio.astype(np.float32))
    out['logits'].append(inter['logits'].astype(np.float32))
  dt = time.time() - t0
  return {k: np.stack(v) for k, v in out.items()}, dt, df_dir, codec_dir


def write(name, variant, rows, changes, desc):
  res, dt, df_dir, codec_dir = run(variant, rows)
  n = len(rows)
  rms = float(np.sqrt(np.mean(res['audio'][1:].astype(np.float64)**2)))
  meta = {
      'name': name,
      'producer': 'web/tools/e2e_make_testdata.py',
      'variant': variant,
      'depthformer_bundle': str(df_dir.relative_to(_WEB)),
      'codec_bundle': str(codec_dir.relative_to(_WEB)),
      'num_frames': n,
      'seed': SEED,
      'changes_at': changes,
      'segments': desc,
      'audio_rms_after_frame0': rms,
      'golden_seconds': dt,
  }
  with bundle.BundleWriter(_OUT / name, meta=meta) as wr:
    wr.add('style', np.array([r['style'] for r in rows], np.int32))
    wr.add('notes', np.array([r['notes'] for r in rows], np.int32))
    wr.add('drums', np.array([r['drums'] for r in rows], np.int32))
    wr.add('cfg', np.array([r['cfg'] for r in rows], np.float32))
    wr.add('temperature',
           np.array([r['temperature'] for r in rows], np.float32))
    wr.add('top_k', np.array([r['top_k'] for r in rows], np.int32))
    wr.add('cond', res['cond'].astype(np.int32))
    wr.add('tokens', res['tokens'].astype(np.int32))
    wr.add('codec_tokens', res['codec_tokens'].astype(np.int32))
    wr.add('audio', res['audio'])
    wr.add('logits', res['logits'])
  print(f'{name}: {n} frames in {dt:.1f} s, audio rms (frames 1+) {rms:.4f}, '
        f'frame-0 max |audio| {np.abs(res["audio"][0]).max():.1e}')
  return res


def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('--frames_short', type=int, default=5)
  parser.add_argument('--frames_long', type=int, default=48)
  parser.add_argument('--variants', default='f32,f16,q8')
  parser.add_argument('--kinds', default='short,long',
                      help='short (5 frames, for the tests and the model '
                      'benchmark parity check) and/or long (slow tests)')
  args = parser.parse_args()
  styles = load_styles()
  results = {}
  for variant in args.variants.split(','):
    for kind, n in (('short', args.frames_short), ('long', args.frames_long)):
      if kind not in args.kinds.split(','):
        continue
      rows, changes, desc = schedule(n, styles)
      results[(variant, kind)] = write(f'e2e_{kind}_{variant}', variant, rows,
                                       changes, desc)
  for other in ('f16', 'q8'):
    if ('f32', 'long') not in results or (other, 'long') not in results:
      continue
    a = results[('f32', 'long')]['tokens']
    b = results[(other, 'long')]['tokens']
    same = np.all(a == b, axis=1)
    first = int(np.argmin(same)) if not same.all() else len(same)
    print(f'{other} vs f32 golden tokens identical for the first {first} '
          'frames (sampling amplifies weight rounding; expected to diverge)')


if __name__ == '__main__':
  main()
