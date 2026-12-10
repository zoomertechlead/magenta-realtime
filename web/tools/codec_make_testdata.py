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

"""Writes golden test vectors for the codec (SpectroStream decoder) port.

Usage (after codec_export.py):
  python web/tools/codec_make_testdata.py

Produces two bundles (see bundle.py) under web/testdata/:

codec_long/  one continuous stream, decoded from the initial state:
  frames [0, 75) realistic tokens sampled by the JAX MagentaRTSystem
  (mrt2_small, MusicCoCa style tokens of the repo's parity test, default
  temperature/top-k/CFG), then frames [75, 100) uniformly random tokens.
    tokens               [100, 12] int32
    audio                [100, 1920, 2] float32   golden (codec_golden.py)
    audio_int16          [100, 1920, 2] int16     golden int16 conversion
    audio_int16_system   [75, 1920, 2] int16      what the JAX system itself
                                                  output for frames [0, 75)

codec_short/  the first 6 frames of the same stream, plus for frames 0..2
  the output of every layer and the full state after the step, so a porter
  can bisect a mismatch and test single steps from a non-trivial state:
    tokens, audio, audio_int16                 as above, 6 frames
    f{i}/{layer}         layer outputs of step i (names: codec_golden.step)
    state_after/f{i}/{state name}   state after step i (meta['state'] names
                                    of the model bundle)

All float vectors come from the golden NumPy model run on the float32 web
bundle; codec_parity.py checks that model against the JAX streaming path.
"""

import argparse
import gc
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bundle  # pylint: disable=g-import-not-at-top
import codec_golden  # pylint: disable=g-import-not-at-top

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TESTDATA = REPO_ROOT / 'web/testdata'
# MusicCoCa tokens used by tests/test_bitlevel_parity.py.
MUSICCOCA = [660, 1016, 295, 206, 857, 841, 391, 857, 619, 70, 401, 22]


def generate_system_tokens(num_frames):
  """Runs MagentaRTSystem and returns (codec tokens [N, 12], int16 audio).

  The tokens are the depthformer samples after convert_from_unique_codes,
  i.e. exactly what the system feeds into the codec. They are captured from
  the same streaming step the system runs (MagentaRTSampler.step_with_emits).
  """
  import jax  # pylint: disable=g-import-not-at-top
  import sequence_layers.jax as sl  # pylint: disable=g-import-not-at-top
  from magenta_rt.jax import system  # pylint: disable=g-import-not-at-top

  mrt = system.MagentaRTSystem(size='mrt2_small', style_model=object())
  sampler = mrt._sampler  # pylint: disable=protected-access
  # pylint: disable=protected-access
  block, constants = mrt._build_conditioning({'mulan_tokens_25hz': MUSICCOCA})
  # pylint: enable=protected-access
  rngs = {'params': jax.random.PRNGKey(42), 'random': jax.random.PRNGKey(0)}

  def capture(mdl, method_name):
    # The convert_from_unique_codes Lambda is the sampler's layers[1].
    return (method_name == 'step' and isinstance(mdl, sl.Lambda)
            and mdl.scope.path == ('layers_1',))

  @jax.jit
  def step(params, x, constants, state):
    (y, state, _), inter = sampler.apply(
        params, x=x, state=state, constants=constants, training=False,
        rngs=rngs, method=sampler.step_with_emits,
        capture_intermediates=capture)
    tokens = inter['intermediates']['layers_1']['step'][0][0].values
    return y.values, state, tokens

  params = mrt._params  # pylint: disable=protected-access
  state = mrt._jit_init_state(params, {})  # pylint: disable=protected-access
  tokens, audio = [], []
  t0 = time.time()
  for _ in range(num_frames):
    y, state, tok = step(params, block, constants, state)
    tokens.append(np.asarray(tok).reshape(-1))
    audio.append(np.asarray(y)[0])
  print(f'System: {num_frames} frames in {time.time() - t0:.1f}s')
  del mrt, params, state
  gc.collect()
  return (np.stack(tokens).astype(np.int32),
          np.stack(audio).astype(np.int16))


def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('--weights', default=str(codec_golden.DEFAULT_BUNDLE))
  parser.add_argument('--real-frames', type=int, default=75)
  parser.add_argument('--random-frames', type=int, default=25)
  parser.add_argument('--short-frames', type=int, default=6)
  parser.add_argument('--intermediate-frames', type=int, default=3)
  parser.add_argument('--seed', type=int, default=1234)
  args = parser.parse_args()

  real_tokens, system_int16 = generate_system_tokens(args.real_frames)
  rng = np.random.default_rng(args.seed)
  random_tokens = rng.integers(
      0, 1024, size=(args.random_frames, 12)).astype(np.int32)
  tokens = np.concatenate([real_tokens, random_tokens])

  weights = codec_golden.Weights(args.weights)
  state = codec_golden.init_state(weights)
  audio, inters, states = [], [], []
  t0 = time.time()
  for i, frame in enumerate(tokens):
    a, state, inter = codec_golden.step(weights, state, frame)
    audio.append(a)
    if i < args.intermediate_frames:
      inters.append(inter)
      states.append(state)
  print(f'Golden: {len(tokens)} frames in {time.time() - t0:.1f}s')
  audio = np.stack(audio)
  audio_int16 = codec_golden.float_to_int16(audio)
  sys_diff = np.abs(audio_int16[:args.real_frames].astype(np.int32)
                    - system_int16.astype(np.int32))
  print(f'Golden int16 vs JAX system int16 (frames 0..{args.real_frames}): '
        f'max |diff| = {sys_diff.max()} LSB, '
        f'{np.count_nonzero(sys_diff)} of {sys_diff.size} samples differ')

  common = {
      'weights_bundle': pathlib.Path(args.weights).name,
      'weights_meta_source': weights.meta['source'],
      'producer': 'web/tools/codec_make_testdata.py',
      'golden': 'web/tools/codec_golden.py (float32 compute)',
      'sample_rate': weights.meta['sample_rate'],
      'samples_per_frame': weights.meta['samples_per_frame'],
      'token_source': {
          'frames_real': [0, args.real_frames],
          'real': ('MagentaRTSystem(size="mrt2_small") streaming from its '
                   'initial state, conditioning {"mulan_tokens_25hz": '
                   f'{MUSICCOCA}}}, temperature 1.3, top_k 40, cfg '
                   'musiccoca=3 notes=1 drums=1, rng PRNGKey(0); tokens '
                   'captured after convert_from_unique_codes'),
          'frames_random': [args.real_frames, len(tokens)],
          'random': f'numpy default_rng({args.seed}).integers(0, 1024)',
      },
      'state_at_start': 'codec_golden.init_state (zeros, countdown 4)',
      'int16_vs_system_max_lsb': int(sys_diff.max()),
  }

  long_dir = TESTDATA / 'codec_long'
  with bundle.BundleWriter(long_dir, meta=dict(common, name='codec_long')) as w:
    w.add('tokens', tokens)
    w.add('audio', audio.astype(np.float32))
    w.add('audio_int16', audio_int16)
    w.add('audio_int16_system', system_int16)
  print(f'Wrote {long_dir}')

  n = args.short_frames
  short_meta = dict(common, name='codec_short',
                    intermediate_frames=args.intermediate_frames,
                    intermediate_names=list(inters[0]),
                    state_names=list(states[0]))
  short_meta['token_source'] = dict(
      common['token_source'], frames_real=[0, min(n, args.real_frames)],
      note=f'first {n} frames of codec_long')
  if n <= args.real_frames:
    del short_meta['token_source']['frames_random']
    del short_meta['token_source']['random']
  short_meta['intermediate_notes'] = {
      'output': 'decoder output spectra BEFORE the lookahead zeroing '
                '(in step 0 all 4 frames are then zeroed)',
      'istft_frames': 'windowed iSTFT frames AFTER the lookahead zeroing',
      'shapes': '[G, T, F, C] per codec_golden.py; rvq is [256]',
  }
  short_dir = TESTDATA / 'codec_short'
  with bundle.BundleWriter(short_dir, meta=short_meta) as w:
    w.add('tokens', tokens[:n])
    w.add('audio', audio[:n].astype(np.float32))
    w.add('audio_int16', audio_int16[:n])
    for i, (inter, st) in enumerate(zip(inters, states)):
      for name, value in inter.items():
        w.add(f'f{i}/{name}', np.asarray(value, np.float32))
      for name, value in st.items():
        w.add(f'state_after/f{i}/{name}', np.asarray(value))
  print(f'Wrote {short_dir}')


if __name__ == '__main__':
  main()
