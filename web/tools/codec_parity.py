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

"""Checks codec_golden.py against the JAX streaming decode path.

Usage (after codec_export.py and codec_make_testdata.py):
  python web/tools/codec_parity.py

Reference: the SpectroStream module of magenta_rt/jax/spectrostream.py built
from the same config as MagentaRTSystem (float32 params, float32 compute,
which is the system's default for the codec), stepped frame by frame with
`codes_to_waveform_layer.step` (= quantizer.codes_to_embeddings_layer ->
decoder -> inverse_stft, the same layer objects the system's sampler steps),
followed by system._float_samples_to_int16. Weights come from the checkpoint;
the golden model reads only the web bundle.

Streams checked:
  long:   tokens of web/testdata/codec_long (75 system-sampled frames + 25
          random frames), from the initial state.
  random: 60 frames of uniformly random tokens (separate seed), from the
          initial state.
Also reports: float16-weight bundle vs float32 (golden), and the layer-mode
(offline) decode vs the streamed decode (latency check: 1920 samples).
"""

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bundle  # pylint: disable=g-import-not-at-top
import codec_golden  # pylint: disable=g-import-not-at-top

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def snr_db(ref, test):
  ref = ref.astype(np.float64)
  err = test.astype(np.float64) - ref
  return 10 * np.log10(np.sum(ref**2) / max(np.sum(err**2), 1e-300))


class JaxCodec:
  """The JAX float32 streaming decode path (codes -> float waveform)."""

  def __init__(self):
    import flax.traverse_util as flaxtu  # pylint: disable=g-import-not-at-top
    import jax  # pylint: disable=g-import-not-at-top
    import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
    from safetensors import safe_open  # pylint: disable=g-import-not-at-top
    import sequence_layers.jax as sl  # pylint: disable=g-import-not-at-top
    from magenta_rt import paths  # pylint: disable=g-import-not-at-top
    # pylint: disable-next=g-import-not-at-top
    from magenta_rt.jax import spectrostream
    from magenta_rt.jax import system  # pylint: disable=g-import-not-at-top

    self.jax, self.jnp, self.sl, self.system = jax, jnp, sl, system
    config = (
        spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
            rvq_truncation_level=12, use_unique_codes=False))
    assert config.compute_dtype == jnp.float32, config.compute_dtype
    assert config.param_dtype == jnp.float32, config.param_dtype
    self.model = config.make()
    prefix = 'params/soundstream/'
    flat = {}
    ckpt = paths.resolve_checkpoint('mrt2_small.safetensors')
    with safe_open(str(ckpt), 'np') as f:
      for k in f.keys():
        if k.startswith(prefix):
          flat[tuple(k[len(prefix):].split('/'))] = f.get_tensor(k)
    self.params = {'params': flaxtu.unflatten_dict(flat)}
    spec = sl.ShapeDType((12,), jnp.int32)

    def _init(module):
      return module.codes_to_waveform_layer.get_initial_state(
          1, spec, training=False)

    def _step(module, x, state):
      return module.codes_to_waveform_layer.step(x, state, training=False)

    def _layer(module, x):
      return module.codes_to_waveform_layer.layer(x, training=False)

    self._init = jax.jit(lambda p: self.model.apply(p, method=_init))
    self._step = jax.jit(
        lambda p, x, s: self.model.apply(p, x, s, method=_step))
    self._layer = jax.jit(lambda p, x: self.model.apply(p, x, method=_layer))

  def init_state(self):
    return self._init(self.params)

  def step(self, state, tokens, valid=True):
    x = self.sl.Sequence(
        self.jnp.asarray(np.asarray(tokens, np.int32).reshape(1, 1, 12)),
        self.jnp.asarray([[valid]]))
    y, state = self._step(self.params, x, state)
    return np.asarray(y.values[0]), state

  def decode(self, tokens):
    state = self.init_state()
    out = []
    for frame in tokens:
      y, state = self.step(state, frame)
      out.append(y)
    return np.stack(out)

  def layer(self, tokens):
    x = self.sl.Sequence.from_values(
        self.jnp.asarray(np.asarray(tokens, np.int32)[None]))
    return np.asarray(self._layer(self.params, x).values[0])

  def to_int16(self, audio):
    # pylint: disable-next=protected-access
    to_int16 = self.system._float_samples_to_int16
    return np.asarray(to_int16(self.jnp.asarray(audio)))


def golden_decode(weights, tokens):
  state = codec_golden.init_state(weights)
  out = []
  for frame in tokens:
    a, state, _ = codec_golden.step(weights, state, frame)
    out.append(a)
  return np.stack(out)


def report(name, ref, test, ref16=None, test16=None):
  diff = np.abs(ref.astype(np.float64) - test)
  line = (f'{name}: max|diff| {diff.max():.3e}  rms|diff| '
          f'{np.sqrt(np.mean(diff**2)):.3e}  ref rms '
          f'{np.sqrt(np.mean(ref.astype(np.float64)**2)):.3e}  SNR '
          f'{snr_db(ref, test):.1f} dB')
  if ref16 is not None:
    d16 = np.abs(ref16.astype(np.int32) - test16.astype(np.int32))
    line += (f'  int16 max {d16.max()} LSB ({np.count_nonzero(d16)}/'
             f'{d16.size} differ)')
  print(line)


def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('--random-frames', type=int, default=60)
  parser.add_argument('--seed', type=int, default=99)
  args = parser.parse_args()

  models = REPO_ROOT / 'web/models/mrt2_small'
  testdata = bundle.Bundle(REPO_ROOT / 'web/testdata/codec_long')
  long_tokens = np.asarray(testdata['tokens'])
  num_real = testdata.meta['token_source']['frames_real'][1]
  rand_tokens = np.random.default_rng(args.seed).integers(
      0, 1024, size=(args.random_frames, 12))

  jc = JaxCodec()
  w32 = codec_golden.Weights(models / 'codec')
  for name, tokens in (('long', long_tokens), ('random', rand_tokens)):
    ref = jc.decode(tokens)
    gold = golden_decode(w32, tokens)
    ref16 = jc.to_int16(ref)
    gold16 = codec_golden.float_to_int16(gold)
    print(f'--- stream "{name}" ({len(tokens)} frames) golden f32 vs JAX f32')
    report('  all frames', ref, gold, ref16, gold16)
    if name == 'long':
      report(f'  real [0,{num_real})', ref[:num_real], gold[:num_real],
             ref16[:num_real], gold16[:num_real])
      report(f'  random [{num_real},{len(tokens)})', ref[num_real:],
             gold[num_real:], ref16[num_real:], gold16[num_real:])
      stored = np.asarray(testdata['audio'])
      report('  testdata audio vs JAX', ref, stored)
      worst = np.abs(ref - gold).max(axis=(1, 2))
      print(f'  per-frame max|diff|: first 4 {worst[:4]}, max '
            f'{worst.max():.3e} at frame {worst.argmax()}')
    if name == 'random':
      # Float16 weights through the golden model.
      w16 = codec_golden.Weights(models / 'codec_f16')
      g16 = golden_decode(w16, tokens)
      print('--- float16-weight bundle vs float32 bundle (golden, random)')
      report('  ', gold, g16, gold16, codec_golden.float_to_int16(g16))
      del w16
      g16 = golden_decode(codec_golden.Weights(models / 'codec_f16'),
                          long_tokens[:num_real])
      print('--- float16-weight bundle vs float32 bundle (golden, real)')
      gr = golden_decode(w32, long_tokens[:num_real])
      report('  ', gr, g16)

  # Offline (layer) decode vs streaming: expect a 1920-sample shift.
  tokens = long_tokens[:20]
  offline = jc.layer(tokens)
  streamed = jc.decode(tokens).reshape(-1, 2)
  shift = 1920
  n = min(len(offline), len(streamed) - shift)
  print('--- JAX layer() vs step(): offline length', len(offline),
        'streamed length', len(streamed))
  report(f'  offline[:{n}] vs streamed[{shift}:{shift + n}]', offline[:n],
         streamed[shift:shift + n])
  print(f'  streamed[:1920] max |x| = {np.abs(streamed[:1920]).max():.3e}')


if __name__ == '__main__':
  main()
