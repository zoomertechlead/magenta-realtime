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

"""Exports the mrt2_small SpectroStream decode path as a web tensor bundle.

Usage:
  python web/tools/codec_export.py                  # both bundles below
  python web/tools/codec_export.py --dtype float32  # -> .../codec/
  python web/tools/codec_export.py --dtype float16  # -> .../codec_f16/

(output under web/models/mrt2_small/)

Reads ONLY the tensors the streaming decode path uses from the mrt2_small
checkpoint (`params/soundstream/decoder/*` and the first 12 of 64 RVQ
codebooks of `params/soundstream/quantizer/embedding`) and writes them in the
layout `codec_golden.py` (and the WGSL engine) consumes. The architecture is
documented in `codec_golden.py`; every hyperparameter the engine needs is
written to the bundle `meta` (see `build_meta`).

Why the checkpoint and not resources/spectrostream/decoder.safetensors: the
JAX system decodes with the params inside the checkpoint. The standalone
decoder file holds the same 35,684,546 decoder params (bit-identical) plus the
complete 64-level quantizer embedding (64*1024*256 = 16,777,216), which is
where its 52,461,762 count comes from. The decode path needs the decoder plus
12 codebooks (12*1024*256 = 3,145,728), i.e. 38,830,274 params.

Tensor layouts (all row-major / C-contiguous, channels fastest):
  rvq/codebooks          [12, 1024, 256]   codebooks[q, token, d]
  input/{first,b1,b2}/w  [Cin, Cout]       1x1 convs as plain matrices
  */w (3-D/4-D convs)    [kt, kf, Cin, Cout]  JAX HWIO, unchanged, unflipped.
                         A thread computing output channel `co` reads
                         w[jt, jf, ci, co]; neighbouring threads (co, co+1)
                         read neighbouring words.
  */b                    [Cout]
  istft/basis            [480, 2, 960]     inverse-rDFT basis with the iSTFT
                         synthesis window folded in: frame[n] =
                         sum_k re[k]*basis[k,0,n] + im[k]*basis[k,1,n].
  istft/window           [960]             the synthesis window alone (for
                         reference/debugging only; already in the basis).

With --dtype float16 every checkpoint tensor is stored as float16, but
istft/* stays float32 (see FLOAT32_PREFIXES); per-tensor dtypes are in the
manifest. The engine is expected to compute in float32 either way.

Nothing needs folding: SpectroStream's decoder uses no weight norm
(`global_weight_norm=False`) and no normalization layers, so the checkpoint
kernels are used as-is.
"""

import argparse
import pathlib
import sys

import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bundle  # pylint: disable=g-import-not-at-top

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CKPT_PREFIX = 'params/soundstream/'

# Hyperparameters of stft_spectrostream_40ms_generic_48khz_stereo_config()
# in magenta_rt/jax/spectrostream.py, as instantiated by MagentaRTSystem for
# mrt2_small (rvq_truncation_level=12, use_unique_codes=False). Checked
# against the checkpoint tensor shapes in `build_meta`.
SAMPLE_RATE = 48000
NUM_RVQ_LEVELS = 12  # rvq_truncation_level of mrt2_small.
CODEBOOK_SIZE = 1024
EMBED_DIM = 256
STFT_FRAME_LENGTH = 960
STFT_FRAME_STEP = 480
STFT_FFT_LENGTH = 960
NUM_BINS = 480  # keep_dc=True: bins 0..479; Nyquist bin 480 is zero.
NUM_GROUPS = 2  # channel_splits: one group per audio channel (L, R).
INPUT_BINS = 5  # num_bins / prod(freq ratios) = 480 / 96.
INPUT_CHANNELS = 512  # decoder_base_conv_depth * prod(mults) = 64 * 8.
# decoder_lookahead (1 token frame) * total time stride (2 * 2 = 4).
DECODER_LOOKAHEAD_STFT_FRAMES = 4
INT16_GAIN = 0.5  # system._float_samples_to_int16.
# Tensors kept in float32 even in a float16 bundle. The iSTFT basis is not a
# learned weight, and storing it in float16 alone costs ~20 dB of output SNR
# (measured: 42 dB vs 63 dB for all other tensors in float16), for 3.7 MB.
FLOAT32_PREFIXES = ('istft/',)

# Upsampling residual blocks, in execution order. `ckpt` is the checkpoint
# scope (decoder_{i}); stride is (time, freq); `split_before` marks where
# ParallelChannels splits the channels into NUM_GROUPS groups that share the
# following weights (channel_recombo_block=-2 => after decoder_0).
BLOCKS = (
    # name     ckpt         stride  cin   cout
    ('block0', 'decoder_0', (2, 1), 512, 1024),
    ('block1', 'decoder_1', (2, 2), 512, 256),
    ('block2', 'decoder_2', (1, 2), 256, 256),
    ('block3', 'decoder_3', (1, 2), 256, 256),
    ('block4', 'decoder_4', (1, 3), 256, 128),
    ('block5', 'decoder_5', (1, 2), 128, 128),
    ('block6', 'decoder_6', (1, 2), 128, 64),
)
OUTPUT_KERNEL = (7, 7)  # decoder_base_conv_size.


def default_checkpoint():
  from magenta_rt import paths  # pylint: disable=g-import-not-at-top
  return paths.resolve_checkpoint('mrt2_small.safetensors')


def convt_freq_pad_left(kf, sf):
  """Left padding of a 'same' transposed conv (sequence_layers semantics).

  See sequence_layers.jax.convolution.transpose_conv_explicit_padding.
  """
  pad_amount = kf + sf - 2
  if sf > kf - 1:
    return kf - 1
  return int(np.ceil(pad_amount / 2))


def istft_window():
  """iSTFT synthesis window: inverse_stft_window_fn(480, hann_window)(960).

  Periodic Hann w[n] = 0.5 - 0.5 cos(2 pi n / 960), divided by the
  overlap-summed squared window (Griffin-Lim eq. 7): with hop 480 the
  denominator is d[n] = w[n]^2 + w[(n + 480) % 960]^2.
  Computed in float64, then rounded to float32 by the caller.
  """
  n = np.arange(STFT_FRAME_LENGTH, dtype=np.float64)
  w = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / STFT_FRAME_LENGTH)
  overlaps = -(-STFT_FRAME_LENGTH // STFT_FRAME_STEP)
  sq = np.pad(w**2, (0, overlaps * STFT_FRAME_STEP - STFT_FRAME_LENGTH))
  denom = sq.reshape(overlaps, STFT_FRAME_STEP).sum(0)
  denom = np.tile(denom, overlaps)[:STFT_FRAME_LENGTH]
  return np.where(denom == 0.0, 0.0, w / denom)


def istft_basis():
  """[480, 2, 960] float64 basis: window * irfft(n=960) as a linear map.

  irfft of X[0..480] (X[480] = 0 because keep_dc pads the Nyquist bin with
  zero; Im X[0] is ignored by a real inverse FFT) is
    x[n] = (1/N) (Re X0 + 2 sum_{k=1}^{479} (Re Xk cos(2 pi k n / N)
                                            - Im Xk sin(2 pi k n / N)))
  with N = 960. basis[k, 0, n] multiplies Re Xk, basis[k, 1, n] Im Xk.
  """
  n_fft = STFT_FFT_LENGTH
  k = np.arange(NUM_BINS, dtype=np.float64)[:, None]
  n = np.arange(n_fft, dtype=np.float64)[None, :]
  phase = 2.0 * np.pi * ((k * n) % n_fft) / n_fft
  scale = np.where(k == 0, 1.0, 2.0) / n_fft
  re = scale * np.cos(phase)
  im = -scale * np.sin(phase)
  im[0] = 0.0  # Imaginary part of the DC bin is ignored.
  basis = np.stack([re, im], axis=1)  # [480, 2, 960]
  return basis * istft_window()[None, None, :]


def build_meta(dtype, checkpoint, shapes):
  """Returns the bundle meta: every hyperparameter the engine needs."""
  ops = []  # Flat op table in execution order (for cost and for the engine).

  def add_op(name, op, **kw):
    ops.append(dict(name=name, op=op, **kw))

  # --- RVQ lookup.
  add_op('rvq', 'rvq_sum', weights=['rvq/codebooks'],
         out_shape=[EMBED_DIM], macs=0, adds=NUM_RVQ_LEVELS * EMBED_DIM)
  # --- Input layer (1x1 convs on a 1x1 "image" = matrix-vector products).
  proj = INPUT_BINS * INPUT_CHANNELS
  for sub, cin in (('first', EMBED_DIM), ('b1', EMBED_DIM), ('b2', proj)):
    add_op(f'input/{sub}', 'matvec', weights=[f'input/{sub}/w',
                                              f'input/{sub}/b'],
           cin=cin, cout=proj, macs=cin * proj)
  # --- Input residual unit (two 3x3 causal convs at T=1, F=5, C=512).
  state = []
  for sub in ('conv_a', 'conv_b'):
    name = f'iru/{sub}'
    add_op(name, 'conv2d', weights=[f'{name}/w', f'{name}/b'],
           kernel=[3, 3], stride=[1, 1], groups=1,
           cin=INPUT_CHANNELS, cout=INPUT_CHANNELS, t_in=1, t_out=1,
           f_in=INPUT_BINS, f_out=INPUT_BINS, pad_f=[1, 1],
           state=f'{name}/hist',
           macs=9 * INPUT_CHANNELS**2 * INPUT_BINS)
    state.append(dict(name=f'{name}/hist',
                      shape=[1, 2, INPUT_BINS, INPUT_CHANNELS],
                      kind='conv_history'))
  # --- Upsampling residual blocks.
  t, f = 1, INPUT_BINS
  blocks_meta = []
  for name, ckpt, (st, sf), cin, cout in BLOCKS:
    groups = 1 if name == 'block0' else NUM_GROUPS
    kt, kf = max(3, 2 * st), max(3, 2 * sf)
    wshape = shapes[f'decoder/{ckpt}/conv2dtranspose_{kt}x{kf}/conv/kernel']
    assert tuple(wshape) == (kt, kf, cin, cout), (name, wshape)
    t_out, f_out = t * st, f * sf
    has_sc = cin != cout
    if has_sc:
      sc_shape = shapes[f'decoder/{ckpt}/shortcut_layer/conv1x1/conv/kernel']
      assert tuple(sc_shape) == (1, 1, cin, cout), (name, sc_shape)
    pad_f = convt_freq_pad_left(kf, sf)
    blocks_meta.append(dict(
        name=name, checkpoint_scope=ckpt, groups=groups,
        stride=[st, sf], convt_kernel=[kt, kf], conv_kernel=[3, 3],
        cin=cin, cout=cout, t_in=t, t_out=t_out, f_in=f, f_out=f_out,
        convt_pad_f_left=pad_f, shortcut_conv=has_sc))
    add_op(f'{name}/convT', 'conv2d_transpose',
           weights=[f'{name}/convT/w', f'{name}/convT/b'],
           kernel=[kt, kf], stride=[st, sf], groups=groups, cin=cin,
           cout=cout, t_in=t, t_out=t_out, f_in=f, f_out=f_out,
           pad_f_left=pad_f, state=f'{name}/convT/carry',
           macs=groups * kt * kf * cin * cout * t * f)
    state.append(dict(name=f'{name}/convT/carry',
                      shape=[groups, kt - st, f_out, cout],
                      kind='convT_carry'))
    add_op(f'{name}/conv', 'conv2d',
           weights=[f'{name}/conv/w', f'{name}/conv/b'],
           kernel=[3, 3], stride=[1, 1], groups=groups, cin=cout, cout=cout,
           t_in=t_out, t_out=t_out, f_in=f_out, f_out=f_out, pad_f=[1, 1],
           state=f'{name}/conv/hist',
           macs=groups * 9 * cout * cout * t_out * f_out)
    state.append(dict(name=f'{name}/conv/hist',
                      shape=[groups, 2, f_out, cout], kind='conv_history'))
    if has_sc:
      add_op(f'{name}/shortcut', 'conv1x1',
             weights=[f'{name}/shortcut/w', f'{name}/shortcut/b'],
             groups=groups, cin=cin, cout=cout, t_in=t, f_in=f,
             macs=groups * cin * cout * t * f)
    add_op(f'{name}/upsample', 'upsample_nearest', groups=groups,
           stride=[st, sf], channels=cout, t_in=t, f_in=f, macs=0)
    t, f = t_out, f_out
  assert f == NUM_BINS, f
  # --- Output conv.
  kt, kf = OUTPUT_KERNEL
  c_last = BLOCKS[-1][4]
  oshape = shapes['decoder/output_layer/base_conv_last/conv/kernel']
  assert tuple(oshape) == (kt, kf, c_last, 2), oshape
  add_op('output/conv', 'conv2d', weights=['output/conv/w', 'output/conv/b'],
         kernel=[kt, kf], stride=[1, 1], groups=NUM_GROUPS, cin=c_last,
         cout=2, t_in=t, t_out=t, f_in=f, f_out=f,
         pad_f=[(kf - 1) // 2, kf - 1 - (kf - 1) // 2],
         state='output/conv/hist',
         macs=NUM_GROUPS * kt * kf * c_last * 2 * t * f)
  state.append(dict(name='output/conv/hist',
                    shape=[NUM_GROUPS, kt - 1, f, c_last],
                    kind='conv_history'))
  # --- Inverse STFT.
  add_op('istft/synthesis', 'matmul', weights=['istft/basis'],
         groups=NUM_GROUPS, frames=t, cin=2 * NUM_BINS,
         cout=STFT_FRAME_LENGTH,
         macs=NUM_GROUPS * t * 2 * NUM_BINS * STFT_FRAME_LENGTH)
  add_op('istft/overlap_add', 'overlap_add', groups=NUM_GROUPS, frames=t,
         frame_length=STFT_FRAME_LENGTH, hop=STFT_FRAME_STEP,
         state='istft/ola_tail', macs=0)
  state.append(dict(
      name='istft/ola_tail',
      shape=[NUM_GROUPS, STFT_FRAME_LENGTH - STFT_FRAME_STEP],
      kind='overlap_add_tail'))
  state.append(dict(name='lookahead/countdown', shape=[], dtype='int32',
                    init=DECODER_LOOKAHEAD_STFT_FRAMES, kind='counter'))
  stft_frames_per_step = t
  samples_per_frame = stft_frames_per_step * STFT_FRAME_STEP
  for s in state:
    s.setdefault('dtype', 'float32')
    s.setdefault('init', 0)

  return {
      'model': 'mrt2_small',
      'component': 'spectrostream_decoder',
      'description': (
          'SpectroStream 40 ms 48 kHz stereo decoder, streaming: 12 RVQ '
          'tokens -> 1920 stereo samples per step. Spec: '
          'web/tools/codec_golden.py.'),
      'dtype': dtype,
      'float32_tensors': [p + '*' for p in FLOAT32_PREFIXES],
      'compute_dtype': 'float32',
      'source': {
          'checkpoint': pathlib.Path(checkpoint).name,
          'prefix': CKPT_PREFIX,
          'producer': 'web/tools/codec_export.py',
      },
      'sample_rate': SAMPLE_RATE,
      'num_audio_channels': NUM_GROUPS,
      'frame_rate': SAMPLE_RATE / samples_per_frame,
      'samples_per_frame': samples_per_frame,
      'stft_frames_per_step': stft_frames_per_step,
      'rvq': {
          'num_levels': NUM_RVQ_LEVELS,
          'codebook_size': CODEBOOK_SIZE,
          'dim': EMBED_DIM,
          'tensor': 'rvq/codebooks',
          'token_semantics': 'per-level index in [0, codebook_size) '
                             '(non-unique codes: depthformer output after '
                             'convert_from_unique_codes)',
      },
      'activation': {'type': 'elu', 'alpha': 1.0,
                     'formula': 'x > 0 ? x : exp(x) - 1'},
      'input_layer': {'embed_dim': EMBED_DIM, 'bins': INPUT_BINS,
                      'channels': INPUT_CHANNELS,
                      'reshape': 'v[2560] -> [F=5, C=512], v[f*512 + c]'},
      'num_groups': NUM_GROUPS,
      'group_split_after': 'block0',
      'blocks': blocks_meta,
      'istft': {
          'frame_length': STFT_FRAME_LENGTH,
          'hop': STFT_FRAME_STEP,
          'fft_length': STFT_FFT_LENGTH,
          'num_bins': NUM_BINS,
          'window': 'periodic hann / overlap-summed hann^2 '
                    '(inverse_stft_window_fn)',
          'basis': 'istft/basis',
          'channel_layout': 'decoder output channel 2*g = Re, 2*g+1 = Im '
                            'of audio channel g; freq index = bin k',
      },
      'lookahead_stft_frames': DECODER_LOOKAHEAD_STFT_FRAMES,
      'int16': {'gain': INT16_GAIN, 'scale': 32767.5, 'offset': -0.5,
                'rounding': 'half_to_even',
                'formula': 'round(32767.5 * clip(0.5 * x, -1, 1) - 0.5)'},
      'ops': ops,
      'state': state,
      'total_macs_per_step': int(sum(o['macs'] for o in ops)),
  }


def export(checkpoint, out_dir, dtype):
  """Writes the bundle. Loads one checkpoint tensor at a time."""
  np_dtype = np.dtype(dtype)
  out_dir = pathlib.Path(out_dir)
  with safe_open(str(checkpoint), 'np') as ckpt:
    shapes = {
        k[len(CKPT_PREFIX):]: ckpt.get_slice(k).get_shape()
        for k in ckpt.keys() if k.startswith(CKPT_PREFIX)
    }
    meta = build_meta(dtype, checkpoint, shapes)

    def get(name):
      return ckpt.get_tensor(CKPT_PREFIX + name).astype(np.float32)

    num_params = 0
    writer = bundle.BundleWriter(out_dir, meta=meta)

    def put(name, array):
      nonlocal num_params
      array = np.ascontiguousarray(array)
      if array.dtype.kind == 'f' and not name.startswith(FLOAT32_PREFIXES):
        array = array.astype(np_dtype)
      writer.add(name, array)
      num_params += array.size

    # Only the first NUM_RVQ_LEVELS codebooks of the 64-level quantizer.
    with_slice = ckpt.get_slice(CKPT_PREFIX + 'quantizer/embedding')
    put('rvq/codebooks', with_slice[:NUM_RVQ_LEVELS].astype(np.float32))

    d = 'decoder/'
    for sub, ck in (('first', 'input_layer/conv1x1_first'),
                    ('b1', 'input_layer/shortcut_layer/conv1x1_b1'),
                    ('b2', 'input_layer/shortcut_layer/conv1x1_b2')):
      put(f'input/{sub}/w', get(f'{d}{ck}/conv/kernel')[0, 0])
      put(f'input/{sub}/b', get(f'{d}{ck}/conv/bias'))
    for sub, ck in (('conv_a', 'conv2d_3x3_a'), ('conv_b', 'conv2d_3x3')):
      scope = f'{d}input_layers_residual_unit/{ck}/conv'
      put(f'iru/{sub}/w', get(f'{scope}/kernel'))
      put(f'iru/{sub}/b', get(f'{scope}/bias'))
    for blk in meta['blocks']:
      name, scope = blk['name'], d + blk['checkpoint_scope']
      kt, kf = blk['convt_kernel']
      convt = f'{scope}/conv2dtranspose_{kt}x{kf}/conv'
      put(f'{name}/convT/w', get(f'{convt}/kernel'))
      put(f'{name}/convT/b', get(f'{convt}/bias'))
      put(f'{name}/conv/w', get(f'{scope}/conv2d_3x3/conv/kernel'))
      put(f'{name}/conv/b', get(f'{scope}/conv2d_3x3/conv/bias'))
      if blk['shortcut_conv']:
        put(f'{name}/shortcut/w',
            get(f'{scope}/shortcut_layer/conv1x1/conv/kernel')[0, 0])
        put(f'{name}/shortcut/b',
            get(f'{scope}/shortcut_layer/conv1x1/conv/bias'))
    put('output/conv/w', get(f'{d}output_layer/base_conv_last/conv/kernel'))
    put('output/conv/b', get(f'{d}output_layer/base_conv_last/conv/bias'))
    used = set(writer._tensors)  # pylint: disable=protected-access
    num_ckpt_params = num_params

    # Static iSTFT synthesis (not checkpoint params).
    basis = istft_basis()
    window = istft_window()
    # Sanity check: the basis reproduces window * np.fft.irfft exactly.
    rng = np.random.default_rng(0)
    spec = rng.standard_normal((NUM_BINS, 2))
    full = np.concatenate([spec[:, 0] + 1j * spec[:, 1], [0.0]])
    ref = np.fft.irfft(full, n=STFT_FFT_LENGTH) * window
    got = np.einsum('kr,krn->n', spec, basis)
    assert np.max(np.abs(ref - got)) < 1e-12, np.max(np.abs(ref - got))
    put('istft/basis', basis.astype(np.float32))
    put('istft/window', window.astype(np.float32))

    meta['num_checkpoint_params'] = int(num_ckpt_params)
    writer.close()

  # Check that every decoder tensor of the checkpoint was exported.
  decoder_tensors = [k for k in shapes if k.startswith('decoder/')]
  num_decoder = sum(int(np.prod(shapes[k])) for k in decoder_tensors)
  expected = num_decoder + NUM_RVQ_LEVELS * CODEBOOK_SIZE * EMBED_DIM
  assert num_ckpt_params == expected, (num_ckpt_params, expected)
  print(f'Wrote {out_dir}: {len(used) + 2} tensors, '
        f'{num_ckpt_params:,} checkpoint params ({num_decoder:,} decoder + '
        f'{NUM_RVQ_LEVELS} codebooks), dtype={dtype}, '
        f'{meta["total_macs_per_step"] / 1e9:.3f} GMAC/step')


def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('--checkpoint', default=None,
                      help='mrt2_small.safetensors (default: magenta_rt '
                           'paths.resolve_checkpoint)')
  parser.add_argument('--dtype', default=None,
                      choices=('float32', 'float16'),
                      help='Export only this dtype (default: both)')
  parser.add_argument('--out', default=None,
                      help='Output dir; requires --dtype (default: '
                           'web/models/mrt2_small/codec or codec_f16)')
  args = parser.parse_args()
  if args.out and not args.dtype:
    parser.error('--out requires --dtype')
  checkpoint = args.checkpoint or default_checkpoint()
  for dtype in [args.dtype] if args.dtype else ['float32', 'float16']:
    out = args.out or REPO_ROOT / 'web/models/mrt2_small' / (
        'codec' if dtype == 'float32' else 'codec_f16')
    export(checkpoint, out, dtype)


if __name__ == '__main__':
  main()
