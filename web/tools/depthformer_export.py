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

"""Exports the mrt2_small Depthformer weights into a web tensor bundle.

Usage:
  python web/tools/depthformer_export.py                  # f32 + f16 (default)
  python web/tools/depthformer_export.py --dtype float32  # float32 only
  python web/tools/depthformer_export.py --dtype float16  # float16 only
  python web/tools/depthformer_export.py --dtype q8       # 8-bit weights

Writes `web/models/mrt2_small/depthformer/` (float32),
`web/models/mrt2_small/depthformer_f16/` (float16, same names and layout)
and/or `web/models/mrt2_small/depthformer_q8/` (see "8-bit bundle" below).
The layout is exactly what `depthformer_golden.py` consumes; see its
docstring for the math. All tensors are row-major. Conventions:

* Dense kernels are stored as `[out, in]` ("W"), so `y = W @ x (+ b)` and one
  output element is the dot product of one contiguous row with the input.
  (Checkpoint kernels are `[in, out]` and are transposed here.)
* Attention projections with heads are flattened head-major: output row
  `h * head_dim + d` is head `h`, unit `d`.
* Self-attention Q/K/V are fused into one `[3 * H * Dh, D]` matrix (rows: all
  of Q, then all of K, then all of V). Cross-attention K/V (which read the
  256-d encoder output) are fused into one `[2 * H * Dh, 256]` matrix.
* The learned per-dimension query scale (`per_dim_scale`, Lingvo style:
  `q *= 1.442695041 / sqrt(Dh) * softplus(per_dim_scale)`) is folded into the
  Q rows. Attention-sink logits in the checkpoint use the UNSCALED query, so
  the sink key is divided by the same per-dim factor to compensate. The engine
  therefore needs no per-dim scale and no 1/sqrt(Dh).
* The target embedding's `* sqrt(1024) = 32` is folded into the table (exact:
  power of two).
* The MusicCoCa dequantizer table `[12 * 1031, 768]` is pre-multiplied by its
  `768 -> 256` projection (the model sums 12 rows and then projects; the
  projection is linear so it commutes with the sum), giving `[12372, 256]`.

Folding is done in float64 and rounded once to the output dtype.

8-bit bundle (`--dtype q8`): every dense matrix of the temporal and depth
stacks and the logits projection (all `[out, in]` matrices except the
embedding tables, the attention sinks and the `--q8_exclude` list, default
`dep.adapter`) is quantized to int8, symmetric, one float32 scale per group
of 64 consecutive inputs of a row (`meta.quantization`):

    s[n, g] = f32(max_k |W[n, 64 g + k]| / 127)      (1 if the group is 0)
    q[n, k] = clip(round_half_even(W[n, k] / s[n, k // 64]), -127, 127)
    W'[n, k] = q[n, k] * s[n, k // 64]                (dequantized, f32)

stored as `<name>.q` (uint32 [out, in / 4], 4 int8 per word, little-endian:
input k is byte k % 4 of word k // 4, two's complement) and `<name>.qs`
(float32 [out, in / 64]). Everything else is float16, as in the f16 bundle.
Why this scheme: per-group scales (as in the repo's MLX export, group 64)
halve the error of per-row scales on this model; symmetric int8 keeps the
GPU inner loop at one multiply per weight (affine scale+bias per group was
measured only ~20% better in KL for twice the metadata); float32 scales
because many group scales are below the float16 normal range (6.1e-5). The
quality cost vs the float32 golden model is measured by
`depthformer_make_testdata.py` and recorded in the q8 test bundle's meta.
"""

import argparse
import os
import pathlib
import sys

import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bundle  # pylint: disable=g-import-not-at-top

_REPO = pathlib.Path(__file__).resolve().parents[2]
_DEFAULT_CKPT = (
    pathlib.Path.home()
    / 'Documents/Magenta/magenta-rt-v3/checkpoints/mrt2_small.safetensors'
)
_P = 'params/depthformer/'
_R_SOFTPLUS_0 = 1.442695041  # Hard-coded in sequence_layers _scale_query.

# Hyperparameters of MagentaRTMIDISmall (magenta_rt/jax/model.py and
# magenta_rt/config.py). Checked against tensor shapes at export time.
NUM_RESERVED = 6
CODEBOOK = 1024
NUM_LEVELS = 12
# Conditioning channels, in input order: (name, count, per-channel vocab,
# token_offset, raw_min, raw_max). per-channel vocab = codebook + 6 reserved
# (+1 dropout/mask row when the input has dropout). token id fed to the model
# = raw + token_offset; raw -1 ("masked") therefore maps to row 6.
COND_SEGMENTS = (
    ('musiccoca', 12, 1031, 7, -1, 1023),
    ('pianoroll', 128, 11, 7, -1, 3),
    ('drums', 1, 9, 7, -1, 1),
    ('cfg_musiccoca_notes', 2, 47, 6, 0, 40),
    ('cfg_drums', 1, 15, 6, 0, 8),
)


Q8_GROUP = 64
Q8_DEFAULT_EXCLUDE = ('dep.adapter',)


def _softplus(x):
  return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


class _CastDict(dict):
  """Rounds float64 values to the output dtype on insertion (saves RAM)."""

  def __init__(self, dtype):
    super().__init__()
    self._dtype = np.dtype(dtype)

  def __setitem__(self, key, value):
    value = np.ascontiguousarray(value, dtype=self._dtype)
    if not np.all(np.isfinite(value)):
      raise ValueError(f'{key} overflows {self._dtype}')
    super().__setitem__(key, value)


def quantize_q8(w, group=Q8_GROUP):
  """float [N, K] -> (uint32 [N, K / 4] packed int8, float32 [N, K / group])."""
  w = np.asarray(w, np.float64)
  n, k = w.shape
  assert k % group == 0 and group % 4 == 0, (w.shape, group)
  wg = w.reshape(n, k // group, group)
  amax = np.abs(wg).max(-1)
  s = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
  q = np.clip(np.rint(wg / s.astype(np.float64)[..., None]), -127, 127)
  q = q.astype(np.int8).reshape(n, k)
  packed = np.ascontiguousarray(q).view('<u4').reshape(n, k // 4)
  return packed.astype(np.uint32), s


def dequantize_q8(packed, scales):
  """Inverse of quantize_q8 (float32, exactly q * s)."""
  n = packed.shape[0]
  q = np.ascontiguousarray(packed.astype('<u4')).view(np.int8).reshape(n, -1)
  group = q.shape[1] // scales.shape[1]
  return (q.astype(np.float32).reshape(n, scales.shape[1], group)
          * scales.astype(np.float32)[..., None]).reshape(n, -1)


class _Q8Dict(dict):
  """Quantizes selected matrices to q8 on insertion, casts the rest to f16."""

  def __init__(self, exclude):
    super().__init__()
    self._exclude = tuple(exclude)
    self.shapes = {}

  def _quantize(self, key, value):
    return (value.ndim == 2 and key.startswith(('tmp.', 'dep.'))
            and not key.endswith(('.sink_k', '.sink_v'))
            and not key.startswith(self._exclude))

  def __setitem__(self, key, value):
    value = np.asarray(value)
    self.shapes[key] = value.shape
    if not np.all(np.isfinite(value)):
      raise ValueError(f'{key} is not finite')
    if self._quantize(key, value):
      packed, scales = quantize_q8(value)
      super().__setitem__(key + '.q', packed)
      super().__setitem__(key + '.qs', scales)
    else:
      v = np.ascontiguousarray(value, dtype=np.float16)
      if not np.all(np.isfinite(v)):
        raise ValueError(f'{key} overflows float16')
      super().__setitem__(key, v)


class _Ckpt:
  """Reads one checkpoint tensor at a time (keeps memory low)."""

  def __init__(self, path):
    self._f = safe_open(str(path), 'np')
    self.used = set()

  def __call__(self, name):
    self.used.add(_P + name)
    return self._f.get_tensor(_P + name).astype(np.float64)

  def depthformer_keys(self):
    return {k for k in self._f.keys() if k.startswith(_P)}


def _qscale(per_dim_scale, head_dim):
  # [Dh] factor applied to every query head (sequence_layers _scale_query).
  return (
      _R_SOFTPLUS_0 / np.sqrt(head_dim) * _softplus(per_dim_scale)
  )


def _heads_out_in(kernel):
  # [in, H, Dh] -> [H * Dh, in]
  d_in, h, dh = kernel.shape
  return kernel.reshape(d_in, h * dh).T


def _export_attention(ck, w, src, dst, *, cross, sinks):
  """Exports one attention block (self or cross) of a transformer layer."""
  a = f'{src}/attention/'
  q = ck(a + 'query_projection/kernel')  # [D, H, Dh]
  k = ck(a + 'key_projection/kernel')  # [Din, H, Dh]
  v = ck(a + 'value_projection/kernel')
  num_heads, head_dim = q.shape[1], q.shape[2]
  scale = _qscale(ck(a + 'per_dim_scale'), head_dim)  # [Dh]
  q = q * scale[None, None, :]
  if cross:
    w[dst + 'wq'] = _heads_out_in(q)
    w[dst + 'wkv'] = np.concatenate([_heads_out_in(k), _heads_out_in(v)], 0)
  else:
    w[dst + 'wqkv'] = np.concatenate(
        [_heads_out_in(q), _heads_out_in(k), _heads_out_in(v)], 0
    )
  # Output projection kernel is [D_out, H, Dh] already ('...nh,dnh->...d').
  o = ck(f'{src}/output_projection/kernel')
  w[dst + 'wo'] = o.reshape(o.shape[0], num_heads * head_dim)
  w[dst + 'pre_norm'] = ck(f'{src}/pre_norm/scale')
  w[dst + 'post_norm'] = ck(f'{src}/post_norm/scale')
  if sinks:
    sk = ck(a + 'sink_key_embeddings')  # [1, H, Dh]
    sv = ck(a + 'sink_value_embeddings')  # [1, H, Dh]
    assert sk.shape[0] == 1 and sv.shape[0] == 1
    w[dst + 'sink_k'] = sk[0] / scale[None, :]  # [H, Dh]
    w[dst + 'sink_v'] = sv[0]  # [H, Dh]


def _export_ffn(ck, w, src, dst):
  w[dst + 'pre_norm'] = ck(f'{src}/pre_norm/scale')
  w[dst + 'w1'] = ck(f'{src}/ffn_layer1/kernel').T  # [F, D]
  w[dst + 'b1'] = ck(f'{src}/ffn_layer1/bias')
  w[dst + 'w2'] = ck(f'{src}/ffn_layer2/kernel').T  # [D, F]
  w[dst + 'b2'] = ck(f'{src}/ffn_layer2/bias')
  w[dst + 'post_norm'] = ck(f'{src}/post_norm/scale')


def build_meta(w, dtype):
  """Every hyperparameter the engine needs (nothing should be hardcoded)."""
  cond = []
  start = 0
  row = 0
  for name, count, vocab, off, lo, hi in COND_SEGMENTS:
    seg = dict(
        name=name, start=start, count=count, vocab_per_channel=vocab,
        token_offset=off, raw_min=lo, raw_max=hi,
    )
    if name == 'musiccoca':
      seg['table'] = 'enc.style_table'
      seg['row'] = 'channel_index * 1031 + token'
    else:
      seg['table'] = 'enc.cond_table'
      seg['row_base'] = row
      seg['row'] = 'row_base + (channel_index - start) * vocab + token'
      row += count * vocab
    cond.append(seg)
    start += count
  cond_rows = []
  for seg in cond[1:]:
    for c in range(seg['count']):
      cond_rows.append(seg['row_base'] + c * seg['vocab_per_channel'])
  num_t = sum(1 for k in w if k.startswith('tmp.') and k.endswith('.ffn.b2'))
  num_d = sum(1 for k in w if k.startswith('dep.') and k.endswith('.ffn.b2'))
  quant = None
  if dtype == 'q8':
    quant = {
        'scheme': 'int8_symmetric_group',
        'group_size': Q8_GROUP,
        'scale_dtype': 'float32',
        'data': '<name>.q uint32 [out, in/4]: input k = byte k%4 of word '
                'k//4 (little-endian), int8 two\'s complement in [-127, 127]',
        'scales': '<name>.qs float32 [out, in/group_size]',
        'dequantized': 'W[n, k] = q[n, k] * scales[n, k // group_size]',
        'quantized': sorted(k[:-2] for k in w if k.endswith('.q')),
        'other_tensors': 'float16',
    }
  return {
      'model': 'mrt2_small',
      'component': 'depthformer',
      'layout_version': 1,
      'dtype': dtype,
      'quantization': quant,
      'producer': 'web/tools/depthformer_export.py',
      'spec': 'web/tools/depthformer_golden.py',
      'frame_rate_hz': 25,
      'conditioning': {
          'num_tokens': start,
          'segments': cond,
          # Row offset into enc.cond_table of each of the 132 non-style
          # channels (input positions 12..143).
          'cond_channel_row_base': cond_rows,
          'cfg_discretization': {
              'cfg_musiccoca_notes': {'min': -1.0, 'step': 0.2, 'max_bin': 40},
              'cfg_drums': {'min': -1.0, 'step': 1.0, 'max_bin': 8},
              'rule': 'bin = round_half_even((clamp(v, min, min + step * '
                      'max_bin) - min) / step) in float64; token = bin + 6',
          },
      },
      'encoder': {
          'model_dim': 256,
          'style_channels': 12,
          'style_rows_per_channel': 1031,
          'cond_channels': 132,
          'combine': '0.5 * (sum_c style_table[row_c] + mean_c '
                     'cond_table[row_c]); then LayerNorm',
          'layer_norm_eps': 1e-6,
          'num_layers': 0,
      },
      'temporal': {
          'num_layers': num_t,
          'model_dim': 1024,
          'num_heads': 8,
          'head_dim': 128,
          'ffn_dim': 4096,
          'self_attn_past_horizon': 41,
          'cross_attn_past_horizon': 41,
          'cross_source_dim': 256,
          'num_sinks': 1,
          'rms_norm_eps': 1e-6,
          'activation': 'gelu_tanh',
          'final_norm': None,
      },
      'depth': {
          'num_layers': num_d,
          'model_dim': 768,
          'num_heads': 6,
          'head_dim': 128,
          'ffn_dim': 3072,
          'past_horizon': NUM_LEVELS,
          'num_sinks': 0,
          'rms_norm_eps': 1e-6,
          'final_layer_norm_eps': 1e-6,
          'activation': 'gelu_tanh',
      },
      'target': {
          'num_levels': NUM_LEVELS,
          'codebook_size': CODEBOOK,
          'num_reserved': NUM_RESERVED,
          'vocab_size': NUM_LEVELS * CODEBOOK + NUM_RESERVED,
          'sos_id': 0,
          'level_token_base': 'num_reserved + level * codebook_size',
          'codec_index': 'token - num_reserved - level * codebook_size',
          'logit_soft_cap': 30.0,
          'embed_scale_folded': 32.0,
      },
      'attention_invalid_logit': -1e9,
      'tensor_naming': {
          'enc.*': 'encoder (embeddings + LayerNorm, no transformer)',
          'tmp.{l}.sa.*': 'temporal layer l self-attention',
          'tmp.{l}.xa.*': 'temporal layer l cross-attention (to encoder)',
          'tmp.{l}.ffn.*': 'temporal layer l feed-forward',
          'dep.{l}.sa.* / dep.{l}.ffn.*': 'depth layer l',
          'dense': 'W is [out, in]; y = W @ x + b',
          'heads': 'row h * head_dim + d',
          'wqkv': 'rows [Q; K; V], Q pre-scaled by per-dim query scale',
          'wkv': 'rows [K; V] (cross-attention, input = encoder output)',
          'sink_k': '[H, Dh], already divided by the per-dim query scale',
      },
  }


def export(ckpt_path, out_dir, dtype, q8_exclude=Q8_DEFAULT_EXCLUDE):
  ck = _Ckpt(ckpt_path)
  w = _Q8Dict(q8_exclude) if dtype == 'q8' else _CastDict(dtype)
  # --- Encoder --------------------------------------------------------------
  e = 'encoder/body/'
  style = ck(e + 'layers_1/branched_mulan_embedder/mulan_embedder/'
             'mulan_dequantizer/embedding')  # [12372, 768]
  proj = ck(e + 'layers_1/branched_mulan_embedder/mulan_embedder/'
            'depth_input_adapter/kernel')  # [768, 256]
  w['enc.style_table'] = style @ proj  # [12372, 256]
  del style
  w['enc.cond_table'] = ck(
      e + 'layers_1/branched_regular_embedder/regular_embedder/embedding'
  )  # [1536, 256] (rows >= 1526 are padding, never used)
  w['enc.ln.scale'] = ck(e + 'encoder_ln/scale')
  w['enc.ln.bias'] = ck(e + 'encoder_ln/bias')
  # --- Target embedding (shared by temporal input and depth input) ---------
  w['dec.embed'] = ck('decoder/decoder_embedding/embedding/embedding') * 32.0
  # --- Temporal stack -------------------------------------------------------
  t = 'decoder/temporal_body/transformer/x_layers_{}'
  l = 0
  while (_P + t.format(l) + '/ffn/ffn_layer2/bias') in ck.depthformer_keys():
    src = t.format(l)
    _export_attention(ck, w, src + '/self_attention', f'tmp.{l}.sa.',
                      cross=False, sinks=True)
    _export_attention(ck, w, src + '/cross_attention', f'tmp.{l}.xa.',
                      cross=True, sinks=True)
    _export_ffn(ck, w, src + '/ffn', f'tmp.{l}.ffn.')
    l += 1
  # --- Depth stack ----------------------------------------------------------
  d = 'decoder/depth_body/'
  w['dep.adapter'] = ck(d + 'depth_input_adapter/kernel').T  # [768, 1024]
  l = 0
  while (_P + d + f'transformer/x_layers_{l}/ffn/ffn_layer2/bias'
         in ck.depthformer_keys()):
    src = d + f'transformer/x_layers_{l}'
    _export_attention(ck, w, src + '/self_attention', f'dep.{l}.sa.',
                      cross=False, sinks=False)
    _export_ffn(ck, w, src + '/ffn', f'dep.{l}.ffn.')
    l += 1
  w['dep.final_ln.scale'] = ck(d + 'final_ln/scale')
  w['dep.final_ln.bias'] = ck(d + 'final_ln/bias')
  w['dep.logits.w'] = ck(d + 'to_logits/kernel').T  # [12294, 768]
  w['dep.logits.b'] = ck(d + 'to_logits/bias')

  unused = ck.depthformer_keys() - ck.used
  if unused:
    raise ValueError(f'Checkpoint tensors not exported: {sorted(unused)}')

  # Shape checks against the hyperparameters in meta.
  meta = build_meta(w, dtype)
  tm, dm = meta['temporal'], meta['depth']
  assert tm['num_layers'] == 12 and dm['num_layers'] == 2, meta
  hd = tm['num_heads'] * tm['head_dim']
  shape = (w.shapes if dtype == 'q8' else {k: v.shape for k, v in w.items()})
  assert shape['tmp.0.sa.wqkv'] == (3 * hd, tm['model_dim'])
  assert shape['tmp.0.xa.wkv'] == (2 * hd, tm['cross_source_dim'])
  assert shape['dep.0.sa.wqkv'] == (
      3 * dm['num_heads'] * dm['head_dim'], dm['model_dim'])
  assert shape['dec.embed'] == (meta['target']['vocab_size'], 1024)
  assert shape['enc.style_table'] == (12 * 1031, 256)
  assert shape['enc.cond_table'][0] >= (
      meta['conditioning']['cond_channel_row_base'][-1] + 15)

  total = 0
  with bundle.BundleWriter(out_dir, meta=meta) as wr:
    for name, arr in w.items():  # insertion order = execution order
      wr.add(name, arr)
      total += arr.nbytes
  print(f'Wrote {len(w)} tensors, {total / 1e6:.1f} MB ({dtype}) to {out_dir}')


def main():
  p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  p.add_argument('--checkpoint', default=str(_DEFAULT_CKPT))
  p.add_argument('--dtype', default='all',
                 choices=['all', 'float32', 'float16', 'q8'])
  p.add_argument('--out', default=None,
                 help='Output directory (only with a single --dtype).')
  p.add_argument('--q8_exclude', default=','.join(Q8_DEFAULT_EXCLUDE),
                 help='Comma-separated tensor name prefixes kept in float16 '
                      'in the q8 bundle (e.g. "dep." keeps the whole depth '
                      'decoder in float16).')
  args = p.parse_args()
  dtypes = ['float32', 'float16'] if args.dtype == 'all' else [args.dtype]
  if args.out and len(dtypes) > 1:
    p.error('--out needs a single --dtype')
  dirs = {'float32': 'depthformer', 'float16': 'depthformer_f16',
          'q8': 'depthformer_q8'}
  exclude = tuple(x for x in args.q8_exclude.split(',') if x)
  for dtype in dtypes:
    out = args.out or str(_REPO / 'web/models/mrt2_small' / dirs[dtype])
    export(args.checkpoint, out, dtype, exclude)


if __name__ == '__main__':
  main()
