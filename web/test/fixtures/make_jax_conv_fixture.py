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

"""Golden conv vectors from sequence_layers (the model's own layers).

Writes a bundle (via web/tools/bundle.py) with, per case, input x [T, F, C],
kernel, bias and the output of sl.Conv2D / sl.Conv2DTranspose in layer mode,
plus the conv_general_dilated parameters the WebGPU kernel should use. The
browser test test/kernels/conv2d.test.ts checks the GPU kernel against it.
"""

import json
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
import sequence_layers.jax as sl

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / 'tools'))
import bundle  # pylint: disable=g-import-not-at-top

CASES = [
    # name, transpose, kernel, strides, time_padding, spatial_padding, cin, cout, T, F
    ('conv3x3_semicausal', False, (3, 3), (1, 1), 'semicausal', (1, 1), 5, 8, 6, 7),
    ('conv7x7_last', False, (7, 7), (1, 1), 'semicausal', (3, 3), 4, 2, 9, 12),
    ('convT_4x3_s2x1', True, (4, 3), (2, 1), 'causal', 'same', 6, 4, 3, 5),
    ('convT_3x4_s1x2', True, (3, 4), (1, 2), 'causal', 'same', 4, 8, 4, 5),
    ('convT_4x4_s2x2', True, (4, 4), (2, 2), 'causal', 'same', 3, 5, 3, 4),
    ('convT_3x6_s1x3', True, (3, 6), (1, 3), 'causal', 'same', 4, 4, 2, 3),
]


def explicit(kernel, stride, padding):
  # sequence_layers.jax.convolution.transpose_conv_explicit_padding
  from sequence_layers.jax import convolution  # pylint: disable=g-import-not-at-top
  return convolution.transpose_conv_explicit_padding(kernel, stride, 1, padding)


def main(out_dir):
  rng = np.random.default_rng(0)
  meta = {'cases': []}
  with bundle.BundleWriter(out_dir, meta=meta) as w:
    for (name, transpose, k, s, tpad, spad, cin, cout, T, F) in CASES:
      x = rng.uniform(-1, 1, (1, T, F, cin)).astype(np.float32)
      if transpose:
        cfg = sl.Conv2DTranspose.Config(
            filters=cout, kernel_size=k, strides=s, time_padding=tpad,
            spatial_padding=spad, name='c')
      else:
        cfg = sl.Conv2D.Config(
            filters=cout, kernel_size=k, strides=s, time_padding=tpad,
            spatial_padding=spad, name='c')
      layer = cfg.make()
      seq = sl.Sequence(jnp.asarray(x), jnp.ones((1, T), dtype=jnp.bool_))
      params = layer.init(jax.random.PRNGKey(0), seq, training=False)
      params = jax.tree_util.tree_map(
          lambda a: a.value if hasattr(a, 'value') else a, params,
          is_leaf=lambda a: hasattr(a, 'value'))
      kernel = np.asarray(params['params']['kernel'])
      bias = rng.uniform(-1, 1, (cout,)).astype(np.float32)
      params['params']['bias'] = jnp.asarray(bias)
      y = layer.apply(params, seq, training=False)
      y = np.asarray(y.values)[0]
      if transpose:
        pad = [list(explicit(k[0], s[0], tpad)), list(explicit(k[1], s[1], spad))]
        lhs = list(s)
        strides = [1, 1]
      else:
        # Conv2D layer mode: semicausal time padding = (k-1, 0) for stride 1.
        pad = [[k[0] - 1, 0], list(spad)]
        lhs = [1, 1]
        strides = list(s)
      meta['cases'].append({
          'name': name, 'T': T, 'F': F, 'cin': cin, 'cout': cout,
          'kernel': list(k), 'padding': pad, 'lhs_dilation': lhs,
          'strides': strides, 'out_shape': list(y.shape)})
      w.add(f'{name}/x', x[0])
      w.add(f'{name}/kernel', kernel)
      w.add(f'{name}/bias', bias)
      w.add(f'{name}/y', y.astype(np.float32))
  print(json.dumps(meta['cases'], indent=None)[:200])


if __name__ == '__main__':
  main(sys.argv[1])
