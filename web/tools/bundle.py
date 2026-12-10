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

"""Tensor bundle format shared by the Python tools and the WebGPU engine.

A bundle is a directory holding `manifest.json` plus binary shards. It is used
both for exported model weights (`web/models/<name>/`) and for golden test
vectors (`web/testdata/<name>/`), so the browser needs a single loader.

manifest.json:

    {
      "format": "mrt-web-bundle",
      "version": 1,
      "meta": {...},                      # free-form JSON (model config, etc.)
      "shards": [{"file": "data_000.bin", "bytes": 123}],
      "tensors": {
        "<name>": {
          "dtype": "float32",             # one of DTYPES
          "shape": [4096, 1024],          # [] for scalars
          "shard": 0,                     # index into "shards"
          "offset": 0,                    # byte offset, multiple of ALIGN
          "nbytes": 16777216
        }
      }
    }

Tensor data is little-endian, C-contiguous (row-major). A tensor never spans
shards, and a shard is closed once it reaches `shard_bytes`, so shards stay
small enough to fetch and hold as single ArrayBuffers in a browser.
"""

import json
import pathlib

import numpy as np

FORMAT = 'mrt-web-bundle'
VERSION = 1
ALIGN = 16
DTYPES = (
    'float32', 'float16', 'int32', 'uint32', 'int16', 'uint16', 'int8',
    'uint8',
)
DEFAULT_SHARD_BYTES = 128 * 1024 * 1024


class BundleWriter:
  """Writes named numpy arrays into a bundle directory."""

  def __init__(self, directory, meta=None, shard_bytes=DEFAULT_SHARD_BYTES):
    self._dir = pathlib.Path(directory)
    self._dir.mkdir(parents=True, exist_ok=True)
    for stale in self._dir.glob('data_*.bin'):
      stale.unlink()
    self._meta = meta or {}
    self._shard_bytes = shard_bytes
    self._shards = []
    self._tensors = {}
    self._file = None
    self._pos = 0

  def _open_shard(self):
    name = f'data_{len(self._shards):03d}.bin'
    self._file = open(self._dir / name, 'wb')
    self._shards.append({'file': name, 'bytes': 0})
    self._pos = 0

  def _close_shard(self):
    if self._file is not None:
      self._shards[-1]['bytes'] = self._pos
      self._file.close()
      self._file = None

  def add(self, name, array):
    """Adds a tensor. The array's dtype is stored as-is (must be in DTYPES)."""
    if name in self._tensors:
      raise ValueError(f'Duplicate tensor name: {name}')
    array = np.asarray(array)
    if array.dtype.name not in DTYPES:
      raise ValueError(f'Unsupported dtype {array.dtype} for {name}')
    data = np.ascontiguousarray(array).astype(
        array.dtype.newbyteorder('<'), copy=False
    ).tobytes()
    if self._file is None or (
        self._pos > 0 and self._pos + len(data) > self._shard_bytes
    ):
      self._close_shard()
      self._open_shard()
    pad = (-self._pos) % ALIGN
    self._file.write(b'\0' * pad)
    self._pos += pad
    self._tensors[name] = {
        'dtype': array.dtype.name,
        'shape': list(array.shape),
        'shard': len(self._shards) - 1,
        'offset': self._pos,
        'nbytes': len(data),
    }
    self._file.write(data)
    self._pos += len(data)

  def close(self):
    self._close_shard()
    manifest = {
        'format': FORMAT,
        'version': VERSION,
        'meta': self._meta,
        'shards': self._shards,
        'tensors': self._tensors,
    }
    with open(self._dir / 'manifest.json', 'w') as f:
      json.dump(manifest, f, indent=1)

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc, tb):
    if exc_type is None:
      self.close()
    else:
      self._close_shard()


class Bundle:
  """Reads a bundle directory. Tensors are memory-mapped on demand."""

  def __init__(self, directory):
    self._dir = pathlib.Path(directory)
    with open(self._dir / 'manifest.json') as f:
      self.manifest = json.load(f)
    if self.manifest.get('format') != FORMAT:
      raise ValueError(f'Not a {FORMAT} bundle: {directory}')
    if self.manifest.get('version') != VERSION:
      raise ValueError(f'Unsupported bundle version in {directory}')
    self.meta = self.manifest['meta']
    self._maps = {}

  def names(self):
    return list(self.manifest['tensors'])

  def __contains__(self, name):
    return name in self.manifest['tensors']

  def __getitem__(self, name):
    entry = self.manifest['tensors'][name]
    shard = entry['shard']
    if shard not in self._maps:
      path = self._dir / self.manifest['shards'][shard]['file']
      self._maps[shard] = np.memmap(path, dtype=np.uint8, mode='r')
    raw = self._maps[shard][entry['offset']:entry['offset'] + entry['nbytes']]
    dtype = np.dtype(entry['dtype']).newbyteorder('<')
    return np.frombuffer(raw, dtype=dtype).reshape(entry['shape'])
