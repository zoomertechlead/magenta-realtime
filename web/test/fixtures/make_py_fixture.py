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

"""Writes the bundle_spec.json fixture with web/tools/bundle.py (the real writer)."""

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / 'tools'))
import bundle  # pylint: disable=g-import-not-at-top


def main(out_dir):
  spec = json.loads((HERE / 'bundle_spec.json').read_text())
  with bundle.BundleWriter(out_dir, meta=spec['meta'],
                           shard_bytes=spec['shard_bytes']) as w:
    for t in spec['tensors']:
      n = int(np.prod(t['shape'])) if t['shape'] else 1
      vals = (np.arange(n) % t['mod']) * t['a'] + t['b']
      w.add(t['name'], vals.astype(t['dtype']).reshape(t['shape']))


if __name__ == '__main__':
  main(sys.argv[1])
