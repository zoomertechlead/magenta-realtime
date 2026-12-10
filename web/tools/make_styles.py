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

"""Precomputes MusicCoCa style tokens for text prompts (web/models/styles.json).

Runs the real TFLite MusicCoCa text encoder + RVQ quantizer (the same path as
`MagentaRTSystem.embed_style` + `tokenize_style`, `use_mapper=False`), so the
browser demo can offer styles without running MusicCoCa.

Usage:
  python web/tools/make_styles.py [--out web/models/styles.json]

The 12 tokens per prompt are raw RVQ indices in [0, 1024); the Depthformer
input id is `token + 7` (see depthformer_golden.py, section 2).
"""

import argparse
import json
import pathlib

import numpy as np

from magenta_rt import musiccoca

_REPO = pathlib.Path(__file__).resolve().parents[2]

# A varied subset of magenta_rt/data/example_prompt_set.csv.
PROMPTS = (
    'Disco Funk', 'Deep House', 'Minimal Techno', 'Lo-Fi Hip Hop',
    '808 Hip Hop Beat', 'Dubstep', 'Synthpop', 'Chiptune', 'Ambient',
    'Synth Pads', 'Piano Ballad', 'Rhodes Piano', 'Ragtime Piano',
    'Warm Acoustic Guitar', 'Bluegrass', 'Delta Blues', 'Classic Rock',
    'Thrash Metal', 'Post-Punk', 'Jazz Fusion', 'Gypsy Jazz', 'Salsa',
    'Afrobeat', 'Reggae', 'Bossa Nova', 'Indian Classical', 'Celtic Folk',
    'Orchestral Score', 'Baroque', 'Gregorian Chant', 'Marimba', 'Vaporwave',
)


def make_styles(prompts):
  model = musiccoca.MusicCoCa()
  styles = []
  for prompt in prompts:
    emb = model.embed(prompt)
    tokens = np.asarray(model.tokenize(emb)).reshape(-1)
    assert tokens.shape == (12,), tokens.shape
    assert np.all((tokens >= 0) & (tokens < 1024)), tokens
    styles.append({'prompt': prompt, 'tokens': [int(t) for t in tokens]})
    print(f'{prompt:24s} {tokens.tolist()}')
  return {
      'format': 'mrt-styles',
      'version': 1,
      'producer': 'web/tools/make_styles.py',
      'style_model': 'MusicCoCa (TFLite text encoder + RVQ quantizer)',
      'use_mapper': False,
      'num_tokens': 12,
      'codebook_size': 1024,
      'model_token_offset': 7,
      'note': 'tokens are raw RVQ indices; depthformer input id = token + 7',
      'styles': styles,
  }


def main():
  p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  p.add_argument('--out', default=str(_REPO / 'web/models/styles.json'))
  args = p.parse_args()
  out = pathlib.Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  data = make_styles(PROMPTS)
  out.write_text(json.dumps(data, indent=1) + '\n')
  print(f'Wrote {len(data["styles"])} styles to {out}')


if __name__ == '__main__':
  main()
