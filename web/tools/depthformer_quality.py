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

"""Quality cost of reduced-precision bundles + the 8-bit reference vectors.

Usage (after depthformer_export.py --dtype q8 and depthformer_make_testdata.py):
  python web/tools/depthformer_quality.py [--bundles f16,q8]

1. Runs the NumPy golden model (depthformer_golden.py, which dequantizes q8
   bundles exactly) teacher-forced over the 64 frames of
   `testdata/depthformer_long` for every bundle and compares its soft-capped
   logits with the float32 golden logits of that bundle: max / mean |diff|,
   argmax agreement, mean KL(p_f32 || p_bundle) of softmax(logits), mean
   top-40 set overlap, and the temporal output drift. Prints a table.
2. Writes `testdata/depthformer_q8/`: the q8-bundle golden values the GPU q8
   path is tested against (to float32 round-off, like the f32 path):
     cond, forced            = depthformer_long's
     enc, temporal_out, logits  teacher-forced, 64 frames
     tokens, logits_sampled  hash-sampler free run (seed 1234, T 1.3, top-k 40)
     greedy_tokens, greedy_logits  greedy free run
   meta.quality holds the measurements of step 1 (f16 and q8 vs f32).
"""

import argparse
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bundle  # pylint: disable=g-import-not-at-top
import depthformer_golden as golden  # pylint: disable=g-import-not-at-top

_REPO = pathlib.Path(__file__).resolve().parents[2]
_MODELS = _REPO / 'web/models/mrt2_small'
_TD = _REPO / 'web/testdata'
_DIRS = {'f32': 'depthformer', 'f16': 'depthformer_f16', 'q8': 'depthformer_q8'}
SEED, TEMPERATURE, TOP_K = 1234, 1.3, 40


def run(w, conds, forced=None, temperature=TEMPERATURE, top_k=TOP_K):
  state = golden.init_state(w)
  out = {k: [] for k in ('tokens', 'enc', 'temporal_out', 'logits')}
  for f, c in enumerate(conds):
    tok, state, inter = golden.step(
        w, state, c, temperature=temperature, top_k=top_k, seed=SEED,
        forced=None if forced is None else forced[f])
    out['tokens'].append(tok)
    for k in ('enc', 'temporal_out', 'logits'):
      out[k].append(inter[k])
  return {k: np.stack(v) for k, v in out.items()}


def _log_softmax(x):
  x = x.astype(np.float64)
  m = x.max(-1, keepdims=True)
  return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def quality(ref, got, ref_t, got_t, k=40):
  """Logit-level comparison of a bundle (got) with the f32 golden (ref)."""
  d = np.abs(ref.astype(np.float64) - got)
  lr, lg = _log_softmax(ref), _log_softmax(got)
  kl = np.sum(np.exp(lr) * (lr - lg), -1)
  tr = np.argsort(-ref, -1)[..., :k].reshape(-1, k)
  tg = np.argsort(-got, -1)[..., :k].reshape(-1, k)
  overlap = np.mean([len(set(a) & set(b)) / k for a, b in zip(tr, tg)])
  am = ref.argmax(-1) == got.argmax(-1)
  return {
      'logits_max_abs_diff': float(d.max()),
      'logits_mean_abs_diff': float(d.mean()),
      'argmax_agreement': float(am.mean()),
      'argmax_flips': int((~am).sum()),
      'num_draws': int(am.size),
      'mean_kl_f32_to_bundle': float(kl.mean()),
      'max_kl_f32_to_bundle': float(kl.max()),
      f'top{k}_set_overlap': float(overlap),
      'temporal_out_max_abs_diff': float(np.abs(ref_t - got_t).max()),
  }


def main():
  p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  p.add_argument('--bundles', default='f16,q8')
  args = p.parse_args()
  # pylint: disable-next=protected-access
  _, td = golden._read_bundle(_TD / 'depthformer_long')
  conds, forced = td['cond'], td['forced']
  ref, ref_t = td['logits'], td['temporal_out']
  results = {}
  q8 = None
  for name in args.bundles.split(','):
    d = _MODELS / _DIRS[name]
    if not d.exists():
      print(f'(no {d}; skipped)')
      continue
    w = golden.Weights(d)
    out = run(w, conds, forced)
    results[name] = quality(ref, out['logits'], ref_t, out['temporal_out'])
    if name == 'q8':
      q8 = (w, out)
  print(f'Teacher-forced {len(conds)} frames x 12 levels vs the float32 '
        'golden model:')
  cols = ['logits_max_abs_diff', 'logits_mean_abs_diff', 'argmax_agreement',
          'argmax_flips', 'mean_kl_f32_to_bundle', 'top40_set_overlap',
          'temporal_out_max_abs_diff']
  print('  bundle ' + ' '.join(f'{c:>26s}' for c in cols))
  for name, r in results.items():
    print(f'  {name:6s} ' + ' '.join(f'{r[c]:26.6g}' for c in cols))
  if q8 is None:
    return
  w, tf = q8
  print('q8 free runs (hash-sampled, greedy)...')
  sampled = run(w, conds)
  greedy = run(w, conds, temperature=0.0, top_k=1)
  meta = {
      'name': 'depthformer_q8',
      'producer': 'web/tools/depthformer_quality.py',
      'weights': 'web/models/mrt2_small/depthformer_q8',
      'values_from': 'depthformer_golden.py (NumPy float32, q8 matrices '
                     'dequantized exactly: q * scale)',
      'num_frames': int(len(conds)),
      'seed': SEED, 'temperature': TEMPERATURE, 'top_k': TOP_K,
      'conditioning': 'as depthformer_long (changes at frames 24 and 44)',
      'how': ('enc/temporal_out/logits: golden.step teacher-forced with '
              'forced[f] from init_state. tokens/logits_sampled: free run '
              'with the hash sampler; greedy_*: free run with T=0, top_k=1.'),
      'quality_vs_float32_golden_teacher_forced': results,
  }
  with bundle.BundleWriter(_TD / 'depthformer_q8', meta=meta) as wr:
    wr.add('cond', conds.astype(np.int32))
    wr.add('forced', forced.astype(np.int32))
    wr.add('enc', tf['enc'].astype(np.float32))
    wr.add('temporal_out', tf['temporal_out'].astype(np.float32))
    wr.add('logits', tf['logits'].astype(np.float32))
    wr.add('tokens', sampled['tokens'].astype(np.int32))
    wr.add('logits_sampled', sampled['logits'].astype(np.float32))
    wr.add('greedy_tokens', greedy['tokens'].astype(np.int32))
    wr.add('greedy_logits', greedy['logits'].astype(np.float32))
  print(f'Wrote {_TD / "depthformer_q8"}')
  print(json.dumps(results, indent=1))


if __name__ == '__main__':
  main()
