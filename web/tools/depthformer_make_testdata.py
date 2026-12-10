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

"""Writes Depthformer golden test vectors and checks the golden model vs JAX.

Usage (after depthformer_export.py, both float32 and float16):
  python web/tools/depthformer_make_testdata.py [--skip_jax]

Steps:
 1. Runs the float32 JAX model (magenta_rt.jax, MagentaRTMIDISmall with
    compute_dtype=float32) free-running with its own sampler (T=1.3,
    top_k=40) on the `long` conditioning schedule; its sampled tokens become
    the teacher tokens. It also runs JAX greedy (T=0, top_k=1) free-running.
 2. Runs the NumPy golden model (weights from the web bundle only) with
    teacher forcing on the same tokens and compares encoder output, temporal
    output and all per-level logits (and argmax) frame by frame; runs golden
    greedy free-running and compares tokens. Fails loudly beyond tolerance.
 3. Measures float16-bundle logit drift vs float32.
 4. Writes bundles under web/testdata/ (values from the golden model; the
    measured parity numbers are recorded in each bundle's meta):
      depthformer_short/    6 frames, boundary tensors + frame-0 per-layer
      depthformer_long/     64 frames (> 41-frame horizons), conditioning
                            changes at frames 24 and 44
      depthformer_sampled/  hash-sampler free run + greedy free run, with the
                            logits each draw saw, plus raw hash/noise vectors

All bundles index frames on axis 0. Token tensors hold unique ids (see
depthformer_golden.py); `forced` are the teacher tokens to feed back.
"""

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bundle  # pylint: disable=g-import-not-at-top
import depthformer_golden as golden  # pylint: disable=g-import-not-at-top

_REPO = pathlib.Path(__file__).resolve().parents[2]
_CKPT = (pathlib.Path.home()
         / 'Documents/Magenta/magenta-rt-v3/checkpoints/mrt2_small.safetensors')
_W32 = _REPO / 'web/models/mrt2_small/depthformer'
_W16 = _REPO / 'web/models/mrt2_small/depthformer_f16'
_OUT = _REPO / 'web/testdata'

SEED = 1234
TEMPERATURE = 1.3
TOP_K = 40
NUM_LONG = 64
NUM_SHORT = 6

# Tolerances (float32 round-off; see report in meta). Measured values are
# ~10x below these.
TOL_ENC = 1e-5
TOL_TEMPORAL = 2e-3  # |temporal_out| ~ 100
TOL_LOGITS = 2e-4  # |logits| ~ 10-25


# ----------------------------------------------------------------------------
# Conditioning schedules
# ----------------------------------------------------------------------------


def _load_styles():
  path = _REPO / 'web/models/styles.json'
  if path.exists():
    styles = json.loads(path.read_text())['styles']
    return {s['prompt']: s['tokens'] for s in styles}
  # Fallback: run MusicCoCa for the two prompts used here.
  from magenta_rt import musiccoca  # pylint: disable=g-import-not-at-top
  mc = musiccoca.MusicCoCa()
  return {p: [int(t) for t in np.ravel(mc.tokenize(mc.embed(p)))]
          for p in ('Disco Funk', 'Jazz Fusion')}


def _notes(onsets=(), held=(), masked=False):
  if masked:
    return [-1] * 128
  n = [0] * 128
  for p in held:
    n[p] = 1
  for p in onsets:
    n[p] = 2
  return n


def make_schedule(num_frames, styles):
  """Per-frame (cond tokens [144], description) with mid-stream changes."""
  a, b = styles['Disco Funk'], styles['Jazz Fusion']
  chord1, chord2 = (48, 52, 55, 60), (45, 48, 52, 57)  # C, Am
  cond, desc = [], []
  for f in range(num_frames):
    if f < 24:
      # Disco Funk, C chord onset on frame 0 then held, kick every 6 frames.
      notes = _notes(onsets=chord1 if f % 12 == 0 else (),
                     held=chord1 if f % 12 else ())
      c = golden.build_cond_tokens(
          style=a, notes=notes, drums=1 if f % 6 == 0 else 0,
          cfg_musiccoca=4.0, cfg_notes=2.0, cfg_drums=3.0)
      d = 'Disco Funk, C chord, kick/6, cfg 4/2/3'
    elif f < 44:
      # Jazz Fusion, Am chord + moving melody, drums masked.
      mel = 69 + (f % 4) * 2
      notes = _notes(onsets=(chord2 if f == 24 else ()) + (mel,),
                     held=chord2 if f > 24 else ())
      c = golden.build_cond_tokens(
          style=b, notes=notes, drums=-1,
          cfg_musiccoca=3.0, cfg_notes=1.0, cfg_drums=1.0)
      d = 'Jazz Fusion, Am chord + melody, drums masked, cfg 3/1/1'
    else:
      # Jazz Fusion, notes masked, drums on, different CFG.
      c = golden.build_cond_tokens(
          style=b, notes=_notes(masked=True), drums=1 if f % 4 == 0 else 0,
          cfg_musiccoca=5.0, cfg_notes=0.0, cfg_drums=2.0)
      d = 'Jazz Fusion, notes masked, hat/4, cfg 5/0/2'
    cond.append(c)
    desc.append(d)
  return np.stack(cond).astype(np.int32), desc


# ----------------------------------------------------------------------------
# JAX reference
# ----------------------------------------------------------------------------


class JaxReference:
  """Float32 JAX Depthformer (streaming sampler), batch 1."""

  def __init__(self, ckpt):
    import flax.traverse_util as tu  # pylint: disable=g-import-not-at-top
    import jax  # pylint: disable=g-import-not-at-top
    import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
    from safetensors import safe_open  # pylint: disable=g-import-not-at-top
    import sequence_layers.jax as sl  # pylint: disable=g-import-not-at-top
    from magenta_rt.jax import model  # pylint: disable=g-import-not-at-top
    self._jax, self._jnp, self._sl = jax, jnp, sl
    exp = model.MagentaRTMIDISmall()
    exp.compute_dtype = jnp.float32
    self._ed = exp.depthformer_config().make()
    f = safe_open(str(ckpt), 'np')
    pre = 'params/depthformer/'
    flat = {tuple(k[len(pre):].split('/')): f.get_tensor(k)
            for k in f.keys() if k.startswith(pre)}
    self._params = {'params': tu.unflatten_dict(flat)}
    rngs = {'params': jax.random.PRNGKey(42), 'random': jax.random.PRNGKey(0)}
    spec = jax.ShapeDtypeStruct([144], jnp.int32)
    ed = self._ed

    def init(params):
      return ed.apply(
          params, 1, spec, training=False, constants={}, rngs=rngs,
          method=lambda m, *a, **k: m.sampler.get_initial_state(*a, **k))

    def step(params, x, constants, state):
      (y, state, _), inter = ed.apply(
          params, x, state, training=False, constants=constants, rngs=rngs,
          mutable=['intermediates'],
          method=lambda m, x, s, **k: m.sampler.step_with_emits(x, s, **k))
      d = inter['intermediates']['decoder']
      return (y.values[0, 0], state, d['temporal_outputs'][0][0, 0],
              jnp.stack([v[0, 0] for v in d['depth_logits']]))

    def encode(params, x):
      return ed.apply(params, x, method=lambda m, x: m.encoder.body.layer(
          x, training=False)).values[0, 0]

    self._init = jax.jit(init)
    self._step = jax.jit(step)
    self._encode = jax.jit(encode)

  def run(self, conds, temperature, top_k):
    """Free-running generation. Returns tokens, enc, t_out, logits."""
    jnp = self._jnp
    state = self._init(self._params)
    consts = {'temperature': jnp.array([temperature], jnp.float32),
              'top_k': jnp.array([top_k], jnp.int32)}
    toks, encs, touts, logits = [], [], [], []
    for c in conds:
      x = self._sl.Sequence.from_values(c.reshape(1, 1, -1).astype(np.int32))
      y, state, t_out, lg = self._step(self._params, x, consts, state)
      encs.append(np.asarray(self._encode(self._params, x)))
      toks.append(np.asarray(y))
      touts.append(np.asarray(t_out))
      logits.append(np.asarray(lg))
    return (np.stack(toks).astype(np.int32), np.stack(encs),
            np.stack(touts), np.stack(logits))


def softcap_valid(raw_logits):
  """[T, 12, 12294] raw JAX depth logits -> [T, 12, 1024] soft-capped."""
  out = np.zeros(raw_logits.shape[:2] + (1024,), np.float32)
  for k in range(12):
    v = raw_logits[:, k, 6 + 1024 * k:6 + 1024 * (k + 1)].astype(np.float32)
    out[:, k] = np.tanh(v / np.float32(30)) * np.float32(30)
  return out


# ----------------------------------------------------------------------------
# Golden runs
# ----------------------------------------------------------------------------


def golden_run(w, conds, forced=None, temperature=TEMPERATURE, top_k=TOP_K,
               seed=SEED, trace_frames=()):
  state = golden.init_state(w)
  out = {'tokens': [], 'sampled': [], 'enc': [], 'temporal_in': [],
         'temporal_out': [], 'logits': []}
  traces = {}
  for f, c in enumerate(conds):
    tok, state, inter = golden.step(
        w, state, c, temperature=temperature, top_k=top_k, seed=seed,
        forced=None if forced is None else forced[f],
        trace_layers=f in trace_frames)
    out['tokens'].append(tok)
    for k in ('sampled', 'enc', 'temporal_in', 'temporal_out', 'logits'):
      out[k].append(inter[k])
    if f in trace_frames:
      traces[f] = inter
  return {k: np.stack(v) for k, v in out.items()}, traces


def _diff(a, b):
  d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))
  return float(d.max()), float(d.mean())


def compare(name, ref, got, tol):
  mx, mean = _diff(ref, got)
  scale = float(np.abs(ref).max())
  ok = mx <= tol
  print(f'  {name:34s} max|d|={mx:.3e} mean|d|={mean:.3e} '
        f'max|ref|={scale:.3g} {"OK" if ok else "FAIL"}')
  if not ok:
    raise AssertionError(f'{name}: max abs diff {mx} > {tol}')
  return {'max_abs_diff': mx, 'mean_abs_diff': mean, 'max_abs_ref': scale}


def per_frame_max(ref, got):
  d = np.abs(np.asarray(ref, np.float64) - np.asarray(got, np.float64))
  return d.reshape(d.shape[0], -1).max(1)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main():
  p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  p.add_argument('--skip_jax', action='store_true',
                 help='Skip the JAX comparison (teacher tokens then come '
                      'from the golden sampler).')
  args = p.parse_args()

  styles = _load_styles()
  conds, desc = make_schedule(NUM_LONG, styles)
  w32 = golden.Weights(_W32)
  parity = {}

  # 1. Teacher tokens (+ JAX reference).
  if not args.skip_jax:
    t0 = time.time()
    ref = JaxReference(_CKPT)
    print('JAX sampled run...')
    j_tok, j_enc, j_tout, j_raw = ref.run(conds, TEMPERATURE, TOP_K)
    print('JAX greedy run...')
    jg_tok, _, _, jg_raw = ref.run(conds, 0.0, 1)
    del ref
    print(f'  JAX runs took {time.time() - t0:.1f}s')
    teacher = j_tok
    j_logits = softcap_valid(j_raw)
    jg_logits = softcap_valid(jg_raw)
    del j_raw, jg_raw
  else:
    g, _ = golden_run(w32, conds)
    teacher = g['tokens']

  # 2. Golden, teacher-forced (with frame-0 layer trace).
  print('Golden teacher-forced run (float32 bundle)...')
  g32, traces = golden_run(w32, conds, forced=teacher, trace_frames=(0,))
  if not args.skip_jax:
    print(f'Golden vs JAX float32, teacher forced, {NUM_LONG} frames:')
    parity['encoder_out'] = compare('encoder output', j_enc, g32['enc'],
                                    TOL_ENC)
    parity['temporal_out'] = compare('temporal output', j_tout,
                                     g32['temporal_out'], TOL_TEMPORAL)
    parity['logits'] = compare('logits (12 levels, soft-capped)', j_logits,
                               g32['logits'], TOL_LOGITS)
    late = slice(42, NUM_LONG)
    parity['logits_frames_42_plus'] = compare(
        'logits, frames >= 42 only', j_logits[late], g32['logits'][late],
        TOL_LOGITS)
    parity['logits_max_abs_diff_per_frame'] = [
        float(x) for x in per_frame_max(j_logits, g32['logits'])]
    am_j, am_g = j_logits.argmax(-1), g32['logits'].argmax(-1)
    parity['argmax_agreement'] = float(np.mean(am_j == am_g))
    print(f'  per-level argmax agreement: {parity["argmax_agreement"]:.4f}')
    # The golden sampler must see the JAX sample inside the top-k set.
    in_topk = np.mean([
        golden.top_k_mask(g32['logits'][f, k], TOP_K)[
            teacher[f, k] - 6 - 1024 * k]
        for f in range(NUM_LONG) for k in range(12)])
    parity['jax_samples_inside_golden_topk'] = float(in_topk)
    print(f'  JAX samples inside golden top-{TOP_K}: {in_topk:.4f}')
    assert parity['argmax_agreement'] == 1.0
    assert in_topk == 1.0

  print('Golden greedy free run...')
  gg, _ = golden_run(w32, conds, temperature=0.0, top_k=1)
  if not args.skip_jax:
    same = gg['tokens'] == jg_tok
    parity['greedy_free_run_tokens_identical'] = bool(same.all())
    parity['greedy_free_run_frames'] = NUM_LONG
    parity['greedy_logits'] = compare('greedy free-run logits', jg_logits,
                                      gg['logits'], TOL_LOGITS)
    print(f'  greedy tokens identical over {NUM_LONG} frames: '
          f'{bool(same.all())}')
    assert same.all(), np.argwhere(~same)

  # 3. Float16 drift.
  f16 = {}
  if _W16.exists():
    print('Golden teacher-forced run (float16 bundle)...')
    w16 = golden.Weights(_W16)
    g16, _ = golden_run(w16, conds, forced=teacher)
    del w16
    for k in ('enc', 'temporal_out', 'logits'):
      mx, mean = _diff(g32[k], g16[k])
      f16[k] = {'max_abs_diff': mx, 'mean_abs_diff': mean}
    f16['argmax_agreement'] = float(
        np.mean(g32['logits'].argmax(-1) == g16['logits'].argmax(-1)))
    p32 = np.exp(g32['logits'].astype(np.float64))
    p32 /= p32.sum(-1, keepdims=True)
    lp16 = g16['logits'].astype(np.float64)
    lp16 = lp16 - np.log(np.exp(lp16).sum(-1, keepdims=True))
    lp32 = np.log(p32)
    f16['mean_kl_f32_to_f16'] = float(np.mean(np.sum(p32 * (lp32 - lp16), -1)))
    print('  float16 vs float32:', json.dumps(f16))
  else:
    print(f'  (no {_W16}; skipping float16 drift)')

  common_meta = {
      'producer': 'web/tools/depthformer_make_testdata.py',
      'weights': 'web/models/mrt2_small/depthformer (float32)',
      'values_from': 'depthformer_golden.py (NumPy float32)',
      'parity_vs_jax_float32': parity or 'skipped (--skip_jax)',
      'float16_bundle_drift_vs_float32': f16 or 'not measured',
      'teacher_tokens': (
          'JAX float32 free-running samples (T=1.3, top_k=40, JAX PRNG)'
          if not args.skip_jax else 'golden hash sampler'),
      'token_ids': 'unique ids; codec index = id - 6 - 1024 * level',
      'logits': 'soft-capped, valid range of each level only [.., 12, 1024]',
  }

  # 4a. Short bundle.
  _OUT.mkdir(parents=True, exist_ok=True)
  n = NUM_SHORT
  meta = dict(common_meta, name='depthformer_short', num_frames=n,
              conditioning=desc[:n],
              how=('Run golden.step for frames 0..n-1 from init_state with '
                   'cond[f] and forced=forced[f]; compare enc, temporal_out, '
                   'logits. frame0.* are per-layer activations of frame 0.'),
              frame0_tensors={
                  'tmp.{l}.after_sa/after_xa/out': 'residual stream [1024]',
                  'tmp.{l}.sa_probs': '[8, 2] (sink, current)',
                  'tmp.{l}.xa_probs': '[8, 2] (sink, current)',
                  'dep.L{k}.in': 'adapter output [768] at level k',
                  'dep.L{k}.layer{l}.out': 'depth layer l output [768]',
              })
  with bundle.BundleWriter(_OUT / 'depthformer_short', meta=meta) as wr:
    wr.add('cond', conds[:n])
    wr.add('forced', teacher[:n].astype(np.int32))
    wr.add('enc', g32['enc'][:n])
    wr.add('temporal_in', g32['temporal_in'][:n])
    wr.add('temporal_out', g32['temporal_out'][:n])
    wr.add('logits', g32['logits'][:n])
    for k, v in traces[0].items():
      if k.startswith(('tmp.', 'dep.')):
        wr.add('frame0.' + k, np.asarray(v, np.float32))

  # 4b. Long bundle.
  meta = dict(common_meta, name='depthformer_long', num_frames=NUM_LONG,
              conditioning_changes_at=[24, 44],
              conditioning=desc,
              how=('As depthformer_short, over 64 frames (> 41-frame '
                   'attention horizons: ring-buffer wraparound from frame '
                   '41). Logits are included for every frame.'))
  with bundle.BundleWriter(_OUT / 'depthformer_long', meta=meta) as wr:
    wr.add('cond', conds)
    wr.add('forced', teacher.astype(np.int32))
    wr.add('enc', g32['enc'])
    wr.add('temporal_out', g32['temporal_out'])
    wr.add('logits', g32['logits'])

  # 4c. Sampled bundle.
  print('Golden hash-sampler free run...')
  gs, _ = golden_run(w32, conds, temperature=TEMPERATURE, top_k=TOP_K,
                     seed=SEED)
  cases = [(1.3, 40), (1.0, 1024), (0.5, 5), (2.0, 250), (1.3, 1)]
  case_tokens = np.zeros([len(cases), NUM_LONG, 12], np.int32)
  for ci, (t, k) in enumerate(cases):
    for f in range(NUM_LONG):
      for lv in range(12):
        case_tokens[ci, f, lv] = golden.sample_level(
            gs['logits'][f, lv], t, k, SEED, f, lv)
  assert np.array_equal(case_tokens[0],
                        gs['tokens'] - 6 - 1024 * np.arange(12))
  hashes = np.stack([golden.pcg4d(
      np.full(1024, SEED, np.uint32), np.zeros(1024, np.uint32),
      np.full(1024, lv, np.uint32), np.arange(1024, dtype=np.uint32))[0]
                     for lv in range(12)])
  unif = np.stack([golden.hash_uniform(SEED, 0, lv, 1024) for lv in range(12)])
  gum = np.stack([golden.gumbel_noise(SEED, 0, lv, 1024) for lv in range(12)])
  # Accuracy of the f32 noise vs float64 ground truth.
  gum64 = -np.log(-np.log(unif.astype(np.float64)))
  noise_err = float(np.max(np.abs(gum - gum64)))
  meta = dict(
      common_meta, name='depthformer_sampled', num_frames=NUM_LONG,
      conditioning=desc, seed=SEED, temperature=TEMPERATURE, top_k=TOP_K,
      sampler_cases=[{'temperature': t, 'top_k': k} for t, k in cases],
      gumbel_f32_max_abs_err_vs_f64=noise_err,
      how=('tokens: golden.step free-running from init_state with the hash '
           'sampler (seed, T, top_k above); logits[f] are the logits each '
           'draw saw. greedy_tokens/greedy_logits: same with T=0, top_k=1. '
           'case_tokens[c, f, k] = sample_level(logits[f, k], case c, seed, '
           'frame f, level k) as a codebook index in [0, 1024): a pure '
           'sampler test. hash_frame0[k, i] = pcg4d(seed, 0, k, i).x; '
           'uniform_frame0 / gumbel_frame0 the derived f32 values.'))
  with bundle.BundleWriter(_OUT / 'depthformer_sampled', meta=meta) as wr:
    wr.add('cond', conds)
    wr.add('tokens', gs['tokens'])
    wr.add('logits', gs['logits'])
    wr.add('greedy_tokens', gg['tokens'])
    wr.add('greedy_logits', gg['logits'])
    wr.add('case_tokens', case_tokens)
    wr.add('hash_frame0', hashes.astype(np.uint32))
    wr.add('uniform_frame0', unif.astype(np.float32))
    wr.add('gumbel_frame0', gum.astype(np.float32))
  print(f'Gumbel f32 noise max abs err vs float64: {noise_err:.3e}')
  for name in ('depthformer_short', 'depthformer_long',
               'depthformer_sampled'):
    size = sum(f.stat().st_size for f in (_OUT / name).iterdir())
    print(f'Wrote {_OUT / name} ({size / 1e6:.1f} MB)')


if __name__ == '__main__':
  main()
