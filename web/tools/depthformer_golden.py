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

"""Reference ("golden") NumPy model of one mrt2_small Depthformer step.

This file is the specification the WebGPU engine implements. It depends only
on NumPy and on the weight bundle written by `depthformer_export.py` (it never
touches the checkpoint, JAX or sequence_layers), and it matches the float32
JAX model (`magenta_rt.jax`, `MagentaRTMIDISmall`) to float32 round-off; see
`depthformer_make_testdata.py`, which measures that on every regeneration.

All math is float32. `x @ y` on vectors is a plain dot product; summation
order is unspecified (it is the only source of differences vs. other
implementations besides transcendental functions).

==============================================================================
1. What one step computes (one frame = 40 ms of audio, 25 frames/s)
==============================================================================

    cond[144] (int) --encoder--> enc[256]
    prev_tokens[12] --embed+mean--> x[1024]
    x --12 temporal layers (self-attn over own past, cross-attn over enc
        past, FFN)--> t_out[1024]
    for level k = 0..11 (autoregressive over RVQ depth):
        h_k = t_out if k == 0 else dec.embed[token_{k-1}]       [1024]
        y = dep.adapter @ h_k                                    [768]
        y --2 depth layers (causal self-attn over levels 0..k)--> y
        y = LayerNorm(y); logits = dep.logits.w[rows_k] @ y + b  [1024]
        logits = 30 * tanh(logits / 30)
        token_k = sample(logits)  (+ level base, see below)
    new prev_tokens = tokens[12]

Output: 12 "unique" token ids. The codec wants per-level codebook indices:
`codec_index[k] = token[k] - 6 - 1024 * k` (= `convert_from_unique_codes`,
`(token - 6) % 1024`), each in [0, 1024).

==============================================================================
2. Conditioning tokens (input, 144 ints, already offset)
==============================================================================

    position  count  meaning (raw value)             token = raw + offset
    0..11     12     MusicCoCa RVQ tokens [0,1023]    raw + 7   (-1 -> 6)
    12..139   128    pianoroll per MIDI pitch:        raw + 7   (-1 -> 6)
                     -1 masked, 0 off, 1 held, 2 onset, 3 either
    140       1      drums: -1 masked, 0 none, 1 hit  raw + 7
    141..142  2      CFG bins (musiccoca, notes)      bin + 6
    143       1      CFG bin (drums)                  bin + 6

"raw -1" (masked / dropped out) maps to row 6, the dropout token. CFG scales
are discretized as in `magenta_rt.jax.system.discretize_cfg`:
`bin = round((clamp(v, -1, -1 + step * max_bin) + 1) / step)` with step 0.2 /
max_bin 40 (musiccoca, notes) and step 1.0 / max_bin 8 (drums); Python
`round` (half to even) in float64. Defaults: musiccoca 3.0 -> 20, notes 1.0
-> 10, drums 1.0 -> 2. See `build_cond_tokens`.

==============================================================================
3. Encoder (`encode`): embeddings + LayerNorm, NO transformer layers
==============================================================================

The `S` encoder spec of MagentaRTMIDISmall only sets the width (256); the
encoder body is `sl.Identity`, so there are no encoder layers.

    style = sum_{c<12} enc.style_table[c * 1031 + cond[c]]          [256]
    other = mean_{c<132} enc.cond_table[cond_row_base[c] + cond[12 + c]]
    e = 0.5 * (style + other)      # sl.Parallel MEAN of the two branches
    enc = LayerNorm(e; enc.ln.scale, enc.ln.bias, eps=1e-6)

cond_row_base (meta.conditioning.cond_channel_row_base): pianoroll channel p
-> 11 * p; drums -> 1408; cfg 0 -> 1417; cfg 1 -> 1464; cfg drums -> 1511.
(`enc.style_table` already includes the 768->256 projection.)

LayerNorm(x) = (x - mean(x)) / sqrt(var(x) + eps) * scale + bias, var is the
biased (population) variance mean((x - mean)^2).

==============================================================================
4. Temporal decoder (`temporal_stack`), 12 layers, D=1024, 8 heads x 128
==============================================================================

Input: x = mean_{k<12} dec.embed[prev_tokens[k]] (dec.embed already includes
the * 32 scale). Initially prev_tokens = [0] * 12 (SOS id 0, so x = row 0).

Each layer is "primer hybrid" pre+post RMSNorm residual blocks:

    x = x + RMS(SA(RMS(x; sa.pre_norm)); sa.post_norm)
    x = x + RMS(XA(RMS(x; xa.pre_norm), enc); xa.post_norm)
    x = x + RMS(FFN(RMS(x; ffn.pre_norm)); ffn.post_norm)

RMS(x; s) = x / sqrt(mean(x^2) + 1e-6) * s (scale used as-is, no "1 + s").
FFN(x) = ffn.w2 @ gelu_tanh(ffn.w1 @ x + ffn.b1) + ffn.b2, with
gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))).
No biases in attention. No positional encoding at all (NoPE). There is no
final norm after the last temporal layer.

Attention with one sink (both SA and XA, per head h, Dh=128):
    q = Wq x  (Wq rows already carry the per-dim scale 1/sqrt(Dh) etc.)
    keys   = [sink] + [cached keys of the last n frames] + [current key]
    logit_sink = q . sink_k[h]          (sink_k pre-divided, see export)
    logit_j    = q . k_j
    p = softmax over (sink, valid past, current)
    out_h = p_sink * sink_v[h] + sum_j p_j v_j
    SA/XA output = wo @ concat_h(out_h)
  * SA keys/values come from the layer input (after pre_norm): fused wqkv.
  * XA keys/values come from the ENCODER output enc[256] of this frame:
    fused wkv [2048, 256]; the query from the decoder stream: wq.
  * Horizon: each frame sees itself plus at most 41 previous frames (42
    real keys + sink). Cache slots that were never written are masked out
    (JAX gives them logit -1e9, i.e. exactly zero probability), so at frame
    f the number of valid past entries is n = min(f, 41).
  * There is no attention-logit soft cap.

==============================================================================
5. Depth decoder (`depth_level`), 2 layers, D=768, 6 heads x 128
==============================================================================

Run once per RVQ level k = 0..11, autoregressively. Its KV cache is reset at
the start of every frame (it is scratch, not persistent state). Input at
level 0 is the temporal output; at level k > 0 it is the scaled embedding of
the token chosen at level k-1 (the same `dec.embed` table as the temporal
input). Both go through `dep.adapter` [768, 1024] (no bias). Layers are the
same pre/post-RMSNorm blocks as above but with self-attention only, no sinks
and no cross-attention; level k attends to levels 0..k (causal; horizon 12).
Then LayerNorm(dep.final_ln, eps 1e-6) and the logits projection.

Only the 1024 logits of the current level matter: JAX masks everything
outside [6 + 1024 k, 6 + 1024 (k + 1)) to -0.7 * FLT_MAX before sampling,
so we compute only rows `6 + 1024 k + i` of `dep.logits.w` / `.b`
(i in [0, 1024)). Then soft cap: 30 * tanh(l / 30).

The token fed back (and emitted) is the unique id `6 + 1024 k + i`. With
teacher forcing (`forced[k] >= 0`) the forced token replaces the sample both
as output and as the next depth input / next frame's prev_tokens, exactly
like the JAX `forced_output` constant.

==============================================================================
6. Sampling (`sample_level`): web definition
==============================================================================

JAX semantics (depthformer._sample_categorical_with_temperature): restrict
to the level's 1024 logits l; keep i with l_i >= (k-th largest l), ties
included, k = clamp(top_k, 1, 1024); token = argmax_i (l_i + T * G_i) with
i.i.d. Gumbel noise G. That is a draw from softmax(l / T) over the top-k
set. We keep exactly that, replacing JAX's PRNG by a counter-based hash:

    h   = pcg4d(seed, frame, level, i).x            (u32 arithmetic, below)
    u   = (f32(h >> 9) + 0.5) * 2^-23               in (0, 1), exact in f32
    E   = -log(u)                     if u < 0.5
        = 2 z (c0 + z2 (c1 + z2 (... c7))), z = v / (2 - v), z2 = z * z,
          v = 1 - u (exact), c_n = 1 / (2n + 1)     if u >= 0.5
          (= -log(u) = 2 atanh(z); avoids log near 1, where WGSL's log
          only guarantees an absolute error of 2^-21)
    G   = -log(E)
    s_i = l_i + T * G_i               for i in the top-k set
    token index = argmax_i s_i, lowest i on exact ties

Greedy (T <= 0 or top_k == 1): token index = argmax_i l_i, lowest i on
ties. (JAX with top_k=1 and T>0 would break exact logit ties by noise; with
float logits this never happens in practice.)

pcg4d (Jarzynski & Olano 2020, "Hash Functions for GPU Rendering"), all u32
with wrap-around (WGSL u32 * and + wrap):
    v = v * 1664525 + 1013904223
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z
    v ^= v >> 16
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z
`frame` counts frames since `init_state` (state['frame']), `level` is 0..11,
`i` is the index within the level's 1024 logits.

Bit-exactness: given identical f32 logits, the only non-correctly-rounded
operations are log (x2), the division in z and, on some GPU compilers, FMA
contraction of `l + T * G`. All are relative errors of a few ulp, so the
result differs from this NumPy model only when the two best scores are
within ~1e-6 of each other (rare, ~1e-6 per draw). Different logits (e.g.
1e-5 matmul round-off) obviously can change the draw too.

==============================================================================
7. State (everything that persists between steps)
==============================================================================

    frame        int      frames done so far (also the hash counter)
    prev_tokens  int32[12]           unique ids of the previous frame (SOS=0)
    sa_k, sa_v   f32[12, 41, 8, 128] temporal self-attn K/V ring buffers
    xa_k, xa_v   f32[12, 41, 8, 128] temporal cross-attn K/V ring buffers
                                     (projected encoder outputs)

Ring buffer rule (per layer, both caches): during step `frame` the current
frame's key/value are used directly; slot j (0..40) is valid iff
j < min(frame, 41); after attention, the current K/V are written to slot
`frame % 41` (overwriting the oldest once full). JAX uses a
concat-and-slice window instead; softmax is permutation invariant, so this is
the same up to summation order. Depth decoder K/V (f32[2, 12, 6, 128] each)
are per-frame scratch, reset every frame.
"""

import json
import pathlib

import numpy as np

F32 = np.float32

# Sampling constants (section 6).
PCG_MUL = np.uint32(1664525)
PCG_INC = np.uint32(1013904223)
ATANH_COEFFS = tuple(F32(1.0 / (2 * n + 1)) for n in range(8))


# ----------------------------------------------------------------------------
# Weights
# ----------------------------------------------------------------------------


def _read_bundle(directory):
  """Minimal reader of the web bundle format (see web/tools/bundle.py)."""
  directory = pathlib.Path(directory)
  manifest = json.loads((directory / 'manifest.json').read_text())
  shards = [
      np.fromfile(directory / s['file'], dtype=np.uint8)
      for s in manifest['shards']
  ]
  tensors = {}
  for name, e in manifest['tensors'].items():
    raw = shards[e['shard']][e['offset']:e['offset'] + e['nbytes']]
    arr = np.frombuffer(raw, dtype=np.dtype(e['dtype']).newbyteorder('<'))
    tensors[name] = arr.reshape(e['shape'])
  return manifest['meta'], tensors


def dequantize_q8(packed, scales):
  """8-bit bundle matrix (`<name>.q`, `<name>.qs`) -> float32 [out, in].

  W[n, k] = int8 byte (k % 4) of word packed[n, k // 4] (little-endian)
  * scales[n, k // group]: one exact float32 product per weight. This is the
  reference the GPU q8 path is tested against (the GPU sums
  s * sum_k q_k x_k per group: the same math up to float32 round-off).
  """
  n = packed.shape[0]
  q = np.ascontiguousarray(packed.astype('<u4')).view(np.int8).reshape(n, -1)
  g = scales.shape[1]
  return (q.astype(F32).reshape(n, g, -1)
          * scales.astype(F32)[..., None]).reshape(n, -1)


class Weights:
  """Bundle tensors upcast to float32, plus the bundle meta.

  Reads the float32, float16 and 8-bit ("q8", see depthformer_export.py)
  bundles; q8 matrices are dequantized to float32 (`dequantize_q8`).
  """

  def __init__(self, directory):
    self.meta, tensors = _read_bundle(directory)
    self.t = {}
    for name, arr in tensors.items():
      if name.endswith('.qs'):
        continue
      if name.endswith('.q'):
        self.t[name[:-2]] = dequantize_q8(arr, tensors[name + 's'])
        continue
      self.t[name] = np.ascontiguousarray(arr, dtype=F32)
    m = self.meta
    self.num_t_layers = m['temporal']['num_layers']
    self.num_d_layers = m['depth']['num_layers']
    self.cond_row_base = np.asarray(
        m['conditioning']['cond_channel_row_base'], np.int64)

  def __getitem__(self, name):
    return self.t[name]


# ----------------------------------------------------------------------------
# Primitive ops
# ----------------------------------------------------------------------------


def linear(w, x, b=None):
  """y[out] = w[out, in] @ x[in] (+ b[out])."""
  y = w @ x
  return y if b is None else y + b


def rms_norm(x, scale, eps):
  """x / sqrt(mean(x^2) + eps) * scale."""
  ms = np.mean(np.square(x), dtype=F32)
  return x * (F32(1.0) / np.sqrt(ms + F32(eps))) * scale


def layer_norm(x, scale, bias, eps):
  mean = np.mean(x, dtype=F32)
  var = np.mean(np.square(x - mean), dtype=F32)
  return (x - mean) * (F32(1.0) / np.sqrt(var + F32(eps))) * scale + bias


def gelu_tanh(x):
  c = F32(np.sqrt(2.0 / np.pi))
  return F32(0.5) * x * (F32(1.0) + np.tanh(c * (x + F32(0.044715) * x**3)))


def softmax(z):
  z = z - np.max(z)
  e = np.exp(z)
  return e / np.sum(e)


def attend(q, k_past, v_past, num_valid, k_cur, v_cur, sink_k, sink_v):
  """Multi-head attention of one query against a cache + current (+ sink).

  Args:
    q: [H, Dh] scaled query.
    k_past, v_past: [S, H, Dh] cache; only the first `num_valid` slots
      are valid (ring order does not matter).
    num_valid: number of valid cache slots.
    k_cur, v_cur: [H, Dh] current step's key and value.
    sink_k, sink_v: [H, Dh] attention sink, or None (no sink).

  Returns:
    [H, Dh] per-head context vectors, and [H, 1 + num_valid + 1] (or
    [H, num_valid + 1] without sink) probabilities (sink first, current last).
  """
  keys = np.concatenate([k_past[:num_valid], k_cur[None]], 0)  # [n+1, H, Dh]
  vals = np.concatenate([v_past[:num_valid], v_cur[None]], 0)
  logits = np.einsum('hd,nhd->hn', q, keys)  # [H, n+1]
  if sink_k is not None:
    sink_logit = np.sum(q * sink_k, axis=-1, dtype=F32)  # [H]
    logits = np.concatenate([sink_logit[:, None], logits], 1)
    vals = np.concatenate([sink_v[None], vals], 0)
  p = np.stack([softmax(row) for row in logits])  # [H, n+1(+1)]
  out = np.einsum('hn,nhd->hd', p, vals)
  return out.astype(F32), p.astype(F32)


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------


def init_state(w):
  """Fresh streaming state (section 7)."""
  tm = w.meta['temporal']
  nl, hor = tm['num_layers'], tm['self_attn_past_horizon']
  xhor = tm['cross_attn_past_horizon']
  h, dh = tm['num_heads'], tm['head_dim']
  return {
      'frame': 0,
      'prev_tokens': np.full(
          [w.meta['target']['num_levels']], w.meta['target']['sos_id'],
          np.int32),
      'sa_k': np.zeros([nl, hor, h, dh], F32),
      'sa_v': np.zeros([nl, hor, h, dh], F32),
      'xa_k': np.zeros([nl, xhor, h, dh], F32),
      'xa_v': np.zeros([nl, xhor, h, dh], F32),
  }


def copy_state(state):
  return {k: (v.copy() if isinstance(v, np.ndarray) else v)
          for k, v in state.items()}


# ----------------------------------------------------------------------------
# Conditioning helpers (CPU side in the browser)
# ----------------------------------------------------------------------------


def discretize_cfg(value, step, max_bin, min_value=-1.0):
  max_value = min_value + step * max_bin
  clamped = max(min_value, min(max_value, value))
  return max(0, min(max_bin, int(round((clamped - min_value) / step))))


def build_cond_tokens(style=None, notes=None, drums=-1, cfg_musiccoca=3.0,
                      cfg_notes=1.0, cfg_drums=1.0):
  """144 model input ids from raw conditioning (section 2).

  Args:
    style: 12 MusicCoCa tokens in [0, 1024) or None (all masked).
    notes: 128 pianoroll states in {-1, 0, 1, 2, 3} or None (all masked).
    drums: -1, 0 or 1.
    cfg_musiccoca, cfg_notes, cfg_drums: CFG scales.

  Returns:
    int32[144].
  """
  style = [-1] * 12 if style is None else list(style)
  notes = [-1] * 128 if notes is None else list(notes)
  assert len(style) == 12 and len(notes) == 128
  raw = style + notes + [int(drums)]
  cfg = [discretize_cfg(cfg_musiccoca, 0.2, 40),
         discretize_cfg(cfg_notes, 0.2, 40),
         discretize_cfg(cfg_drums, 1.0, 8)]
  return np.array([r + 7 for r in raw] + [c + 6 for c in cfg], np.int32)


# ----------------------------------------------------------------------------
# Encoder (section 3)
# ----------------------------------------------------------------------------


def encode(w, cond):
  """cond: int[144] model ids -> enc[256]."""
  ns = w.meta['encoder']['style_channels']
  rows = w.meta['encoder']['style_rows_per_channel']
  style_rows = np.arange(ns) * rows + cond[:ns]
  style = np.sum(w['enc.style_table'][style_rows], axis=0, dtype=F32)
  other_rows = w.cond_row_base + cond[ns:]
  other = np.mean(w['enc.cond_table'][other_rows], axis=0, dtype=F32)
  e = F32(0.5) * (style + other)
  eps = w.meta['encoder']['layer_norm_eps']
  return layer_norm(e, w['enc.ln.scale'], w['enc.ln.bias'], eps)


# ----------------------------------------------------------------------------
# Temporal decoder (section 4)
# ----------------------------------------------------------------------------


def temporal_input(w, prev_tokens):
  """mean of scaled target embeddings of the previous frame's 12 tokens."""
  return np.mean(w['dec.embed'][prev_tokens], axis=0, dtype=F32)


def temporal_self_attention(w, l, x, state, num_valid):
  """Returns (sublayer output [1024], k_cur, v_cur, probs)."""
  tm = w.meta['temporal']
  h, dh = tm['num_heads'], tm['head_dim']
  p = f'tmp.{l}.sa.'
  qkv = linear(w[p + 'wqkv'], x).reshape(3, h, dh)
  q, k, v = qkv[0], qkv[1], qkv[2]
  ctx, probs = attend(q, state['sa_k'][l], state['sa_v'][l], num_valid,
                      k, v, w[p + 'sink_k'], w[p + 'sink_v'])
  return linear(w[p + 'wo'], ctx.reshape(-1)), k, v, probs


def temporal_cross_attention(w, l, x, enc, state, num_valid):
  """Returns (sublayer output [1024], k_cur, v_cur, probs)."""
  tm = w.meta['temporal']
  h, dh = tm['num_heads'], tm['head_dim']
  p = f'tmp.{l}.xa.'
  q = linear(w[p + 'wq'], x).reshape(h, dh)
  kv = linear(w[p + 'wkv'], enc).reshape(2, h, dh)
  k, v = kv[0], kv[1]
  ctx, probs = attend(q, state['xa_k'][l], state['xa_v'][l], num_valid,
                      k, v, w[p + 'sink_k'], w[p + 'sink_v'])
  return linear(w[p + 'wo'], ctx.reshape(-1)), k, v, probs


def ffn(w, p, x):
  hid = gelu_tanh(linear(w[p + 'w1'], x, w[p + 'b1']))
  return linear(w[p + 'w2'], hid, w[p + 'b2'])


def temporal_stack(w, x, enc, state, new_state, trace=None):
  """12 temporal layers. Reads `state` caches, writes `new_state` caches."""
  tm = w.meta['temporal']
  eps = tm['rms_norm_eps']
  frame = state['frame']
  n_sa = min(frame, tm['self_attn_past_horizon'])
  n_xa = min(frame, tm['cross_attn_past_horizon'])
  slot_sa = frame % tm['self_attn_past_horizon']
  slot_xa = frame % tm['cross_attn_past_horizon']
  for l in range(tm['num_layers']):
    p = f'tmp.{l}.'
    # Self-attention block.
    a, k, v, sa_probs = temporal_self_attention(
        w, l, rms_norm(x, w[p + 'sa.pre_norm'], eps), state, n_sa)
    x = x + rms_norm(a, w[p + 'sa.post_norm'], eps)
    new_state['sa_k'][l, slot_sa] = k
    new_state['sa_v'][l, slot_sa] = v
    x_after_sa = x
    # Cross-attention block (keys/values from the encoder output).
    a, k, v, xa_probs = temporal_cross_attention(
        w, l, rms_norm(x, w[p + 'xa.pre_norm'], eps), enc, state, n_xa)
    x = x + rms_norm(a, w[p + 'xa.post_norm'], eps)
    new_state['xa_k'][l, slot_xa] = k
    new_state['xa_v'][l, slot_xa] = v
    x_after_xa = x
    # Feed-forward block.
    x = x + rms_norm(
        ffn(w, p + 'ffn.', rms_norm(x, w[p + 'ffn.pre_norm'], eps)),
        w[p + 'ffn.post_norm'], eps)
    if trace is not None:
      trace[f'tmp.{l}.after_sa'] = x_after_sa
      trace[f'tmp.{l}.after_xa'] = x_after_xa
      trace[f'tmp.{l}.out'] = x
      trace[f'tmp.{l}.sa_probs'] = sa_probs
      trace[f'tmp.{l}.xa_probs'] = xa_probs
  return x


# ----------------------------------------------------------------------------
# Depth decoder (section 5)
# ----------------------------------------------------------------------------


def init_depth_scratch(w):
  dm = w.meta['depth']
  shape = [dm['num_layers'], dm['past_horizon'], dm['num_heads'],
           dm['head_dim']]
  return {'k': np.zeros(shape, F32), 'v': np.zeros(shape, F32)}


def depth_level(w, level, h_in, scratch, trace=None):
  """One depth step. h_in: [1024]. Returns soft-capped logits [1024]."""
  dm = w.meta['depth']
  tg = w.meta['target']
  eps = dm['rms_norm_eps']
  nh, dh = dm['num_heads'], dm['head_dim']
  y = linear(w['dep.adapter'], h_in)  # [768]
  if trace is not None:
    trace[f'dep.L{level}.in'] = y
  for l in range(dm['num_layers']):
    p = f'dep.{l}.'
    qkv = linear(w[p + 'sa.wqkv'], rms_norm(y, w[p + 'sa.pre_norm'], eps))
    qkv = qkv.reshape(3, nh, dh)
    ctx, _ = attend(qkv[0], scratch['k'][l], scratch['v'][l], level,
                    qkv[1], qkv[2], None, None)
    scratch['k'][l, level] = qkv[1]
    scratch['v'][l, level] = qkv[2]
    a = linear(w[p + 'sa.wo'], ctx.reshape(-1))
    y = y + rms_norm(a, w[p + 'sa.post_norm'], eps)
    y = y + rms_norm(
        ffn(w, p + 'ffn.', rms_norm(y, w[p + 'ffn.pre_norm'], eps)),
        w[p + 'ffn.post_norm'], eps)
    if trace is not None:
      trace[f'dep.L{level}.layer{l}.out'] = y
  y = layer_norm(y, w['dep.final_ln.scale'], w['dep.final_ln.bias'],
                 dm['final_layer_norm_eps'])
  base = tg['num_reserved'] + level * tg['codebook_size']
  rows = slice(base, base + tg['codebook_size'])
  logits = linear(w['dep.logits.w'][rows], y, w['dep.logits.b'][rows])
  cap = F32(tg['logit_soft_cap'])
  return np.tanh(logits / cap) * cap


# ----------------------------------------------------------------------------
# Sampling (section 6)
# ----------------------------------------------------------------------------


def pcg4d(x, y, z, w_):
  """Vectorized pcg4d over uint32 arrays; returns the 4 output words."""
  v = [np.asarray(a, np.uint32).copy() for a in (x, y, z, w_)]
  v = [a * PCG_MUL + PCG_INC for a in v]
  v[0] += v[1] * v[3]; v[1] += v[2] * v[0]
  v[2] += v[0] * v[1]; v[3] += v[1] * v[2]
  v = [a ^ (a >> np.uint32(16)) for a in v]
  v[0] += v[1] * v[3]; v[1] += v[2] * v[0]
  v[2] += v[0] * v[1]; v[3] += v[1] * v[2]
  return v


def hash_uniform(seed, frame, level, n):
  """u[i] in (0, 1), f32, for i in range(n)."""
  i = np.arange(n, dtype=np.uint32)
  h = pcg4d(np.full(n, seed, np.uint32), np.full(n, frame, np.uint32),
            np.full(n, level, np.uint32), i)[0]
  return ((h >> np.uint32(9)).astype(F32) + F32(0.5)) * F32(2.0**-23)


def neg_log_uniform(u):
  """E = -log(u) (an Exp(1) variate), accurate in relative terms."""
  u = u.astype(F32)
  small = -np.log(np.where(u < F32(0.5), u, F32(0.5)))
  v = F32(1.0) - u  # exact for u >= 0.5
  z = v / (F32(2.0) - v)
  z2 = z * z
  s = ATANH_COEFFS[-1] * np.ones_like(z)
  for c in reversed(ATANH_COEFFS[:-1]):
    s = s * z2 + c
  large = F32(2.0) * z * s
  return np.where(u < F32(0.5), small, large).astype(F32)


def gumbel_noise(seed, frame, level, n):
  return (-np.log(neg_log_uniform(hash_uniform(seed, frame, level, n))))


def top_k_mask(logits, top_k):
  """True for logits >= the k-th largest (ties included)."""
  k = int(np.clip(top_k, 1, logits.shape[-1]))
  kth = np.sort(logits)[-k]
  return logits >= kth


def sample_level(logits, temperature, top_k, seed, frame, level):
  """Index in [0, 1024) within the level (section 6)."""
  logits = logits.astype(F32)
  temperature = F32(temperature)
  if temperature <= 0 or int(top_k) == 1:
    return int(np.argmax(logits))  # first maximal index
  keep = top_k_mask(logits, top_k)
  g = gumbel_noise(seed, frame, level, logits.shape[-1])
  scores = logits + temperature * g
  scores = np.where(keep, scores, F32(-np.inf))
  return int(np.argmax(scores))


# ----------------------------------------------------------------------------
# One streaming step
# ----------------------------------------------------------------------------


def step(w, state, cond, temperature=1.3, top_k=40, seed=0, forced=None,
         trace_layers=False):
  """Runs one frame.

  Args:
    w: Weights.
    state: state dict from init_state / a previous step (not modified).
    cond: int[144] conditioning token ids (section 2).
    temperature, top_k, seed: sampling parameters (section 6).
    forced: optional int[12] unique token ids; entries >= 0 replace the
      sample at that level (teacher forcing), -1 means "sample".
    trace_layers: also record per-layer activations in `inter`.

  Returns:
    tokens int32[12] (unique ids), new_state, inter (dict of intermediates:
    'enc' [256], 'temporal_in' [1024], 'temporal_out' [1024], 'logits'
    [12, 1024] soft-capped valid-range logits, 'sampled' int32[12] the sampler
    choice before forcing; plus per-layer tensors when trace_layers).
  """
  tg = w.meta['target']
  cond = np.asarray(cond, np.int64)
  new_state = copy_state(state)
  trace = {} if trace_layers else None
  inter = {}

  enc = encode(w, cond)
  x = temporal_input(w, state['prev_tokens'])
  inter['enc'] = enc
  inter['temporal_in'] = x
  t_out = temporal_stack(w, x, enc, state, new_state, trace)
  inter['temporal_out'] = t_out

  scratch = init_depth_scratch(w)
  tokens = np.zeros([tg['num_levels']], np.int32)
  sampled = np.zeros([tg['num_levels']], np.int32)
  all_logits = np.zeros([tg['num_levels'], tg['codebook_size']], F32)
  h_in = t_out
  for level in range(tg['num_levels']):
    logits = depth_level(w, level, h_in, scratch, trace)
    all_logits[level] = logits
    base = tg['num_reserved'] + level * tg['codebook_size']
    idx = sample_level(logits, temperature, top_k, seed, state['frame'],
                       level)
    sampled[level] = base + idx
    tok = sampled[level]
    if forced is not None and forced[level] >= 0:
      tok = int(forced[level])
    tokens[level] = tok
    h_in = w['dec.embed'][tok]

  inter['logits'] = all_logits
  inter['sampled'] = sampled
  if trace is not None:
    inter.update(trace)
  new_state['prev_tokens'] = tokens.copy()
  new_state['frame'] = state['frame'] + 1
  return tokens, new_state, inter


def to_codec_indices(tokens, meta):
  """Unique ids -> per-level codebook indices (convert_from_unique_codes)."""
  tg = meta['target']
  return ((np.asarray(tokens) - tg['num_reserved'])
          % tg['codebook_size']).astype(np.int32)
