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

"""Golden NumPy model of the streaming mrt2_small SpectroStream decoder.

THIS FILE IS THE SPECIFICATION for the WebGPU port of the codec decode path:
one streaming step maps one frame of 12 RVQ tokens (each in [0, 1024)) to
1920 samples (40 ms) of 48 kHz stereo audio. It reproduces, to float32
round-off, what `MagentaRTSampler` (magenta_rt/jax/system.py) computes with
`quantizer.codes_to_embeddings_layer`, `embeddings_to_waveform_layer` (=
SpectroStream decoder + inverse STFT, sequence_layers `step`) and
`_float_samples_to_int16`. Weights come ONLY from the web bundle written by
codec_export.py. Pure NumPy, float32 compute, no FFT. Every step's token
frame is assumed valid (as in the system, which always feeds a sampled
frame); sequence_layers' invalid-frame masking is only modelled where it
matters, in the lookahead (step 11).

Notation
--------
Activations are [G, T, F, C] float32, row-major, C fastest (NHWC):
  G  group (= audio channel after the split; 1 before it),
  T  time (STFT frames, hop 480 samples = 10 ms; 4 per step at the end),
  F  frequency (STFT bins at the end: 480),
  C  channels.
Convolution kernels are [kt, kf, Cin, Cout] (JAX HWIO, never flipped).
ELU(x) = x if x > 0 else exp(x) - 1 (alpha 1; use expm1 for accuracy).

Per-step pipeline (shapes for ONE step; G=2 groups share weights)
-------------------------------------------------------------------
 0. rvq_lookup        tokens[12] -> e[256] = sum_q codebooks[q, tokens[q]]
                      (q = 0..11 summed in order; levels 12..63 unused).
 1. input layer       (stateless; a residual of 1x1 convs on a 1x1 image)
                      h = e@W_first + b_first + ELU(e@W_b1 + b_b1)@W_b2 + b_b2
                      [256] -> [2560] -> reshape [T=1, F=5, C=512]
                      (h[f, c] = v[f * 512 + c]).
 2. iru (input residual unit), T=1, F=5, C=512 -> 512:
      a = conv3x3(ELU(h)); b = conv3x3(ELU(a)); out = h + b.
 3. block0  stride (2,1): [1, 1,5,512] -> [1, 2,5,1024]
 -- split channels: [1,2,5,1024] -> [G=2, 2,5,512] (g = c // 512; group 0
    becomes the left audio channel, group 1 the right) ----------------------
 4. block1  stride (2,2): [2, 2, 5,512] -> [2, 4, 10,256]
 5. block2  stride (1,2): [2, 4,10,256] -> [2, 4, 20,256]
 6. block3  stride (1,2): [2, 4,20,256] -> [2, 4, 40,256]
 7. block4  stride (1,3): [2, 4,40,256] -> [2, 4,120,128]
 8. block5  stride (1,2): [2, 4,120,128]-> [2, 4,240,128]
 9. block6  stride (1,2): [2, 4,240,128]-> [2, 4,480, 64]
    Every block (an "upsampling residual block") is
      u   = convT_k(ELU(x))           kernel (max(3,2st), max(3,2sf)), stride
      v   = conv3x3(ELU(u))
      sc  = upsample(conv1x1(x)) if Cin != Cout else upsample(x)
      out = v + sc
    upsample = nearest-neighbour repeat by the stride in T and F.
10. output conv7x7(ELU(x)): [2, 4,480,64] -> [2, 4,480,2]; channel 0 = Re,
    channel 1 = Im of STFT bin f (f = 0..479; the Nyquist bin 480 is 0).
11. lookahead: the first 4 STFT frames of the stream (= all frames of step
    0) are replaced by zeros (sl.Lookahead(4) marks them invalid; the
    overlap-add zeroes invalid frames). Nothing is dropped or delayed, and
    all state (conv histories, carries) is still updated normally in step 0.
    So step 0 always outputs 1920 zeros, and the OLA tail after step 0 is 0.
12. iSTFT synthesis: frame[g, m, n] = sum_k Re[g,m,k] basis[k,0,n]
                                    + Im[g,m,k] basis[k,1,n],  n < 960.
    basis = window * real inverse DFT (N = 960), precomputed (see below).
13. overlap-add, hop 480: 4 frames of 960 + 480-sample tail -> 1920 samples
    per group. audio[s, g] (s < 1920) is the float output in ~[-1, 1].
14. int16 = round_half_even(32767.5 * clip(0.5 * audio, -1, 1) - 0.5).

Streaming convolution semantics (time is causal everywhere)
-----------------------------------------------------------
conv2d (stride 1, kt x kf; sequence_layers Conv2D, time_padding 'semicausal'
which for stride 1 equals causal; spatial padding (kf-1)//2 each side):
  state hist[G, kt-1, F, Cin] = last kt-1 INPUT frames (after the ELU), zeros
  at start. x_ext = concat(hist, x) along T: [G, kt-1+T, F, Cin]; freq is
  zero-padded by (kf-1)//2 on both sides (pf = 1 for 3x3, 3 for 7x7).
    y[g,t,f,co] = b[co] + sum_{jt,jf,ci} x_ext[g, t+jt, f+jf-pf, ci]
                                         * w[jt, jf, ci, co]
  new hist = x_ext[:, T:] (the last kt-1 frames). Output frame t uses input
  frames t-(kt-1) .. t: no lookahead.

conv2d_transpose (Conv2DTranspose, time 'causal', freq 'same'; stride st,sf):
  It is a correlation of the zero-stuffed input with the UNFLIPPED kernel. As
  a scatter: input (i_t, i_f) adds x[i_t, i_f] @ w[jt, jf] into output
    o_t = st * i_t + (kt - 1) - jt,   o_f = sf * i_f + pf - jf,
  with pf = freq left pad (1 for kf=3,sf=1; 2 for kf=4,sf=2; 4 for kf=6,sf=3)
  and outputs with o_f outside [0, F*sf) discarded. Equivalent gather (one
  thread per output): y[o_t, o_f] = sum over (jt, jf) with
  (o_t + jt - (kt-1)) % st == 0 and (o_f + jf - pf) % sf == 0 of
  x[(o_t + jt - (kt-1)) / st, (o_f + jf - pf) / sf] @ w[jt, jf]
  (skip taps whose input index is out of range).
  In time, one step's T inputs produce st*T + (kt-st) partial output rows.
  state carry[G, kt-st, F*sf, Cout] = PRE-BIAS partial sums of the last kt-st
  rows of the previous step; it is added to rows 0..kt-st-1 of this step's
  partial sums. The first st*T rows (+ bias) are this step's output; the last
  kt-st rows (without bias) become the new carry. Here kt-st = 2 for every
  transposed conv (kt=4,st=2 and kt=3,st=1).
  In a gather formulation the carry is equivalent to keeping a history of
  the last ceil((kt-st)/st) INPUT frames (ELU'd) instead of partial sums:
  1 frame for kt=4,st=2 and 2 frames for kt=3,st=1 (which then is just a
  causal 3-tap conv in time with the time taps reversed). Either realisation
  is fine; only the outputs are specified.

conv1x1: y = x @ w + b per (g, t, f) position (stateless).

Inverse STFT as a fixed linear map (no FFT on the GPU)
------------------------------------------------------
irfft(n=960) of X[0..480] with X[480] = 0 and Im X[0] ignored:
  x[n] = (1/960)(Re X0 + 2 sum_{k=1}^{479} (Re Xk cos(2 pi k n/960)
                                           - Im Xk sin(2 pi k n/960)))
then multiplied by the synthesis window
  win[n] = hann[n] / (hann[n]^2 + hann[(n+480) % 960]^2),
  hann[n] = 0.5 - 0.5 cos(2 pi n / 960)  (periodic)
(sequence_layers inverse_stft_window_fn). Both are folded into
istft/basis[480 bins, 2 (re, im), 960 samples]: one [960 x 960] matrix per
frame, i.e. a 960-in/960-out matmul per (group, frame), 7.4 MMAC per step in
total. The overlap-add (hop 480, frame 960) then sums the second half of
frame m-1 with the first half of frame m; with the tail of the previous step
as "frame -1". (Equivalently the whole iSTFT is a 1-D transposed convolution
over time with kernel basis, stride 480.)

State (all zeros at start, except the lookahead counter)
--------------------------------------------------------
  iru/conv_a/hist      [1, 2,   5, 512]   conv history (ELU'd inputs)
  iru/conv_b/hist      [1, 2,   5, 512]
  block0/convT/carry   [1, 2,   5,1024]   transposed-conv pre-bias carry
  block0/conv/hist     [1, 2,   5,1024]
  block1/convT/carry   [2, 2,  10, 256]
  block1/conv/hist     [2, 2,  10, 256]
  block2/convT/carry   [2, 2,  20, 256]
  block2/conv/hist     [2, 2,  20, 256]
  block3/convT/carry   [2, 2,  40, 256]
  block3/conv/hist     [2, 2,  40, 256]
  block4/convT/carry   [2, 2, 120, 128]
  block4/conv/hist     [2, 2, 120, 128]
  block5/convT/carry   [2, 2, 240, 128]
  block5/conv/hist     [2, 2, 240, 128]
  block6/convT/carry   [2, 2, 480,  64]
  block6/conv/hist     [2, 2, 480,  64]
  output/conv/hist     [2, 6, 480,  64]
  istft/ola_tail       [2, 480]           second half of the last frame
  lookahead/countdown  int, starts at 4   frames still to be zeroed
(meta['state'] in the bundle lists the same.) Nothing else is carried: the
RVQ lookup, input layer and 1x1/upsample shortcuts are stateless.

Latency
-------
The streaming path has no algorithmic lookahead: step n's 1920 samples
depend only on tokens 0..n. Samples [1920 n, 1920 n + 1920) are final when
step n returns (the last frame's second half sits in the OLA tail until the
next step). Relative to the offline (`layer`) decode, which drops the first 4
STFT frames (decoder_lookahead = 1 token frame = 4 STFT frames), the streamed
audio is delayed by 1920 samples (one step, 40 ms): step 0 outputs zeros, and
step n >= 1 outputs offline samples [1920 (n-1), 1920 n), i.e. the time span
of token frame n-1 rendered with one token frame of lookahead (tokens <= n).
The system emits these samples as-is (the int16 output of step 0 is zeros).
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bundle  # pylint: disable=g-import-not-at-top

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE = REPO_ROOT / 'web/models/mrt2_small/codec'

BLOCK_NAMES = ('block0', 'block1', 'block2', 'block3', 'block4', 'block5',
               'block6')


# ---------------------------------------------------------------------------
# Weights.
# ---------------------------------------------------------------------------


class Weights:
  """All decoder tensors from a codec bundle, as float32 arrays."""

  def __init__(self, bundle_dir=DEFAULT_BUNDLE):
    b = bundle.Bundle(bundle_dir)
    self.meta = b.meta
    # Weights may be stored as float16; compute is always float32.
    self.t = {n: np.array(b[n], dtype=np.float32) for n in b.names()}
    self.blocks = {blk['name']: blk for blk in self.meta['blocks']}

  def __getitem__(self, name):
    return self.t[name]


# ---------------------------------------------------------------------------
# One function per layer type.
# ---------------------------------------------------------------------------


def elu(x):
  """ELU with alpha = 1: x if x > 0 else exp(x) - 1."""
  return np.where(x > 0, x, np.expm1(np.minimum(x, 0))).astype(np.float32)


def rvq_lookup(codebooks, tokens):
  """Sum of one embedding row per RVQ level.

  Args:
    codebooks: [Q=12, K=1024, D=256] float32.
    tokens: [12] ints in [0, 1024).

  Returns:
    [256] float32: codebooks[0, tokens[0]] + ... + codebooks[11, tokens[11]],
    accumulated in level order.
  """
  emb = np.zeros(codebooks.shape[-1], np.float32)
  for q, token in enumerate(tokens):
    emb = emb + codebooks[q, int(token)]
  return emb


def conv1x1(x, w, b):
  """Pointwise conv / dense layer. x [..., Cin], w [Cin, Cout], b [Cout]."""
  return (x @ w + b).astype(np.float32)


def upsample_nearest(x, stride):
  """Repeats x [G, T, F, C] by stride = (st, sf) along T and F."""
  st, sf = stride
  return np.repeat(np.repeat(x, st, axis=1), sf, axis=2)


def conv2d_causal(x, hist, w, b):
  """Streaming stride-1 Conv2D, causal in time, 'same' in frequency.

  Args:
    x: [G, T, F, Cin] this step's input frames.
    hist: [G, kt-1, F, Cin] the previous kt-1 input frames (state).
    w: [kt, kf, Cin, Cout].
    b: [Cout].

  Returns:
    y: [G, T, F, Cout].
    new_hist: [G, kt-1, F, Cin] = last kt-1 frames of concat(hist, x).
  """
  kt, kf = w.shape[:2]
  g, t, f, _ = x.shape
  pf = (kf - 1) // 2
  x_ext = np.concatenate([hist, x], axis=1)            # [G, kt-1+T, F, Cin]
  x_pad = np.pad(x_ext, ((0, 0), (0, 0), (pf, kf - 1 - pf), (0, 0)))
  y = np.zeros((g, t, f, w.shape[3]), np.float32)
  for jt in range(kt):
    for jf in range(kf):
      y += x_pad[:, jt:jt + t, jf:jf + f, :] @ w[jt, jf]
  y += b
  new_hist = x_ext[:, t:]
  return y, new_hist


def conv2d_transpose_causal(x, carry, w, b, stride, pad_f_left):
  """Streaming Conv2DTranspose: causal in time, 'same' in frequency.

  Args:
    x: [G, T, F, Cin].
    carry: [G, kt-st, F*sf, Cout] pre-bias partial sums from the last step.
    w: [kt, kf, Cin, Cout] (unflipped; see module docstring for the index
      mapping).
    b: [Cout].
    stride: (st, sf).
    pad_f_left: pf, frequency left padding of the 'same' transposed conv.

  Returns:
    y: [G, T*st, F*sf, Cout].
    new_carry: [G, kt-st, F*sf, Cout].
  """
  kt, kf, _, cout = w.shape
  st, sf = stride
  g, t, f, _ = x.shape
  t_full = t * st + (kt - st)
  f_out = f * sf
  off = kf - 1  # Margin so that o_f = pf - jf + sf * i_f >= -off is in range.
  acc = np.zeros((g, t_full, f_out + 2 * kf, cout), np.float32)
  for jt in range(kt):
    for jf in range(kf):
      contrib = x @ w[jt, jf]                         # [G, T, F, Cout]
      ot = (kt - 1) - jt                              # o_t = ot + st * i_t
      of = off + pad_f_left - jf                      # o_f = of + sf * i_f
      acc[:, ot:ot + st * t:st, of:of + sf * f:sf] += contrib
  acc = acc[:, :, off:off + f_out]                    # [G, t_full, F*sf, C]
  acc[:, :kt - st] += carry
  y = acc[:, :t * st] + b
  new_carry = acc[:, t * st:]
  return y, new_carry


def istft_frames(spec, basis):
  """Windowed real inverse DFT of each frame as a matmul.

  Args:
    spec: [G, M, 480, 2] (Re, Im) per STFT bin.
    basis: [480, 2, 960].

  Returns:
    [G, M, 960] windowed time-domain frames.
  """
  g, m = spec.shape[:2]
  return (spec.reshape(g, m, -1) @ basis.reshape(-1, basis.shape[-1])
          ).astype(np.float32)


def overlap_add(frames, tail, hop):
  """Streaming overlap-add.

  Args:
    frames: [G, M, L] windowed frames (L = 960).
    tail: [G, L - hop] = not-yet-emitted part of the previous frames.
    hop: frame step (480).

  Returns:
    out: [G, M * hop] samples, final for this step.
    new_tail: [G, L - hop].
  """
  g, m, frame_len = frames.shape
  buf = np.zeros((g, m * hop + frame_len - hop), np.float32)
  buf[:, :frame_len - hop] += tail
  for i in range(m):
    buf[:, i * hop:i * hop + frame_len] += frames[:, i]
  return buf[:, :m * hop], buf[:, m * hop:]


def float_to_int16(audio, gain=0.5):
  """system._float_samples_to_int16, in float32 like JAX."""
  s = np.clip(np.float32(gain) * audio.astype(np.float32), -1, 1)
  s = np.round(np.float32(32767.5) * s - np.float32(0.5))  # Half to even.
  return s.astype(np.int16)


def upsampling_residual_block(x, state, weights, blk):
  """One decoder_i block. x [G, T, F, Cin] -> [G, T*st, F*sf, Cout]."""
  name = blk['name']
  stride = tuple(blk['stride'])
  u, state[f'{name}/convT/carry'] = conv2d_transpose_causal(
      elu(x), state[f'{name}/convT/carry'], weights[f'{name}/convT/w'],
      weights[f'{name}/convT/b'], stride, blk['convt_pad_f_left'])
  v, state[f'{name}/conv/hist'] = conv2d_causal(
      elu(u), state[f'{name}/conv/hist'], weights[f'{name}/conv/w'],
      weights[f'{name}/conv/b'])
  sc = x
  if blk['shortcut_conv']:
    sc = conv1x1(sc, weights[f'{name}/shortcut/w'],
                 weights[f'{name}/shortcut/b'])
  sc = upsample_nearest(sc, stride)
  return v + sc


# ---------------------------------------------------------------------------
# Streaming step.
# ---------------------------------------------------------------------------


def init_state(weights):
  """All-zero buffers (shapes from meta['state']); lookahead countdown 4."""
  state = {}
  for s in weights.meta['state']:
    state[s['name']] = np.full(s['shape'], s['init'], dtype=s['dtype'])
  return state


def step(weights, state, tokens):
  """Decodes one frame of 12 RVQ tokens.

  Args:
    weights: Weights.
    state: dict from init_state() or a previous step (not modified).
    tokens: [12] ints in [0, 1024).

  Returns:
    audio: [1920, 2] float32.
    new_state: dict.
    intermediates: dict name -> array, every layer output of this step.
  """
  w = weights
  meta = w.meta
  state = dict(state)
  inter = {}
  tokens = np.asarray(tokens)
  assert tokens.shape == (meta['rvq']['num_levels'],), tokens.shape
  assert np.all((tokens >= 0) & (tokens < meta['rvq']['codebook_size']))

  # 0. RVQ: [12] -> [256].
  emb = rvq_lookup(w['rvq/codebooks'], tokens)
  inter['rvq'] = emb

  # 1. Input layer: [256] -> [2560] -> [G=1, T=1, F=5, C=512].
  main = conv1x1(emb, w['input/first/w'], w['input/first/b'])
  sc = conv1x1(elu(conv1x1(emb, w['input/b1/w'], w['input/b1/b'])),
               w['input/b2/w'], w['input/b2/b'])
  il = meta['input_layer']
  x = (main + sc).reshape(1, 1, il['bins'], il['channels'])
  inter['input'] = x

  # 2. Input residual unit: [1, 1, 5, 512] -> same.
  a, state['iru/conv_a/hist'] = conv2d_causal(
      elu(x), state['iru/conv_a/hist'], w['iru/conv_a/w'], w['iru/conv_a/b'])
  bb, state['iru/conv_b/hist'] = conv2d_causal(
      elu(a), state['iru/conv_b/hist'], w['iru/conv_b/w'], w['iru/conv_b/b'])
  x = x + bb
  inter['iru'] = x

  # 3. block0: [1, 1, 5, 512] -> [1, 2, 5, 1024].
  x = upsampling_residual_block(x, state, w, w.blocks['block0'])
  inter['block0'] = x

  # Split channels into groups (audio channels): [1, 2, 5, 1024] ->
  # [2, 2, 5, 512]; group g takes channels [512 g, 512 g + 512).
  num_groups = meta['num_groups']
  _, t, f, c = x.shape
  x = x.reshape(t, f, num_groups, c // num_groups).transpose(2, 0, 1, 3)

  # 4.-9. block1..block6 (weights shared by both groups):
  # [2, 2, 5, 512] -> [2, 4, 10, 256] -> [2, 4, 20, 256] -> [2, 4, 40, 256]
  # -> [2, 4, 120, 128] -> [2, 4, 240, 128] -> [2, 4, 480, 64].
  for name in BLOCK_NAMES[1:]:
    x = upsampling_residual_block(x, state, w, w.blocks[name])
    inter[name] = x

  # 10. Output conv: [2, 4, 480, 64] -> [2, 4, 480, 2] (Re, Im per bin).
  spec, state['output/conv/hist'] = conv2d_causal(
      elu(x), state['output/conv/hist'], w['output/conv/w'],
      w['output/conv/b'])
  inter['output'] = spec

  # 11. Lookahead: zero the first `countdown` STFT frames of the stream.
  countdown = int(state['lookahead/countdown'])
  num_frames = spec.shape[1]
  if countdown > 0:
    spec = spec.copy()
    spec[:, :min(countdown, num_frames)] = 0.0
  state['lookahead/countdown'] = np.array(
      max(0, countdown - num_frames), np.int32)

  # 12. iSTFT synthesis matmul: [2, 4, 480, 2] -> [2, 4, 960].
  frames = istft_frames(spec, w['istft/basis'])
  inter['istft_frames'] = frames

  # 13. Overlap-add: [2, 4, 960] + tail [2, 480] -> [2, 1920].
  out, state['istft/ola_tail'] = overlap_add(
      frames, state['istft/ola_tail'], meta['istft']['hop'])
  audio = np.ascontiguousarray(out.T)                 # [1920, 2]
  inter['audio'] = audio
  return audio, state, inter


def decode(weights, tokens, state=None):
  """Decodes [N, 12] tokens frame by frame. Returns ([N*1920, 2], state)."""
  if state is None:
    state = init_state(weights)
  out = []
  for frame in tokens:
    audio, state, _ = step(weights, state, frame)
    out.append(audio)
  return np.concatenate(out, axis=0), state


def main():
  import argparse  # pylint: disable=g-import-not-at-top
  import time  # pylint: disable=g-import-not-at-top
  parser = argparse.ArgumentParser(description='Run the golden decoder.')
  parser.add_argument('--bundle', default=str(DEFAULT_BUNDLE))
  parser.add_argument('--frames', type=int, default=10)
  args = parser.parse_args()
  weights = Weights(args.bundle)
  rng = np.random.default_rng(0)
  tokens = rng.integers(0, 1024, size=(args.frames, 12))
  t0 = time.time()
  audio, _ = decode(weights, tokens)
  dt = time.time() - t0
  print(f'{args.frames} frames in {dt:.2f}s ({dt / args.frames * 1e3:.0f} '
        f'ms/frame); audio {audio.shape}, rms {np.sqrt(np.mean(audio**2)):.4f}')
  print(f'{"op":<22}{"MMAC":>9}')
  for op in weights.meta['ops']:
    if op['macs']:
      print(f'{op["name"]:<22}{op["macs"] / 1e6:9.1f}')
  print(f'{"total":<22}{weights.meta["total_macs_per_step"] / 1e6:9.1f}')


if __name__ == '__main__':
  main()
