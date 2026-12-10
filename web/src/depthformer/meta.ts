/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * Typed view of the Depthformer bundle `meta` written by
 * web/tools/depthformer_export.py (`build_meta`). Every hyperparameter the
 * engine uses comes from here.
 */

export interface CondSegment {
  name: string;
  start: number;
  count: number;
  vocab_per_channel: number;
  token_offset: number;
  raw_min: number;
  raw_max: number;
  row_base?: number;
}

export interface CfgRule {
  min: number;
  step: number;
  max_bin: number;
}

export interface CondMeta {
  num_tokens: number;
  segments: CondSegment[];
  cond_channel_row_base: number[];
  cfg_discretization: {cfg_musiccoca_notes: CfgRule; cfg_drums: CfgRule};
}

export interface DepthformerMeta {
  model: string;
  component: string;
  layout_version: number;
  dtype: string;
  /** 8-bit bundles only (see depthformer_export.py). */
  quantization?: {scheme: string; group_size: number; scale_dtype: string; quantized: string[]} | null;
  conditioning: CondMeta;
  encoder: {
    model_dim: number;
    style_channels: number;
    style_rows_per_channel: number;
    cond_channels: number;
    layer_norm_eps: number;
    num_layers: number;
  };
  temporal: {
    num_layers: number;
    model_dim: number;
    num_heads: number;
    head_dim: number;
    ffn_dim: number;
    self_attn_past_horizon: number;
    cross_attn_past_horizon: number;
    cross_source_dim: number;
    num_sinks: number;
    rms_norm_eps: number;
    activation: string;
    final_norm: string | null;
  };
  depth: {
    num_layers: number;
    model_dim: number;
    num_heads: number;
    head_dim: number;
    ffn_dim: number;
    past_horizon: number;
    num_sinks: number;
    rms_norm_eps: number;
    final_layer_norm_eps: number;
    activation: string;
  };
  target: {
    num_levels: number;
    codebook_size: number;
    num_reserved: number;
    vocab_size: number;
    sos_id: number;
    logit_soft_cap: number;
  };
}

/** Validates the parts of the meta this engine relies on. */
export function parseDepthformerMeta(meta: Record<string, unknown>): DepthformerMeta {
  const m = meta as unknown as DepthformerMeta;
  const need = (cond: unknown, what: string) => {
    if (!cond) throw new Error(`Depthformer bundle meta: ${what}`);
  };
  need(m && m.component === 'depthformer', `component must be "depthformer" (got ${m?.component})`);
  need(m.layout_version === 1, `unsupported layout_version ${m.layout_version}`);
  need(m.encoder && m.temporal && m.depth && m.target && m.conditioning, 'missing sections');
  need(m.encoder.num_layers === 0, 'encoder transformer layers are not supported (mrt2_small has none)');
  need(m.temporal.num_sinks === 1, 'temporal attention must have exactly one sink');
  need(m.depth.num_sinks === 0, 'depth attention must have no sinks');
  need(m.temporal.activation === 'gelu_tanh' && m.depth.activation === 'gelu_tanh', 'activation must be gelu_tanh');
  need(m.temporal.final_norm === null, 'temporal final norm is not supported');
  need(m.conditioning.cond_channel_row_base.length === m.encoder.cond_channels, 'cond_channel_row_base length');
  need(m.encoder.style_channels + m.encoder.cond_channels === m.conditioning.num_tokens, 'conditioning channel count');
  need(m.depth.past_horizon >= m.target.num_levels, 'depth past horizon must cover all levels');
  if (m.quantization) need(m.quantization.scheme === 'int8_symmetric_group', `unsupported quantization ${m.quantization.scheme}`);
  return m;
}
