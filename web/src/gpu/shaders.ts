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
 * Shader module / compute pipeline cache with async compilation and readable
 * compile errors (WGSL source excerpt with line numbers).
 *
 * Every pipeline uses an explicit bind group layout derived from
 * `PipelineSpec.bindings` (never `layout: 'auto'`), so a binding that a
 * particular shader variant does not use is still part of the layout and the
 * same wrapper code can build bind groups for every variant.
 */

/** Binding kinds, in @binding(i) order, all in @group(0). */
export type BindingKind = 'uniform' | 'read' | 'rw';

export interface PipelineSpec {
  /** Human-readable label; shows up in errors, timings and GPU debuggers. */
  label: string;
  /** Complete WGSL source. Identical sources share one module. */
  code: string;
  entryPoint?: string;
  /** Binding kinds for @group(0) @binding(0..n-1). */
  bindings: BindingKind[];
  /** Pipeline-overridable constants (`override` declarations). */
  constants?: Record<string, number>;
}

export interface CompiledPipeline {
  readonly spec: PipelineSpec;
  readonly pipeline: GPUComputePipeline;
  readonly layout: GPUBindGroupLayout;
}

/** Thrown for WGSL compile errors and pipeline creation failures. */
export class ShaderError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ShaderError';
  }
}

/** Formats WGSL with line numbers, marking lines that have messages. */
export function formatShaderSource(
  code: string,
  messages: readonly GPUCompilationMessage[] = [],
  context = 3,
): string {
  const lines = code.split('\n');
  const marked = new Map<number, string[]>();
  for (const m of messages) {
    const arr = marked.get(m.lineNum) ?? [];
    arr.push(`${m.type}: ${m.message}`);
    marked.set(m.lineNum, arr);
  }
  const show = new Set<number>();
  if (marked.size === 0) {
    for (let i = 1; i <= lines.length; i++) show.add(i);
  } else {
    for (const ln of marked.keys()) {
      for (let i = Math.max(1, ln - context); i <= Math.min(lines.length, ln + context); i++) {
        show.add(i);
      }
    }
  }
  const out: string[] = [];
  let prev = 0;
  for (let i = 1; i <= lines.length; i++) {
    if (!show.has(i)) continue;
    if (prev && i !== prev + 1) out.push('   ...');
    out.push(`${String(i).padStart(4)}| ${lines[i - 1]}`);
    for (const msg of marked.get(i) ?? []) out.push(`    ^^^ ${msg}`);
    prev = i;
  }
  return out.join('\n');
}

function keyOf(spec: PipelineSpec): string {
  return JSON.stringify([
    spec.entryPoint ?? 'main',
    spec.bindings,
    spec.constants ?? null,
    spec.code,
  ]);
}

export class PipelineCache {
  private readonly modules = new Map<string, Promise<GPUShaderModule>>();
  private readonly pipelines = new Map<string, Promise<CompiledPipeline>>();
  private readonly layouts = new Map<string, GPUBindGroupLayout>();
  /** Number of distinct pipelines compiled so far. */
  compiledCount = 0;

  constructor(private readonly device: GPUDevice) {}

  /** Returns (compiling on first use) the pipeline for `spec`. */
  get(spec: PipelineSpec): Promise<CompiledPipeline> {
    const key = keyOf(spec);
    let p = this.pipelines.get(key);
    if (!p) {
      p = this.compile(spec);
      this.pipelines.set(key, p);
      // Do not cache failures: a retry should recompile (and re-report).
      p.catch(() => this.pipelines.delete(key));
    }
    return p;
  }

  bindGroupLayout(bindings: BindingKind[]): GPUBindGroupLayout {
    const key = bindings.join(',');
    let layout = this.layouts.get(key);
    if (!layout) {
      layout = this.device.createBindGroupLayout({
        label: `layout(${key})`,
        entries: bindings.map((kind, i) => ({
          binding: i,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type:
              kind === 'uniform'
                ? 'uniform'
                : kind === 'read'
                  ? 'read-only-storage'
                  : 'storage',
          },
        })),
      });
      this.layouts.set(key, layout);
    }
    return layout;
  }

  private module(code: string, label: string): Promise<GPUShaderModule> {
    let m = this.modules.get(code);
    if (!m) {
      m = (async () => {
        this.device.pushErrorScope('validation');
        const module = this.device.createShaderModule({code, label});
        const scope = this.device.popErrorScope();
        const info = await module.getCompilationInfo();
        const errors = info.messages.filter((x) => x.type === 'error');
        const scopeErr = await scope;
        if (errors.length || scopeErr) {
          const head = errors.length
            ? errors.map((e) => `  line ${e.lineNum}:${e.linePos}: ${e.message}`).join('\n')
            : `  ${scopeErr!.message}`;
          throw new ShaderError(
            `WGSL compilation failed for "${label}":\n${head}\n\n` +
              formatShaderSource(code, info.messages),
          );
        }
        return module;
      })();
      this.modules.set(code, m);
      m.catch(() => this.modules.delete(code));
    }
    return m;
  }

  private async compile(spec: PipelineSpec): Promise<CompiledPipeline> {
    // Checked here (at build / load time) so a kernel that needs more than
    // this device allows fails with its name, not as an anonymous
    // validation error of a bind group layout.
    const storage = spec.bindings.filter((b) => b !== 'uniform').length;
    const uniforms = spec.bindings.length - storage;
    const lim = this.device.limits;
    if (storage > lim.maxStorageBuffersPerShaderStage || uniforms > lim.maxUniformBuffersPerShaderStage) {
      throw new ShaderError(
        `"${spec.label}" binds ${storage} storage / ${uniforms} uniform buffers; this device allows ` +
          `${lim.maxStorageBuffersPerShaderStage} / ${lim.maxUniformBuffersPerShaderStage} per shader stage`,
      );
    }
    const module = await this.module(spec.code, spec.label);
    const layout = this.bindGroupLayout(spec.bindings);
    try {
      const pipeline = await this.device.createComputePipelineAsync({
        label: spec.label,
        layout: this.device.createPipelineLayout({bindGroupLayouts: [layout]}),
        compute: {
          module,
          entryPoint: spec.entryPoint ?? 'main',
          constants: spec.constants,
        },
      });
      this.compiledCount++;
      return {spec, pipeline, layout};
    } catch (e) {
      throw new ShaderError(
        `Pipeline creation failed for "${spec.label}": ${(e as Error).message}\n\n` +
          formatShaderSource(spec.code),
      );
    }
  }
}
