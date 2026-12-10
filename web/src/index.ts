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
 * Public entry point of the Magenta RT WebGPU runtime (dist/mrt-web.js).
 *
 *   import {createGpu, MagentaEngine} from '../index.js';       // the model
 *   import {EngineClient, AudioPlayer} from '../index.js';      // worker + playback
 *   import {Depthformer, Codec, Plan, StepRunner, matvec, ...}  // building blocks
 */

export * from './gpu/device.js';
export * from './gpu/buffers.js';
export * from './gpu/shaders.js';
export * from './gpu/params.js';
export * from './gpu/plan.js';
export * from './gpu/readback.js';
export * from './gpu/runner.js';
export * from './gpu/timing.js';
export * from './bundle/bundle.js';
export * from './bundle/f16.js';
export * from './kernels/index.js';
export * from './depthformer/index.js';
export * from './codec/index.js';
export * from './engine/index.js';
