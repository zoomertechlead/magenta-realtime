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

/** Kernel library. Every op returns a pre-built `Dispatch` for a `Plan`. */

export * from './common.js';
export * from './matvec.js';
export * from './elementwise.js';
export * from './norm.js';
export * from './embed.js';
export * from './state.js';
export * from './attention.js';
export * from './sample.js';
export * from './conv2d.js';
export * from './audio.js';
