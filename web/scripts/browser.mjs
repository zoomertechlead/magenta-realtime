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

// Headless Chromium with WebGPU, via the globally installed Playwright.

import {createRequire} from 'node:module';

const require = createRequire(import.meta.url);

export async function launchBrowser({headed = false} = {}) {
  let playwright;
  try {
    playwright = require('playwright');
  } catch (e) {
    throw new Error(
      'Playwright not found. It is expected to be installed globally ' +
        '(require("playwright") from any directory). Original error: ' + e.message,
    );
  }
  return playwright.chromium.launch({
    headless: !headed,
    args: ['--enable-unsafe-webgpu', '--enable-features=WebGPUDeveloperFeatures'],
  });
}
