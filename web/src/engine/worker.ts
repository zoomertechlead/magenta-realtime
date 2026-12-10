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
 * Engine Worker entry (built into dist/engine/engine-worker.js). Hosts the
 * WebGPU device and the engine; see EngineHost for the protocol and
 * EngineClient for the main-thread side. Requests are handled strictly in
 * order.
 */

import {EngineHost, type HostEvent, type HostRequest} from './host.js';

const scope = self as unknown as {
  postMessage(m: HostEvent, transfer?: Transferable[]): void;
  onmessage: ((e: MessageEvent<HostRequest>) => void) | null;
};

const host = new EngineHost((e, transfer) => scope.postMessage(e, transfer ?? []), 'worker');
let chain: Promise<void> = Promise.resolve();
scope.onmessage = (e) => {
  const m = e.data;
  // 'call' and 'lead' must not wait behind a long 'load' or 'stop'.
  if (m.type === 'call' || m.type === 'lead' || m.type === 'profiling') {
    void host.handle(m);
    return;
  }
  chain = chain.then(() => host.handle(m));
};
