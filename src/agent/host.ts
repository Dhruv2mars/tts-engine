// Loads the engine host (P3-A's plain ES module under public/host/, copied unchanged by the build) or the mock.
import type { TtsHost } from '../contract';

export function loadHost(mock: boolean): Promise<TtsHost> {
  const load = mock
    ? import('./mock-host').then((m) => m.createHost())
    : import(/* @vite-ignore */ new URL('/host/host.js', location.href).href).then((m: { createHost: (o?: object) => TtsHost | Promise<TtsHost> }) => m.createHost({}));
  return load.then((host) => { window.ttsEngine = host; return host; });
}
