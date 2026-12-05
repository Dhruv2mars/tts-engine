// Loads the engine host: public/host/host.js, a plain ES module served as is (never bundled). The agent tools share its
// helpers (matchLanguage, abortable) through hostModule(), so each exists once.
import type { TtsHost } from '../contract';

export interface HostModule {
  createHost(options?: object): TtsHost | Promise<TtsHost>;
  matchLanguage(want: string, langs: string[]): string | undefined;
  abortable<T>(p: Promise<T>, signal?: AbortSignal): Promise<T>;
}

let mod: Promise<HostModule> | null = null;
export const hostModule = () => (mod ??= import(/* @vite-ignore */ new URL('/host/host.js', location.href).href) as Promise<HostModule>);

export function loadHost(): Promise<TtsHost> {
  return hostModule().then((m) => m.createHost({})).then((host) => { window.ttsEngine = host; return host; });
}
