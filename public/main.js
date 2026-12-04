// @ts-check
// Page shell: create the host, expose it, register the agent tools, run URL mode, mount the human UI.
import { callTool, TOOLS, audioListeners, audioFilename } from './agent/tools.js';
import { registerWebMcp } from './agent/webmcp.js';
import { runUrlMode } from './agent/url-mode.js';

/** @typedef {import('../src/contract').TtsHost} TtsHost */

const params = new URLSearchParams(location.search);
const mock = params.get('mock') === '1';
const root = document.documentElement;

/** @type {Promise<TtsHost>} */
const hostReady = (async () => {
  const mod = mock ? await import('./agent/mock-host.js') : await import('./host/host.js');
  const host = await mod.createHost({});
  window.ttsEngine = host;
  return host;
})();
hostReady.then(() => { root.dataset.engineState = 'ready'; }, (e) => {
  root.dataset.engineState = 'error';
  root.dataset.engineError = String(e?.message ?? e);
});
const getHost = () => hostReady;

// JS fallback for agents without WebMCP: identical handlers and JSON.
const ttsEngineTools = Object.freeze({
  ready: hostReady.then(() => true),
  list: () => TOOLS.map((t) => ({ name: t.name, title: t.title, description: t.description, inputSchema: t.inputSchema, outputSchema: t.outputSchema, annotations: t.annotations })),
  /** @param {string} name @param {unknown} [args] @param {{ signal?: AbortSignal }} [opts] */
  call: (name, args, opts) => callTool(getHost, name, args ?? {}, { signal: opts?.signal }),
});
/** @type {any} */ (window).ttsEngineTools = ttsEngineTools;

const webmcp = registerWebMcp(getHost);
webmcp.then((r) => {
  root.dataset.webmcp = r.api ?? 'none';
  /** @type {any} */ (window).ttsEngineWebMcp = { api: r.api, registered: r.registered, errors: r.errors };
  if (r.errors.length) console.warn('WebMCP registration errors', r.errors);
});

if (params.has('tool')) runUrlMode(getHost, params);

// Human UI (swappable: it only sees this bridge and the TtsHost contract).
import('./ui/app.js').then(({ mountUi }) => mountUi({
  getHost,
  onAudio: (fn) => { audioListeners.add(fn); return () => audioListeners.delete(fn); },
  filenameFor: audioFilename,
  webmcp: webmcp.then((r) => r.api),
  mock,
}));
