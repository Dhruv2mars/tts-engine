// Page entry. Small on purpose: it creates the host, exposes the agent interfaces, and either runs one tool
// (URL mode, without ever loading the UI bundle) or loads the human UI.
import { loadHost } from './agent/host';
import { TOOLS, callTool, describeTools } from './agent/tools';
import { registerWebMcp } from './agent/webmcp';
import { runUrlMode } from './agent/url-mode';

const params = new URLSearchParams(location.search);
const root = document.documentElement;
const hostReady = loadHost(params.get('mock') === '1');
hostReady.then(() => { root.dataset.engineState = 'ready'; }, (e) => {
  root.dataset.engineState = 'error';
  root.dataset.engineError = String(e?.message ?? e);
});
const getHost = () => hostReady;

const ttsEngineTools = Object.freeze({
  ready: hostReady.then(() => true),
  list: describeTools,
  names: TOOLS.map((t) => t.name),
  call: (name: string, args?: unknown, opts?: { signal?: AbortSignal }) => callTool(getHost, name, args ?? {}, { signal: opts?.signal }),
});
Object.assign(window, { ttsEngineTools });

const webmcp = registerWebMcp(getHost).then((r) => {
  root.dataset.webmcp = r.api ?? 'none';
  Object.assign(window, { ttsEngineWebMcp: { api: r.api, registered: r.registered, errors: r.errors } });
  return r;
});

// ?ui=0: agents that only call window.ttsEngineTools or WebMCP skip the interface bundle as well.
if (params.has('tool')) runUrlMode(getHost, params);
else if (params.get('ui') === '0') root.dataset.ui = 'off';
else whenVisible(() => import('./ui/main').then((m) => m.mount({ getHost, webmcp: webmcp.then((r) => r.api) })));

// A tab opened in the background (an agent's WebMCP tab, say) loads the interface only once someone looks at it:
// the tools above work without it, and an unseen UI would cost tens of MiB.
function whenVisible(run: () => void) {
  if (document.visibilityState !== 'hidden') { run(); return; }
  const on = () => { if (document.visibilityState === 'hidden') return; document.removeEventListener('visibilitychange', on); run(); };
  document.addEventListener('visibilitychange', on);
}
