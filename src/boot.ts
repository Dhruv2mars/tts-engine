// Page entry. Small on purpose: it creates the host, exposes the agent JS API (window.ttsEngineTools) and loads the
// human UI unless ?ui=0.
import { loadHost } from './agent/host';
import { TOOLS, callTool, describeTools } from './agent/tools';

const params = new URLSearchParams(location.search);
const root = document.documentElement;
const hostReady = loadHost();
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

// ?ui=0: agents that only call window.ttsEngineTools skip the interface bundle.
if (params.get('ui') === '0') root.dataset.ui = 'off';
else whenVisible(() => import('./ui/main').then((m) => m.mount({ getHost })));

// A tab opened in the background loads the interface only once someone looks at it: the tools above work without it,
// and an unseen UI would cost tens of MiB.
function whenVisible(run: () => void) {
  if (document.visibilityState !== 'hidden') { run(); return; }
  const on = () => { if (document.visibilityState === 'hidden') return; document.removeEventListener('visibilitychange', on); run(); };
  document.addEventListener('visibilitychange', on);
}
