// URL mode: /?tool=speak&model=...&text=...&format=opus&delivery=download runs one tool on load, writes the JSON
// result to <script type="application/json" id="tool-result"> and sets <html data-tool-state="running|done|error">.
import type { TtsHost } from '../contract';
import { TOOLS, callTool, type Json, type ToolResult } from './tools';

const RESERVED = new Set(['tool', 'mock']);

export function argsFromParams(name: string, params: URLSearchParams): Json {
  const props = TOOLS.find((t) => t.name === name)?.inputSchema.properties ?? {};
  const args: Json = {};
  for (const [k, v] of params) {
    if (RESERVED.has(k)) continue;
    const t = ([] as string[]).concat(props[k]?.type ?? 'string')[0];
    if (t === 'boolean' && /^(true|1|yes|false|0|no)$/i.test(v.trim())) args[k] = /^(true|1|yes)$/i.test(v.trim());
    else args[k] = (t === 'integer' || t === 'number') && v.trim() !== '' && Number.isFinite(Number(v)) ? Number(v) : v;
  }
  return args;
}

function writeResult(value: unknown) {
  let el = document.getElementById('tool-result');
  if (!el) {
    el = document.createElement('script');
    el.id = 'tool-result';
    el.setAttribute('type', 'application/json');
    document.body.append(el);
  }
  el.textContent = JSON.stringify(value).replace(/</g, '\\u003c');
}

export async function runUrlMode(getHost: () => Promise<TtsHost>, params: URLSearchParams): Promise<ToolResult> {
  const name = params.get('tool') ?? '';
  const args = argsFromParams(name, params);
  // A URL-mode page runs one tool, so after speak it frees the model before it reports done (unless the agent passed
  // releaseAfterMs): when the agent reads the result and opens its next URL, this page holds no model. Otherwise the
  // next page would load its copy while this one is still in memory, two models at once on every call.
  const freeAfter = name === 'speak' && args.releaseAfterMs === undefined;
  const root = document.documentElement;
  root.dataset.tool = name;
  root.dataset.toolState = 'running';
  const t0 = performance.now();
  const res = await callTool(getHost, name, args);
  root.dataset.toolMs = String(Math.round(performance.now() - t0)); // the call itself, without the page load
  if (freeAfter) await getHost().then((h) => h.unload()).catch(() => {});
  writeResult(res);
  root.dataset.toolState = res.ok ? 'done' : 'error';
  const pre = document.getElementById('url-mode');
  if (pre) pre.textContent = JSON.stringify({ ...res, base64: res.base64 ? '(' + String(res.base64).length + ' base64 chars)' : undefined }, null, 2);
  return res;
}
