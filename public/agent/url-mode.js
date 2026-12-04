// @ts-check
// URL mode: /?tool=speak&model=...&text=...&format=opus&delivery=download runs one tool on load.
// The JSON result goes into <script type="application/json" id="tool-result">, and
// document.documentElement.dataset.toolState is running | done | error.

import { TOOLS, callTool } from './tools.js';

/** @typedef {import('../../src/contract').TtsHost} TtsHost */

const RESERVED = new Set(['tool', 'mock']);

/**
 * Turn query parameters into tool arguments, typed by the tool's input schema.
 * @param {string} name @param {URLSearchParams} params
 * @returns {{ args: Record<string, unknown>, ignored: string[] }}
 */
export function argsFromParams(name, params) {
  const tool = TOOLS.find((t) => t.name === name);
  /** @type {Record<string, unknown>} */
  const args = {};
  const ignored = [];
  for (const [k, v] of params) {
    if (RESERVED.has(k)) continue;
    const prop = tool?.inputSchema.properties?.[k];
    if (!prop) { ignored.push(k); continue; }
    const t = [].concat(prop.type)[0];
    args[k] = (t === 'integer' || t === 'number') && v.trim() !== '' && Number.isFinite(Number(v)) ? Number(v) : v;
  }
  return { args, ignored };
}

/** @param {unknown} value */
function writeResult(value) {
  let el = document.getElementById('tool-result');
  if (!el) {
    el = document.createElement('script');
    el.id = 'tool-result';
    el.setAttribute('type', 'application/json');
    document.body.append(el);
  }
  el.textContent = JSON.stringify(value).replace(/</g, '\\u003c');
}

/** @param {() => Promise<TtsHost>} getHost @param {URLSearchParams} params */
export async function runUrlMode(getHost, params) {
  const name = params.get('tool');
  if (!name) return null;
  const root = document.documentElement;
  root.dataset.toolState = 'running';
  writeResult({ ok: null, tool: name, state: 'running' });
  const { args, ignored } = argsFromParams(name, params);
  let res;
  try { res = await callTool(getHost, name, args); }
  catch (e) { res = { ok: false, error: { code: 'host_error', message: String(/** @type {Error} */ (e)?.message ?? e) } }; }
  const out = { ...res, tool: name, ...(ignored.length ? { ignoredParams: ignored } : {}) };
  writeResult(out);
  root.dataset.toolState = res.ok ? 'done' : 'error';
  return out;
}
