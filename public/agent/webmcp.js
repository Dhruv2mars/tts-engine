// @ts-check
// Registers the agent tools with WebMCP when the browser has it.
// Current API (Chrome 150+): document.modelContext.registerTool(tool, { signal }) -> Promise; execute(input, { signal }).
// Older API (Chrome 146-151 origin-trial builds): navigator.modelContext.registerTool(tool), sync, execute(input, client).
// See docs/webmcp-notes.md. The tool definitions live in tools.js; this file only adapts them.

import { TOOLS, callTool } from './tools.js';

/** @typedef {import('../../src/contract').TtsHost} TtsHost */

/** @returns {{ api: 'document' | 'navigator' | null, ctx: any }} */
export function detectWebMcp() {
  const d = /** @type {any} */ (document).modelContext;
  if (d && typeof d.registerTool === 'function') return { api: 'document', ctx: d };
  const n = /** @type {any} */ (navigator).modelContext;
  if (n && typeof n.registerTool === 'function') return { api: 'navigator', ctx: n };
  return { api: null, ctx: null };
}

/**
 * Register every tool. Resolves with what happened; never throws (a page without WebMCP still works).
 * @param {() => Promise<TtsHost>} getHost
 * @param {{ onCall?: (name: string, phase: 'start' | 'end', result?: unknown) => void }} [hooks]
 * @returns {Promise<{ api: string | null, registered: string[], errors: string[], unregister: () => void }>}
 */
export async function registerWebMcp(getHost, hooks = {}) {
  const { api, ctx } = detectWebMcp();
  const controller = new AbortController();
  const result = { api, registered: /** @type {string[]} */ ([]), errors: /** @type {string[]} */ ([]), unregister: () => controller.abort() };
  if (!api) return result;
  const all = Promise.allSettled(TOOLS.map(async (t) => {
    const tool = {
      name: t.name,
      title: t.title,
      description: t.description,
      inputSchema: t.inputSchema,
      outputSchema: t.outputSchema,
      annotations: t.annotations,
      /** @param {unknown} input @param {{ signal?: AbortSignal } | undefined} opts */
      execute: async (input, opts) => {
        // Older builds passed input as a JSON string.
        const args = typeof input === 'string' ? JSON.parse(input || '{}') : input;
        hooks.onCall?.(t.name, 'start');
        const signal = opts && opts.signal instanceof AbortSignal ? opts.signal : undefined;
        const res = await callTool(getHost, t.name, args, { signal });
        hooks.onCall?.(t.name, 'end', res);
        return res;
      },
    };
    try {
      if (api === 'document') await ctx.registerTool(tool, { signal: controller.signal });
      else ctx.registerTool(tool);
      result.registered.push(t.name);
    } catch (e) {
      result.errors.push(t.name + ': ' + /** @type {Error} */ (e).message);
    }
  }));
  // Chrome 160+: tell agents to wait for our registrations before reading the tool list.
  if (api === 'document' && typeof ctx.waitForToolsUntil === 'function') ctx.waitForToolsUntil(all);
  await all;
  return result;
}
