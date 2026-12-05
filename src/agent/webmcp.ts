// Explicit WebMCP tools, registered when the browser has the API.
// Current: document.modelContext.registerTool(tool, { signal }) -> Promise, execute(input, { signal }).
// Older origin-trial builds: navigator.modelContext.registerTool(tool), sync. See docs/webmcp-notes.md.
import type { TtsHost } from '../contract';
import { TOOLS, callTool } from './tools';

export type WebMcpApi = 'document' | 'navigator' | null;

export function detectWebMcp(): { api: WebMcpApi; ctx: any } {
  const d = (document as any).modelContext;
  if (d && typeof d.registerTool === 'function') return { api: 'document', ctx: d };
  const n = (navigator as any).modelContext;
  if (n && typeof n.registerTool === 'function') return { api: 'navigator', ctx: n };
  return { api: null, ctx: null };
}

export async function registerWebMcp(getHost: () => Promise<TtsHost>) {
  const { api, ctx } = detectWebMcp();
  const controller = new AbortController();
  const result = { api, registered: [] as string[], errors: [] as string[], unregister: () => controller.abort() };
  if (!api) return result;
  const all = Promise.allSettled(TOOLS.map(async (t) => {
    const tool = {
      name: t.name, title: t.title, description: t.description,
      inputSchema: t.inputSchema, outputSchema: t.outputSchema, annotations: t.annotations,
      execute: async (input: unknown, opts?: { signal?: AbortSignal }) => {
        const args = typeof input === 'string' ? JSON.parse(input || '{}') : input;
        return callTool(getHost, t.name, args, { signal: opts?.signal instanceof AbortSignal ? opts.signal : undefined });
      },
    };
    try {
      if (api === 'document') await ctx.registerTool(tool, { signal: controller.signal });
      else ctx.registerTool(tool);
      result.registered.push(t.name);
    } catch (e) { result.errors.push(t.name + ': ' + (e as Error).message); }
  }));
  // Chrome 160+: agents wait for these registrations before reading the tool list.
  if (api === 'document' && typeof ctx.waitForToolsUntil === 'function') ctx.waitForToolsUntil(all);
  await all;
  return result;
}
