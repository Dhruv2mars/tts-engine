// Which WebMCP surface does this Helium build expose, under which flags?  bun bench/agent-e2e/probe-webmcp.mjs
import { launch } from './lib.mjs';

export const VARIANTS = {
  none: [],
  'enable-features=WebMCPTesting': ['--enable-features=WebMCPTesting'],
  'enable-features=WebMCP': ['--enable-features=WebMCP'],
  'enable-blink-features=WebMCP': ['--enable-blink-features=WebMCP'],
  'experimental-web-platform-features': ['--enable-experimental-web-platform-features'],
};

export async function probe(args) {
  const server = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: () => new Response('<!doctype html><title>p</title>', { headers: { 'content-type': 'text/html' } }) });
  const b = await launch({ args });
  try {
    const page = await b.page();
    await page.goto('http://127.0.0.1:' + server.port + '/');
    const r = await page.evaluate(async () => {
      const doc = document.modelContext, nav = navigator.modelContext;
      const out = { ua: navigator.userAgent.match(/Chrome\/[\d.]+/)?.[0], document: typeof doc, navigator: typeof nav };
      if (!doc) return out;
      out.methods = Object.getOwnPropertyNames(Object.getPrototypeOf(doc));
      try {
        await doc.registerTool({ name: 'echo', description: 'echo', inputSchema: { type: 'object', properties: { x: { type: 'string' } } }, execute: async (i) => ({ got: i.x }) });
        out.registered = true;
        const tools = await doc.getTools?.();
        out.tools = tools?.map((t) => t.name);
        if (tools?.[0] && doc.executeTool) out.exec = await doc.executeTool(tools[0].id ?? tools[0], { x: 'hi' }).catch((e) => String(e));
      } catch (e) { out.error = String(e); }
      return out;
    });
    let cdp;
    try { const s = await b.context.newCDPSession(page); await s.send('WebMCP.enable'); cdp = 'WebMCP domain available'; }
    catch (e) { cdp = String(e.message ?? e).split('\n')[0].slice(0, 120); }
    return { ...r, cdp };
  } finally { await b.close(); server.stop(true); }
}

if (import.meta.main) for (const [name, args] of Object.entries(VARIANTS)) console.log(JSON.stringify({ variant: name, ...(await probe(args)) }));
