// Probe which WebMCP surface a Helium build exposes under different flags.
// Usage: bun bench/agent-e2e/probe-webmcp.mjs   (prints JSON lines)
import { launch, PLAYWRIGHT } from './lib.mjs';

const variants = {
  none: [],
  'enable-features=WebMCP': ['--enable-features=WebMCP'],
  'enable-blink-features=WebMCP': ['--enable-blink-features=WebMCP'],
  'experimental-web-platform-features': ['--enable-experimental-web-platform-features'],
  'enable-features=WebMCP,DeclarativeWebMCP': ['--enable-features=WebMCP,DeclarativeWebMCP'],
};
const server = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: () => new Response('<!doctype html><title>p</title><form toolname="f" tooldescription="d"><input name="a"></form>', { headers: { 'content-type': 'text/html' } }) });
const url = `http://127.0.0.1:${server.port}/`;
for (const [name, args] of Object.entries(variants)) {
  const b = await launch({ args, gpu: true });
  try {
    const page = await b.context.newPage();
    await page.goto(url);
    const r = await page.evaluate(async () => {
      const doc = /** @type {any} */ (document).modelContext, nav = /** @type {any} */ (navigator).modelContext;
      const out = { ua: navigator.userAgent, document: typeof doc, navigator: typeof nav, methods: doc ? Object.getOwnPropertyNames(Object.getPrototypeOf(doc)) : [] };
      if (doc) {
        try {
          await doc.registerTool({ name: 'echo', description: 'echo', inputSchema: { type: 'object', properties: { x: { type: 'string' } } },
            execute: async (i) => ({ got: i.x, bin: btoa('\x00\x01') }) });
          out.registered = true;
          const tools = await doc.getTools?.();
          out.tools = tools?.map((t) => t.name);
          const echo = tools?.find((t) => t.name === 'echo');
          if (echo && doc.executeTool) out.exec = await doc.executeTool(echo, { x: 'hi' });
        } catch (e) { out.error = String(e); }
      }
      return out;
    });
    // CDP WebMCP domain (what a DevTools-protocol agent would use)
    let cdp;
    try {
      const s = await b.context.newCDPSession(page);
      const added = [];
      s.on('WebMCP.toolsAdded', (e) => added.push(e));
      await s.send('WebMCP.enable');
      await new Promise((r) => setTimeout(r, 300));
      cdp = { enabled: true, toolsAdded: JSON.stringify(added).slice(0, 600) };
    } catch (e) { cdp = { error: String(e.message ?? e).slice(0, 200) }; }
    console.log(JSON.stringify({ variant: name, ...r, cdp }));
  } finally { await b.close(); }
}
server.stop(true);
