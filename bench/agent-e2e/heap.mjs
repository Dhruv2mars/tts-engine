// Idle footprint of the page: JS heap after GC and the JS/CSS bytes it fetched, for the full UI and the agent-only modes.
// Usage: bun bench/agent-e2e/heap.mjs [baseUrl] [--mock]   (no baseUrl: builds nothing, serves dist/ with vite preview)
import { launch, startServer } from './lib.mjs';

const argv = process.argv.slice(2);
const mock = argv.includes('--mock');
let base = argv.find((a) => !a.startsWith('--'));
const server = base ? null : await startServer('bunx', ['vite', 'preview', '--port', String(20000 + Math.floor(Math.random() * 20000)), '--strictPort', '--host', '127.0.0.1']);
base = (base ?? server.url).replace(/\/$/, '');
const modes = { 'UI (/)': '/', 'agent-only (/?ui=0)': '/?ui=0', 'URL mode (/?tool=list_models)': '/?tool=list_models' };
const rows = [];
try {
  for (const [name, path] of Object.entries(modes)) {
    const b = await launch({ gpu: true });
    try {
      const page = await b.page();
      const bytes = { js: 0, css: 0 }, files = [];
      const cdp = await b.context.newCDPSession(page);
      await cdp.send('Network.enable');
      cdp.on('Network.loadingFinished', (e) => { const r = reqs.get(e.requestId); if (r) { bytes[r] += e.encodedDataLength; } });
      const reqs = new Map();
      cdp.on('Network.responseReceived', (e) => {
        const t = e.type === 'Script' ? 'js' : e.type === 'Stylesheet' ? 'css' : null;
        if (t) { reqs.set(e.requestId, t); files.push(new URL(e.response.url).pathname); }
      });
      const errors = [];
      page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text().slice(0, 200)); });
      page.on('pageerror', (e) => errors.push(e.message));
      await page.goto(base + path + (mock ? (path.includes('?') ? '&' : '?') + 'mock=1' : ''));
      await page.waitForFunction(() => document.documentElement.dataset.engineState || document.documentElement.dataset.toolState === 'done', null, { timeout: 60_000 });
      await page.waitForTimeout(4000);
      await cdp.send('HeapProfiler.collectGarbage');
      await page.waitForTimeout(500);
      const heap = await cdp.send('Runtime.getHeapUsage');
      const dom = await page.evaluate(() => document.getElementsByTagName('*').length);
      rows.push({ mode: name, heapMB: +(heap.usedSize / 1e6).toFixed(2), jsKB: +(bytes.js / 1024).toFixed(1), cssKB: +(bytes.css / 1024).toFixed(1), domNodes: dom, files: [...new Set(files)], errors });
    } finally { await b.close(); }
  }
} finally { await server?.stop(); }
console.log(JSON.stringify(rows, null, 1));
