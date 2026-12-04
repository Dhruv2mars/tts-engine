// Dev server: `PORT=8790 bun server.mjs`. Serves public/ with COOP/COEP (cross-origin isolated, so WASM threads work)
// and maps /models/* to artifacts/. NOISO=1 drops COOP/COEP to exercise the non-isolated fallback.
const ROOT = new URL('./', import.meta.url).pathname;
const MOUNTS = [
  ['/models/', ROOT + 'artifacts/'],
  ['/', ROOT + 'public/'],
];
const iso = !process.env.NOISO;
const port = +(process.env.PORT ?? 8790);
const TYPES = { html: 'text/html; charset=utf-8', js: 'text/javascript', mjs: 'text/javascript', json: 'application/json', wasm: 'application/wasm', css: 'text/css', svg: 'image/svg+xml', wgsl: 'text/plain', txt: 'text/plain; charset=utf-8', md: 'text/markdown; charset=utf-8' };
/** request log for the self-test: GET path -> count, and byte totals */
const hits = new Map();

const server = Bun.serve({
  port, hostname: process.env.HOST ?? '127.0.0.1', idleTimeout: 120,
  async fetch(req) {
    const url = new URL(req.url);
    const headers = { 'Cross-Origin-Resource-Policy': 'same-origin', 'X-Content-Type-Options': 'nosniff' };
    if (iso) { headers['Cross-Origin-Opener-Policy'] = 'same-origin'; headers['Cross-Origin-Embedder-Policy'] = 'require-corp'; }
    if (process.env.DEV_LOG && url.pathname === '/__hits') return Response.json(Object.fromEntries(hits), { headers });
    let path = decodeURIComponent(url.pathname);
    if (path.includes('..') || path.includes('\0')) return new Response('bad path', { status: 400, headers });
    if (path.endsWith('/')) path += 'index.html';
    for (const [prefix, dir] of MOUNTS) {
      if (!path.startsWith(prefix)) continue;
      const f = Bun.file(dir + path.slice(prefix.length));
      if (!(await f.exists())) continue;
      const ext = path.split('.').pop() ?? '';
      headers['Content-Type'] = TYPES[ext] ?? 'application/octet-stream';
      headers['Cache-Control'] = prefix === '/models/' ? 'public, max-age=31536000, immutable' : 'no-cache';
      if (process.env.DEV_LOG) { const h = hits.get(path) ?? { n: 0, bytes: 0 }; h.n++; h.bytes += f.size; hits.set(path, h); }
      return new Response(f, { headers });
    }
    return new Response('not found', { status: 404, headers });
  },
});
console.log(`tts-engine dev server on http://127.0.0.1:${server.port}  crossOriginIsolated=${iso}`);
