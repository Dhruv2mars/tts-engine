// Dev server (until the Vite dev server replaces it): `PORT=8790 bun server.mjs`. Serves public/ and maps /packs/* to
// artifacts/packs/ (accelerated packs; content-addressed, immutable). Cross-origin isolated by default:
//   COOP: same-origin, COEP: require-corp (COEP=credentialless to try that mode, NOISO=1 to drop isolation).
// Model files are NOT served here: browsers fetch them from Hugging Face.
const ROOT = new URL('./', import.meta.url).pathname;
// SITE=dist serves the Vite build (the product as deployed: dist/ holds the app plus a copy of public/); SITE=<abs dir>
// serves another build (e.g. a frozen "before" copy for bench/footprint). Default: public/ (host self-test pages).
const SITE = process.env.SITE ? (process.env.SITE.startsWith('/') ? process.env.SITE : ROOT + process.env.SITE).replace(/\/?$/, '/') : ROOT + 'public/';
const MOUNTS = [
  ['/packs/', ROOT + 'artifacts/packs/'],
  // tools/parity.mjs only: the research prototype's engines and model files, to compare PCM and speed (PROTO=<dir>)
  ...(process.env.PROTO ? [['/proto/', process.env.PROTO + '/app/public/'], ['/proto-models/', process.env.PROTO + '/models/']] : []),
  ['/', SITE],
];
const iso = !process.env.NOISO;
const coep = process.env.COEP ?? 'require-corp';
const port = +(process.env.PORT ?? 8790);
const TYPES = { html: 'text/html; charset=utf-8', js: 'text/javascript', mjs: 'text/javascript', json: 'application/json', wasm: 'application/wasm', css: 'text/css', svg: 'image/svg+xml', wgsl: 'text/plain', txt: 'text/plain; charset=utf-8', md: 'text/markdown; charset=utf-8' };
/** request log for the self-test (DEV_LOG=1): path -> { n, bytes } */
const hits = new Map();
let packsDown = false; // the self-test flips this to prove the tier fallback

const server = Bun.serve({
  port, hostname: process.env.HOST ?? '127.0.0.1', idleTimeout: 120,
  async fetch(req) {
    const url = new URL(req.url);
    const headers = { 'Cross-Origin-Resource-Policy': 'same-origin', 'X-Content-Type-Options': 'nosniff' };
    if (iso) { headers['Cross-Origin-Opener-Policy'] = 'same-origin'; headers['Cross-Origin-Embedder-Policy'] = coep; }
    if (process.env.DEV_LOG && url.pathname === '/__hits') return Response.json(Object.fromEntries(hits), { headers });
    if (process.env.DEV_LOG && url.pathname === '/__packs') { packsDown = url.searchParams.get('down') === '1'; return Response.json({ packsDown }, { headers }); }
    let path = decodeURIComponent(url.pathname);
    if (path.includes('..') || path.includes('\0')) return new Response('bad path', { status: 400, headers });
    if (path.endsWith('/')) path += 'index.html';
    if (packsDown && path.startsWith('/packs/')) return new Response('packs disabled for this test', { status: 503, headers });
    for (const [prefix, dir] of MOUNTS) {
      if (!path.startsWith(prefix)) continue;
      const f = Bun.file(dir + path.slice(prefix.length));
      if (!(await f.exists())) continue;
      const ext = prefix === '/packs/' ? '' : path.split('.').pop() ?? '';
      headers['Content-Type'] = TYPES[ext] ?? 'application/octet-stream';
      headers['Cache-Control'] = prefix === '/packs/' ? 'public, max-age=31536000, immutable' : 'no-cache';
      headers['Accept-Ranges'] = 'bytes';
      const range = /^bytes=(\d+)-(\d*)$/.exec(req.headers.get('range') ?? '');
      let body = f, status = 200;
      if (range) {
        const start = +range[1], end = range[2] ? Math.min(+range[2], f.size - 1) : f.size - 1;
        if (start >= f.size) return new Response('', { status: 416, headers: { ...headers, 'Content-Range': 'bytes */' + f.size } });
        body = f.slice(start, end + 1); status = 206; headers['Content-Range'] = `bytes ${start}-${end}/${f.size}`;
      }
      if (process.env.DEV_LOG) { const h = hits.get(path) ?? { n: 0, bytes: 0 }; h.n++; h.bytes += body.size; hits.set(path, h); }
      return new Response(body, { status, headers });
    }
    return new Response('not found', { status: 404, headers });
  },
});
console.log(`tts-engine dev server on http://127.0.0.1:${server.port}  crossOriginIsolated=${iso}${iso ? ' COEP=' + coep : ''}`);
