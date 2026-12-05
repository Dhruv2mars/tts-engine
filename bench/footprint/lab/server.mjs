// Footprint lab server: a minimal page that hosts the engines under tts-engine/public/engine/ directly, so engine
// and release-policy levers can be measured without the product UI. Mounts: /engine/ -> repo engines, /models/ ->
// the prototype's model files (read-only), /ort/ -> the prototype's onnxruntime-web. Cross-origin isolated.
const HERE = new URL('./', import.meta.url).pathname;
const REPO = new URL('../../../', import.meta.url).pathname;
const PROTO = process.env.PROTO_APP ?? (() => { throw new Error('set PROTO_APP to the prototype app directory (the Phase 2 scratch app/)'); })();
// ENGINE_DIR swaps the engine tree (for example a snapshot of the engines before a change) for A/B runs.
const ENGINE = (process.env.ENGINE_DIR ?? REPO + 'public/engine').replace(/\/?$/, '/');
const MOUNTS = [['/engine/', ENGINE], ['/models/', PROTO + '/../models/'], ['/ort/', PROTO + '/node_modules/onnxruntime-web/dist/'], ['/', HERE]];
const TYPES = { html: 'text/html; charset=utf-8', js: 'text/javascript', mjs: 'text/javascript', json: 'application/json', wasm: 'application/wasm' };
const server = Bun.serve({
  port: +(process.env.PORT ?? 8795), hostname: '127.0.0.1', idleTimeout: 120,
  async fetch(req) {
    const headers = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp', 'Cross-Origin-Resource-Policy': 'same-origin' };
    let path = decodeURIComponent(new URL(req.url).pathname);
    if (path.includes('..')) return new Response('no', { status: 400, headers });
    if (path === '/') path = '/index.html';
    if (path === '/favicon.ico') return new Response(null, { status: 204, headers });
    for (const [prefix, dir] of MOUNTS) {
      if (!path.startsWith(prefix)) continue;
      const f = Bun.file(dir + path.slice(prefix.length));
      if (!(await f.exists())) continue;
      headers['Content-Type'] = TYPES[path.split('.').pop()] ?? 'application/octet-stream';
      headers['Cache-Control'] = 'no-cache';
      return new Response(f, { headers });
    }
    return new Response('not found', { status: 404, headers });
  },
});
console.log('footprint lab on http://127.0.0.1:' + server.port);
