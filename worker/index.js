// tts-engine Worker.
// Static files are served by Cloudflare's asset layer straight from dist/ (headers come from dist/_headers).
// This code runs only for /models/* (assets.run_worker_first in wrangler.jsonc) and for requests that match no asset.
// It adds what the asset layer cannot do on its own:
//   - byte ranges (the asset layer answers a Range request with 200 and the whole file),
//   - long-lived immutable caching for shard URLs that carry their content hash (?sha256=<hex>), checked against
//     the build's manifest so an immutable URL can never point at other bytes,
//   - the cross-origin isolation headers on every response, including 404s.
import SHARDS from './shards.gen.json';

const ISOLATION = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Resource-Policy': 'same-origin',
  'X-Content-Type-Options': 'nosniff',
};
const IMMUTABLE = 'public, max-age=31536000, immutable';
const REVALIDATE = 'public, max-age=0, must-revalidate';

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (!url.pathname.startsWith('/models/')) return withIsolation(await env.ASSETS.fetch(request));
    if (request.method !== 'GET' && request.method !== 'HEAD') {
      return new Response('method not allowed\n', { status: 405, headers: { ...ISOLATION, Allow: 'GET, HEAD' } });
    }
    const path = decodeURIComponent(url.pathname);
    const want = url.searchParams.get('sha256');
    const known = SHARDS[path]; // { sha256, bytes } from the build
    if (want && known && want.toLowerCase() !== known.sha256) {
      // A content-addressed URL must never return other bytes; the caller holds a stale registry.
      return new Response('sha256 mismatch: this deploy serves ' + known.sha256 + '\n', { status: 409, headers: { ...ISOLATION, 'Cache-Control': 'no-store' } });
    }

    // Ask the asset layer for the whole file without the Range header (it would ignore it anyway).
    const upstream = new Headers(request.headers);
    const range = upstream.get('Range');
    upstream.delete('Range');
    upstream.delete('If-Range');
    if (range) { upstream.delete('If-None-Match'); upstream.delete('If-Modified-Since'); }
    const asset = await env.ASSETS.fetch(new Request(url.origin + url.pathname, { method: request.method, headers: upstream }));
    if (asset.status !== 200 && asset.status !== 304) return withIsolation(asset);

    const headers = new Headers(asset.headers);
    for (const [k, v] of Object.entries(ISOLATION)) headers.set(k, v);
    headers.set('Cache-Control', want && known ? IMMUTABLE : REVALIDATE);
    headers.set('Accept-Ranges', 'bytes');
    if (!headers.get('Content-Type') || /^text\/plain/.test(headers.get('Content-Type'))) headers.set('Content-Type', 'application/octet-stream');
    if (asset.status === 304) return new Response(null, { status: 304, headers });

    // The asset binding's response carries no Content-Length, so the size comes from the build manifest.
    const size = known?.bytes ?? Number(asset.headers.get('Content-Length') ?? NaN);
    const ifRange = request.headers.get('If-Range');
    const rangeApplies = range && Number.isFinite(size) && (!ifRange || ifRange === asset.headers.get('ETag'));
    if (!rangeApplies) {
      if (!Number.isFinite(size) || (request.method === 'GET' && !asset.body)) return new Response(asset.body, { status: 200, headers });
      headers.set('Content-Length', String(size));
      // A null body would lose Content-Length; a sized stream keeps it, and nothing is written for HEAD.
      if (request.method === 'HEAD') return new Response(new FixedLengthStream(size).readable, { status: 200, headers });
      const whole = new FixedLengthStream(size);
      asset.body.pipeTo(whole.writable).catch(() => {});
      return new Response(whole.readable, { status: 200, headers });
    }

    const r = parseRange(range, size);
    if (r === null) return new Response(asset.body, { status: 200, headers }); // multi-range or malformed: whole file (RFC 9110 allows)
    if (r === false) {
      asset.body?.cancel();
      headers.set('Content-Range', 'bytes */' + size);
      headers.delete('Content-Length');
      return new Response(null, { status: 416, headers });
    }
    const [start, end] = r;
    const length = end - start + 1;
    headers.set('Content-Range', `bytes ${start}-${end}/${size}`);
    headers.set('Content-Length', String(length));
    if (request.method === 'HEAD' || !asset.body) { asset.body?.cancel(); return new Response(new FixedLengthStream(length).readable, { status: 206, headers }); }
    const out = new FixedLengthStream(length);
    pump(asset.body, out.writable, start, end).catch(() => {});
    return new Response(out.readable, { status: 206, headers });
  },
};

function withIsolation(res) {
  const r = new Response(res.body, res);
  for (const [k, v] of Object.entries(ISOLATION)) if (!r.headers.has(k)) r.headers.set(k, v);
  return r;
}

/** One "bytes=a-b" | "bytes=a-" | "bytes=-n" range. null: ignore the header; false: unsatisfiable. */
function parseRange(value, size) {
  const m = /^bytes=(\d*)-(\d*)$/.exec(value.trim());
  if (!m || (m[1] === '' && m[2] === '')) return null;
  let start, end;
  if (m[1] === '') { const n = Number(m[2]); if (n === 0) return false; start = Math.max(0, size - n); end = size - 1; }
  else { start = Number(m[1]); end = m[2] === '' ? size - 1 : Math.min(Number(m[2]), size - 1); }
  if (start >= size || start > end) return false;
  return [start, end];
}

/** Copy bytes [start, end] of a stream into a writable, then stop reading the source. */
async function pump(body, writable, start, end) {
  const reader = body.getReader(), writer = writable.getWriter();
  let pos = 0;
  try {
    while (pos <= end) {
      const { value, done } = await reader.read();
      if (done) break;
      const s = pos, e = pos + value.byteLength;
      pos = e;
      if (e <= start) continue;
      await writer.write(value.subarray(Math.max(0, start - s), Math.min(value.byteLength, end + 1 - s)));
    }
    await writer.close();
  } catch (err) {
    await writer.abort(err).catch(() => {});
  } finally {
    reader.cancel().catch(() => {});
  }
}
