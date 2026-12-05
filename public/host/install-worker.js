// @ts-check
// Download worker (one per install, terminated when it ends). Streams each file from its URL straight into the local
// store, hashing as bytes arrive, so no file is ever whole in memory. Resumes an interrupted file with an HTTP range
// request from what was flushed to disk. A file is committed under its key only once its size and hash check out.
// in:  { op: 'install', files: [{ key, bytes, url, sha256?, gitOid? }], storage, concurrency }  |  { op: 'abort' } (cancel:
//      fetches stop, every open file is closed with what it has, partial files stay for a resume, then an AbortError)
// out: { type: 'progress', key, loaded } (bytes of that file on disk so far)  |  { type: 'file', key, fetched, resumedFrom }
//      { type: 'done' }  |  { type: 'error', key, message, status, network }
import { Store } from './store.js';
import { Sha256, gitBlobId } from './sha256.js';

const ctl = new AbortController();
let aborted = false; // the host asked to stop (as opposed to a failed file stopping the others)
const READ = 4 * 1024 * 1024;

/** @param {any} f @param {Store} store */
async function one(f, store) {
  if (await store.has(f)) { self.postMessage({ type: 'file', key: f.key, fetched: 0, resumedFrom: f.bytes }); return; }
  let lastErr = /** @type {any} */ (null);
  for (let attempt = 1; attempt <= 4; attempt++) {
    if (ctl.signal.aborted) throw Object.assign(new Error('aborted'), { name: 'AbortError' });
    try { return await attemptOne(f, store); }
    catch (e) {
      lastErr = e; e.key = f.key;
      if (ctl.signal.aborted || e?.fatal) throw e;
      await new Promise((r) => setTimeout(r, 400 * attempt * attempt));
    }
  }
  throw lastErr;
}

/** @param {any} f @param {Store} store */
async function attemptOne(f, store) {
  let from = f.sha256 ? await store.partSize(f.key) : 0; // small git-hashed files restart from zero
  if (from > f.bytes) from = 0;
  let hash = f.sha256 ? new Sha256() : null;
  /** @type {Uint8Array[]} */ const small = [];
  if (from > 0 && hash) { // re-hash what is on disk: the hash state is not persisted, the bytes are
    const r = await partReader(store, f.key);
    try { const buf = new Uint8Array(Math.min(READ, from)); for (let at = 0; at < from;) { const n = Math.min(buf.length, from - at); hash.update(await r.read(buf.subarray(0, n), at)); at += n; } }
    finally { r.close(); }
  }
  let res = null;
  if (from < f.bytes) {
    res = await fetch(f.url, { headers: from ? { Range: 'bytes=' + from + '-' } : {}, cache: 'no-store', credentials: 'omit', referrerPolicy: 'no-referrer', signal: ctl.signal })
      .catch((e) => { throw Object.assign(new Error('network error (' + (e?.message ?? e) + ')'), { network: true, name: e?.name }); });
    if (res.status === 200 && from) { from = 0; hash = new Sha256(); } // server ignored the range: start over
    else if (res.status === 206) {
      const cr = /bytes (\d+)-/.exec(res.headers.get('content-range') ?? '');
      if (!cr || Number(cr[1]) !== from) throw new Error('unexpected Content-Range ' + res.headers.get('content-range'));
    } else if (!res.ok) throw Object.assign(new Error('HTTP ' + res.status), { status: res.status, fatal: res.status === 404 || res.status === 401 || res.status === 403 });
    if (!res.body) throw new Error('empty response body');
  }
  const w = await store.writer(f.key, from);
  let got = from, lastPost = 0;
  const resumedFrom = from;
  try {
    if (res?.body) {
      const rd = res.body.getReader();
      for (;;) {
        const { value, done } = await rd.read();
        if (done) break;
        if (got + value.length > f.bytes) throw Object.assign(new Error('file is longer than the Hub says (' + f.bytes + ' bytes)'), { fatal: true });
        hash?.update(value);
        if (!hash) small.push(value);
        await w.write(value);
        got += value.length;
        if (got - lastPost >= 256 * 1024) { lastPost = got; self.postMessage({ type: 'progress', key: f.key, loaded: got }); }
      }
    }
    if (got !== f.bytes) throw new Error('download ended early (' + got + ' of ' + f.bytes + ' bytes)');
    if (hash) {
      const h = hash.hex();
      if (h !== f.sha256) { await w.abort(); await store.remove(f.key); throw Object.assign(new Error('sha256 mismatch: got ' + h + ', expected ' + f.sha256), { fatal: true }); }
    } else if (f.gitOid) {
      const all = new Uint8Array(got); let o = 0; for (const s of small) { all.set(s, o); o += s.length; }
      const id = await gitBlobId(all);
      if (id !== f.gitOid) { await w.abort(); await store.remove(f.key); throw Object.assign(new Error('git blob id mismatch: got ' + id + ', expected ' + f.gitOid), { fatal: true }); }
    }
  } catch (e) { await w.abort().catch(() => {}); throw e; }
  await w.close();
  self.postMessage({ type: 'progress', key: f.key, loaded: got });
  self.postMessage({ type: 'file', key: f.key, fetched: got - resumedFrom, resumedFrom });
}

/** @param {Store} store @param {string} key */
async function partReader(store, key) {
  if (store.kind === 'opfs') {
    const fh = await store.blobs.getFileHandle(key + '.part');
    const h = await fh.createSyncAccessHandle();
    return { read: async (/** @type {Uint8Array} */ d, /** @type {number} */ at) => { let o = 0; while (o < d.length) { const n = h.read(d.subarray(o), { at: at + o }); if (n <= 0) throw new Error('short read'); o += n; } return d; }, close: () => h.close() };
  }
  // Cache Storage: segments 0..n of the partial blob
  const c = await caches.open('tts-engine-store'), SEG = 8 * 1024 * 1024;
  return {
    read: async (/** @type {Uint8Array} */ d, /** @type {number} */ at) => {
      let o = 0;
      while (o < d.length) {
        const pos = at + o, seg = Math.floor(pos / SEG), r = await c.match('/__tts-store/blobs/' + key + '/' + seg);
        if (!r) throw new Error('segment missing');
        const b = new Uint8Array(await r.arrayBuffer()), s = pos - seg * SEG, take = Math.min(b.length - s, d.length - o);
        d.set(b.subarray(s, s + take), o); o += take;
      }
      return d;
    },
    close: () => {},
  };
}

self.onmessage = async ({ data }) => {
  if (data.op === 'abort') { aborted = true; ctl.abort(); return; }
  if (data.op !== 'install') return;
  let current = '';
  try {
    const store = await Store.open({ prefer: data.storage });
    const queue = [...data.files];
    const run = async () => { while (queue.length && !ctl.signal.aborted) { const f = queue.shift(); current = f.key; await one(f, store); } };
    // fail fast: one failed file stops the others (the host decides whether to fall back to another tier)
    const runs = Array.from({ length: Math.max(1, data.concurrency ?? 2) }, run);
    try { await Promise.all(runs); }
    catch (e) { ctl.abort(); await Promise.allSettled(runs); throw e; } // every file closed (partial files kept) before reporting
    if (ctl.signal.aborted) throw Object.assign(new Error('aborted'), { name: 'AbortError' });
    self.postMessage({ type: 'done' });
  } catch (e) {
    const err = /** @type {any} */ (e);
    ctl.abort();
    self.postMessage({ type: 'error', key: err?.key ?? current, message: String(err?.message ?? err), status: err?.status ?? 0, network: !!err?.network, name: ctl.signal.aborted && aborted ? 'AbortError' : err?.name });
  }
};
