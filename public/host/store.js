// @ts-check
// Local model store. Each stored file is a "blob" named by its content: the sha256 (Hugging Face LFS files and pack
// shards) or "git-<blob id>" (small Hugging Face files that are not in LFS). A blob shared by two models or tiers is
// stored once. Install markers record which blobs make up an installed model tier.
// Backend: OPFS (navigator.storage.getDirectory) when it works, else Cache Storage (files kept as 8 MiB segments).
// Writes happen in a worker (install-worker.js) through sync access handles: bytes land in place as they stream in, so
// an interrupted download resumes from what was flushed. Reads in a worker go straight into the caller's buffer.

/** @typedef {{ key: string, bytes: number }} Part */
/** @typedef {{ path: string, bytes: number, parts: Part[] }} TierFile */
/** @typedef {{ tier: import('../../src/contract').Tier, adapter: string, options?: Record<string, any>, files: TierFile[] }} TierEntry */
/** @typedef {{ model: string, tier: string, revision: string, bytes: number, keys: string[], info: any, entry: TierEntry, at: number }} Marker */

const DIR = 'tts-engine';
const CACHE = 'tts-engine-store';
const SEG = 8 * 1024 * 1024; // Cache Storage segment size
const inWorker = typeof globalThis.WorkerGlobalScope !== 'undefined';
const blobUrl = (/** @type {string} */ key, /** @type {number | string} */ seg) => '/__tts-store/blobs/' + key + '/' + seg;
const markUrl = (/** @type {string} */ name) => '/__tts-store/installed/' + name;

export class Store {
  /** @param {'opfs' | 'cache'} kind */
  constructor(kind) { this.kind = kind; /** @type {any} */ this.blobs = null; /** @type {any} */ this.marks = null; }

  /** @param {{ prefer?: 'opfs' | 'cache' }} [o] */
  static async open(o = {}) {
    if (o.prefer !== 'cache' && globalThis.navigator?.storage?.getDirectory) {
      try {
        const root = await (await navigator.storage.getDirectory()).getDirectoryHandle(DIR, { create: true });
        const s = new Store('opfs');
        s.blobs = await root.getDirectoryHandle('blobs', { create: true });
        s.marks = await root.getDirectoryHandle('installed', { create: true });
        const probe = await s.blobs.getFileHandle('.probe', { create: true });
        // installs write through sync access handles in a worker; the page only reads, lists and deletes
        if (inWorker ? 'createSyncAccessHandle' in probe : true) return s;
      } catch { /* fall through to Cache Storage */ }
    }
    if (typeof caches === 'undefined') throw new Error('no local storage: neither OPFS nor Cache Storage is available');
    return new Store('cache');
  }

  /** Size of a complete blob, or -1. @param {string} key */
  async size(key) {
    if (this.kind === 'opfs') { try { return (await (await this.blobs.getFileHandle(key)).getFile()).size; } catch { return -1; } }
    const r = await (await caches.open(CACHE)).match(blobUrl(key, 'meta'));
    return r ? Number(r.headers.get('x-bytes') ?? -1) : -1;
  }

  /** @param {Part} p */
  async has(p) { return (await this.size(p.key)) === p.bytes; }

  /** Bytes of an interrupted download of this blob that are safely on disk (0 if none). @param {string} key */
  async partSize(key) {
    if (this.kind === 'opfs') { try { return (await (await this.blobs.getFileHandle(key + '.part')).getFile()).size; } catch { return 0; } }
    const c = await caches.open(CACHE);
    let n = 0;
    for (let i = 0; ; i++) { const r = await c.match(blobUrl(key, i)); if (!r) return n; n += Number(r.headers.get('x-bytes') ?? 0); }
  }

  /** Opens an append-only writer for a blob being downloaded (worker only for OPFS), positioned after the flushed part.
   *  close() commits it under its key: a blob that exists under its key is always whole.
   *  @param {string} key @param {number} from bytes already present (from partSize, or 0 to start over) */
  async writer(key, from) {
    if (this.kind === 'opfs') {
      const fh = await this.blobs.getFileHandle(key + '.part', { create: true });
      const h = await fh.createSyncAccessHandle();
      h.truncate(from);
      let at = from, since = 0;
      return {
        /** @param {Uint8Array} d */
        write: (d) => {
          let off = 0;
          while (off < d.length) off += h.write(off ? d.subarray(off) : d, { at: at + off });
          at += d.length; since += d.length;
          if (since >= 4 * 1024 * 1024) { h.flush(); since = 0; } // what a resume can keep
        },
        close: async () => { h.flush(); h.close(); await fh.move(key); },
        abort: async () => { try { h.flush(); } finally { h.close(); } },
      };
    }
    const c = await caches.open(CACHE);
    let seg = Math.floor(from / SEG), pending = /** @type {Uint8Array[]} */ ([]), n = 0, total = from;
    if (from % SEG) throw new Error('cache store resumes at segment boundaries only');
    const flush = async () => {
      if (!n) return;
      const b = new Uint8Array(n); let o = 0; for (const p of pending) { b.set(p, o); o += p.length; }
      await c.put(blobUrl(key, seg++), new Response(b, { headers: { 'x-bytes': String(n) } }));
      pending = []; n = 0;
    };
    return {
      /** @param {Uint8Array} d */
      write: async (d) => {
        let off = 0;
        while (off < d.length) {
          const take = Math.min(SEG - n, d.length - off);
          pending.push(d.slice(off, off + take)); n += take; off += take; total += take;
          if (n === SEG) await flush();
        }
      },
      close: async () => { await flush(); await c.put(blobUrl(key, 'meta'), new Response('', { headers: { 'x-bytes': String(total) } })); },
      abort: async () => { /* complete segments are kept for resume; the partial one is dropped */ },
    };  }

  /** A reader for one blob: read(dest, at) fills dest from offset at. close() when done.
   *  @param {string} key */
  async reader(key) {
    if (this.kind === 'opfs') {
      const fh = await this.blobs.getFileHandle(key);
      if (inWorker && 'createSyncAccessHandle' in fh) {
        /** @type {any} */ let h;
        try { h = await /** @type {any} */ (fh).createSyncAccessHandle({ mode: 'read-only' }); } catch { h = await /** @type {any} */ (fh).createSyncAccessHandle(); }
        return {
          size: h.getSize(),
          /** @param {Uint8Array} dest @param {number} at */
          read: async (dest, at) => {
            let off = 0;
            while (off < dest.length) { const n = h.read(dest.subarray(off), { at: at + off }); if (n <= 0) throw new Error('short read from local store'); off += n; }
            return dest;
          },
          close: () => h.close(),
        };
      }
      const f = await fh.getFile();
      return {
        size: f.size,
        /** @param {Uint8Array} dest @param {number} at */
        read: async (dest, at) => { dest.set(new Uint8Array(await f.slice(at, at + dest.length).arrayBuffer())); return dest; },
        close: () => {},
      };
    }
    const c = await caches.open(CACHE);
    const meta = await c.match(blobUrl(key, 'meta'));
    if (!meta) throw new Error('blob ' + key.slice(0, 16) + ' missing from Cache Storage; reinstall the model');
    return {
      size: Number(meta.headers.get('x-bytes')),
      /** @param {Uint8Array} dest @param {number} at */
      read: async (dest, at) => {
        let off = 0;
        while (off < dest.length) {
          const pos = at + off, seg = Math.floor(pos / SEG), r = await c.match(blobUrl(key, seg));
          if (!r) throw new Error('blob segment missing; reinstall the model');
          const b = new Uint8Array(await r.arrayBuffer()), from = pos - seg * SEG, take = Math.min(b.length - from, dest.length - off);
          dest.set(b.subarray(from, from + take), off); off += take;
        }
        return dest;
      },
      close: () => {},
    };
  }

  /** Removes a blob and any partial download of it. @param {string} key */
  async remove(key) {
    if (this.kind === 'opfs') {
      for (const n of [key, key + '.part']) await this.blobs.removeEntry(n).catch(() => {});
      return;
    }
    const c = await caches.open(CACHE);
    for (const req of await c.keys()) if (new URL(req.url).pathname.startsWith('/__tts-store/blobs/' + key + '/')) await c.delete(req);
  }

  /** Every stored blob: key -> bytes. Partial downloads are listed as "<key>.part". */
  async list() {
    /** @type {Map<string, number>} */ const out = new Map();
    if (this.kind === 'opfs') {
      for await (const [name, h] of this.blobs.entries()) if (h.kind === 'file' && name !== '.probe') out.set(name, (await h.getFile()).size);
      return out;
    }
    const c = await caches.open(CACHE);
    /** @type {Map<string, number>} */ const parts = new Map();
    for (const req of await c.keys()) {
      const p = new URL(req.url).pathname;
      if (!p.startsWith('/__tts-store/blobs/')) continue;
      const [key, seg] = p.slice('/__tts-store/blobs/'.length).split('/');
      const r = await c.match(req), n = Number(r?.headers.get('x-bytes') ?? 0);
      if (seg === 'meta') out.set(key, n); else parts.set(key, (parts.get(key) ?? 0) + n);
    }
    for (const [k, n] of parts) if (!out.has(k)) out.set(k + '.part', n);
    return out;
  }

  /** @param {string} model @param {string} tier */
  markName(model, tier) { return encodeURIComponent(model) + '.' + tier + '.json'; }

  /** @param {Marker} m */
  async mark(m) {
    const body = JSON.stringify(m);
    if (this.kind === 'opfs') {
      const fh = await this.marks.getFileHandle(this.markName(m.model, m.tier), { create: true });
      if ('createWritable' in fh) { const w = await fh.createWritable(); await w.write(body); await w.close(); }
      else { const h = await fh.createSyncAccessHandle(); try { const b = new TextEncoder().encode(body); h.truncate(0); h.write(b, { at: 0 }); h.flush(); } finally { h.close(); } }
      return;
    }
    await (await caches.open(CACHE)).put(markUrl(this.markName(m.model, m.tier)), new Response(body));
  }

  /** @param {string} model @param {string} tier @returns {Promise<Marker | null>} */
  async marker(model, tier) {
    try {
      if (this.kind === 'opfs') return JSON.parse(await (await (await this.marks.getFileHandle(this.markName(model, tier))).getFile()).text());
      const r = await (await caches.open(CACHE)).match(markUrl(this.markName(model, tier)));
      return r ? JSON.parse(await r.text()) : null;
    } catch { return null; }
  }

  /** @returns {Promise<Marker[]>} */
  async markers() {
    /** @type {Marker[]} */ const out = [];
    if (this.kind === 'opfs') {
      for await (const [, h] of this.marks.entries()) if (h.kind === 'file') { try { out.push(JSON.parse(await (await h.getFile()).text())); } catch { /* torn marker */ } }
      return out;
    }
    const c = await caches.open(CACHE);
    for (const req of await c.keys()) if (new URL(req.url).pathname.startsWith('/__tts-store/installed/')) { const r = await c.match(req); if (r) out.push(JSON.parse(await r.text())); }
    return out;
  }

  /** @param {string} model @param {string} tier */
  async unmark(model, tier) {
    if (this.kind === 'opfs') { await this.marks.removeEntry(this.markName(model, tier)).catch(() => {}); return; }
    await (await caches.open(CACHE)).delete(markUrl(this.markName(model, tier)));
  }
}

/** Read side used by adapters inside the engine worker: one installed tier's files, read from the store. */
export class TierFiles {
  /** @param {Store} store @param {TierEntry} entry @param {{ chunkBytes?: number }} [o] */
  constructor(store, entry, o = {}) {
    this.store = store; this.entry = entry;
    /** @type {Map<string, TierFile>} */ this.byPath = new Map(entry.files.map((f) => [f.path, f]));
    this.readBytes = 0;
    this.chunkBytes = o.chunkBytes ?? 1024 * 1024; // P3-C: 1 MiB chunks keep the transient upload memory small
  }

  /** @param {string} path */
  file(path) { const f = this.byPath.get(path); if (!f) throw new Error('tier ' + this.entry.tier + ' has no file ' + path); return f; }
  /** @param {string} path */
  has(path) { return this.byPath.has(path); }
  /** @param {string} path */
  size(path) { return this.file(path).bytes; }
  list() { return [...this.byPath.keys()]; }

  /** The whole file in one new buffer, read straight into it (no other copy). Callers drop it after use.
   *  @param {string} path */
  async bytes(path) {
    const f = this.file(path), out = new Uint8Array(f.bytes);
    let off = 0;
    for (const p of f.parts) {
      const r = await this.store.reader(p.key);
      try { if (r.size !== p.bytes) throw new Error('stored blob ' + p.key.slice(0, 16) + ' has the wrong size; reinstall the model'); await r.read(out.subarray(off, off + p.bytes), 0); }
      finally { r.close(); }
      off += p.bytes;
    }
    this.readBytes += f.bytes;
    return out;
  }

  /** Random access that outlives init: read(offset, dest) is synchronous (sync access handles on OPFS in a worker), so an
   *  engine can pull a few bytes per request (e.g. embedding rows) instead of holding a table. close() releases the
   *  handles. On Cache Storage, or outside a worker, the file is read once into memory (no sync API there).
   *  @param {string} path @returns {Promise<{ read(offset: number, dest: ArrayBufferView): void, close(): void }>} */
  async rows(path) {
    const f = this.file(path);
    if (this.store.kind === 'opfs' && inWorker) {
      const parts = [];
      let start = 0;
      try {
        for (const p of f.parts) {
          const fh = await this.store.blobs.getFileHandle(p.key);
          /** @type {any} */ let h;
          try { h = await fh.createSyncAccessHandle({ mode: 'read-only' }); } catch { h = await fh.createSyncAccessHandle(); }
          parts.push({ start, end: start + p.bytes, h });
          start += p.bytes;
        }
      } catch (e) { for (const p of parts) p.h.close(); throw e; }
      return {
        read(offset, dest) {
          const out = new Uint8Array(dest.buffer, dest.byteOffset, dest.byteLength);
          let o = 0;
          while (o < out.length) {
            const pos = offset + o, p = parts.find((x) => pos >= x.start && pos < x.end);
            if (!p) throw new RangeError('read past the end of ' + path);
            const n = p.h.read(out.subarray(o, Math.min(out.length, o + (p.end - pos))), { at: pos - p.start });
            if (n <= 0) throw new Error('short read from ' + path);
            o += n;
          }
        },
        close() { for (const p of parts) { try { p.h.close(); } catch { /* closed */ } } parts.length = 0; },
      };
    }
    let all = /** @type {Uint8Array | null} */ (await this.bytes(path));
    return {
      read(offset, dest) { if (!all) throw new Error(path + ' is closed'); new Uint8Array(dest.buffer, dest.byteOffset, dest.byteLength).set(all.subarray(offset, offset + dest.byteLength)); },
      close() { all = null; },
    };
  }

  /** Streams a file through one reusable buffer of at most chunkBytes: yields { offset, data }, where data is valid only
   *  until the next iteration (callers upload or copy it at once). Peak memory: one chunk. Chunk sizes are multiples of
   *  4 except the file's last. @param {string} path */
  async *chunks(path) {
    const f = this.file(path);
    const buf = new Uint8Array(Math.max(4, Math.min(this.chunkBytes, f.bytes)));
    let off = 0;
    for (const p of f.parts) {
      const r = await this.store.reader(p.key);
      try {
        for (let at = 0; at < p.bytes;) {
          const n = Math.min(buf.length, p.bytes - at), data = buf.subarray(0, n);
          await r.read(data, at);
          yield { offset: off + at, data };
          at += n;
        }
      } finally { r.close(); }
      off += p.bytes;
    }
    this.readBytes += f.bytes;
  }
}

export const hex = (/** @type {ArrayBuffer} */ b) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, '0')).join('');
/** @param {BufferSource} bytes */
export async function sha256Hex(bytes) { return hex(await crypto.subtle.digest('SHA-256', bytes)); }
