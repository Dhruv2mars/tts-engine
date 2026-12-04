// @ts-check
// Local model store. Content-addressed: every shard is kept once under its sha256, whichever model or tier names it,
// so shared files (tokenizer, voice) are stored once. Install markers record which shards make up an installed tier.
// Backend: OPFS (navigator.storage.getDirectory) when it works, else Cache Storage. Usable from the page and from workers;
// in a worker, OPFS reads go straight into the caller's buffer through a sync access handle (no intermediate copy).

/** @typedef {{ name: string, bytes: number, sha256: string }} Shard */
/** @typedef {{ path: string, bytes: number, sha256: string, shards: Shard[] }} TierFile */
/** @typedef {{ tier: import('../../src/contract').Tier, base: string, bytes: number, files: TierFile[], runtime: string[], requires: Record<string, any>, options?: Record<string, any> }} TierEntry */
/** @typedef {{ model: string, tier: string, bytes: number, shards: string[], at: number }} Marker */

const DIR = 'tts-engine';
const CACHE = 'tts-engine-store';

export class Store {
  /** @param {'opfs' | 'cache'} kind */
  constructor(kind) { this.kind = kind; /** @type {FileSystemDirectoryHandle | null} */ this.blobs = null; /** @type {FileSystemDirectoryHandle | null} */ this.marks = null; }

  /** @param {{ prefer?: 'opfs' | 'cache' }} [o] */
  static async open(o = {}) {
    if (o.prefer !== 'cache' && globalThis.navigator?.storage?.getDirectory) {
      try {
        const root = await (await navigator.storage.getDirectory()).getDirectoryHandle(DIR, { create: true });
        const s = new Store('opfs');
        s.blobs = await root.getDirectoryHandle('blobs', { create: true });
        s.marks = await root.getDirectoryHandle('installed', { create: true });
        // The page writes with createWritable(); a worker may write with a sync access handle. Need one of them.
        const probe = await s.blobs.getFileHandle('.probe', { create: true });
        if ('createWritable' in probe || typeof globalThis.WorkerGlobalScope !== 'undefined') return s;
      } catch { /* fall through to Cache Storage */ }
    }
    if (typeof caches === 'undefined') throw new Error('no local storage: neither OPFS nor Cache Storage is available');
    return new Store('cache');
  }

  /** @param {string} sha */
  key(sha) { return '/__tts-store/blobs/' + sha; }

  /** Size of a stored blob, or -1. @param {string} sha */
  async size(sha) {
    if (this.kind === 'opfs') {
      try { return (await (await /** @type {FileSystemDirectoryHandle} */ (this.blobs).getFileHandle(sha)).getFile()).size; } catch { return -1; }
    }
    const r = await (await caches.open(CACHE)).match(this.key(sha));
    return r ? Number(r.headers.get('x-bytes') ?? -1) : -1;
  }

  /** @param {Shard} s */
  async has(s) { return (await this.size(s.sha256)) === s.bytes; }

  /** Writes a verified blob. A write is atomic: OPFS commits on close(), so a crash leaves no blob or a whole one.
   *  @param {string} sha @param {Uint8Array} bytes */
  async put(sha, bytes) {
    if (this.kind === 'opfs') {
      const fh = await /** @type {FileSystemDirectoryHandle} */ (this.blobs).getFileHandle(sha + '.part', { create: true });
      if ('createWritable' in fh) {
        const w = await fh.createWritable({ keepExistingData: false });
        await w.write(/** @type {any} */ (bytes)); await w.close();
      } else {
        const h = await /** @type {any} */ (fh).createSyncAccessHandle();
        try { h.truncate(0); h.write(bytes, { at: 0 }); h.flush(); } finally { h.close(); }
      }
      await /** @type {any} */ (fh).move(sha); // rename is the commit point: a blob named by its hash is always whole
      return;
    }
    await (await caches.open(CACHE)).put(this.key(sha), new Response(/** @type {any} */ (bytes), { headers: { 'x-bytes': String(bytes.length), 'content-type': 'application/octet-stream' } }));
  }

  /** Reads a blob into dest (exactly dest.length bytes). @param {string} sha @param {Uint8Array} dest */
  async readInto(sha, dest) {
    if (this.kind === 'opfs') {
      const fh = await /** @type {FileSystemDirectoryHandle} */ (this.blobs).getFileHandle(sha);
      if (typeof globalThis.WorkerGlobalScope !== 'undefined' && 'createSyncAccessHandle' in fh) {
        /** @type {any} */ let h;
        try { h = await /** @type {any} */ (fh).createSyncAccessHandle({ mode: 'read-only' }); } catch { h = await /** @type {any} */ (fh).createSyncAccessHandle(); }
        try {
          if (h.getSize() !== dest.length) throw new Error('stored blob ' + sha.slice(0, 12) + ' has the wrong size; reinstall the model');
          let off = 0;
          while (off < dest.length) { const n = h.read(dest.subarray(off), { at: off }); if (n <= 0) throw new Error('short read'); off += n; }
        } finally { h.close(); }
        return dest;
      }
      const f = await fh.getFile();
      if (f.size !== dest.length) throw new Error('stored blob ' + sha.slice(0, 12) + ' has the wrong size; reinstall the model');
      dest.set(new Uint8Array(await f.arrayBuffer()));
      return dest;
    }
    const r = await (await caches.open(CACHE)).match(this.key(sha));
    if (!r) throw new Error('blob ' + sha.slice(0, 12) + ' missing from Cache Storage; reinstall the model');
    const b = new Uint8Array(await r.arrayBuffer());
    if (b.length !== dest.length) throw new Error('stored blob has the wrong size');
    dest.set(b);
    return dest;
  }

  /** @param {string} sha */
  async remove(sha) {
    if (this.kind === 'opfs') { await /** @type {FileSystemDirectoryHandle} */ (this.blobs).removeEntry(sha).catch(() => {}); return; }
    await (await caches.open(CACHE)).delete(this.key(sha));
  }

  /** All stored blobs: sha -> bytes (partial '.part' files are listed under their own name). */
  async list() {
    /** @type {Map<string, number>} */ const out = new Map();
    if (this.kind === 'opfs') {
      for await (const [name, h] of /** @type {any} */ (this.blobs).entries()) if (h.kind === 'file') out.set(name, (await h.getFile()).size);
      return out;
    }
    const c = await caches.open(CACHE);
    for (const req of await c.keys()) {
      const sha = new URL(req.url).pathname.split('/').pop() ?? '';
      const r = await c.match(req); out.set(sha, Number(r?.headers.get('x-bytes') ?? 0));
    }
    return out;
  }

  /** @param {string} model @param {string} tier */
  markName(model, tier) { return model + '.' + tier + '.json'; }

  /** @param {Marker} m */
  async mark(m) {
    const body = JSON.stringify(m);
    if (this.kind === 'opfs') {
      const fh = await /** @type {FileSystemDirectoryHandle} */ (this.marks).getFileHandle(this.markName(m.model, m.tier), { create: true });
      if ('createWritable' in fh) { const w = await fh.createWritable(); await w.write(body); await w.close(); }
      else { const h = await /** @type {any} */ (fh).createSyncAccessHandle(); try { const b = new TextEncoder().encode(body); h.truncate(0); h.write(b, { at: 0 }); h.flush(); } finally { h.close(); } }
      return;
    }
    await (await caches.open(CACHE)).put('/__tts-store/installed/' + this.markName(m.model, m.tier), new Response(body));
  }

  /** @param {string} model @param {string} tier @returns {Promise<Marker | null>} */
  async marker(model, tier) {
    try {
      if (this.kind === 'opfs') return JSON.parse(await (await (await /** @type {FileSystemDirectoryHandle} */ (this.marks).getFileHandle(this.markName(model, tier))).getFile()).text());
      const r = await (await caches.open(CACHE)).match('/__tts-store/installed/' + this.markName(model, tier));
      return r ? JSON.parse(await r.text()) : null;
    } catch { return null; }
  }

  /** @returns {Promise<Marker[]>} */
  async markers() {
    /** @type {Marker[]} */ const out = [];
    if (this.kind === 'opfs') {
      for await (const [, h] of /** @type {any} */ (this.marks).entries()) if (h.kind === 'file') { try { out.push(JSON.parse(await (await h.getFile()).text())); } catch { /* torn marker: ignore */ } }
      return out;
    }
    const c = await caches.open(CACHE);
    for (const req of await c.keys()) if (new URL(req.url).pathname.startsWith('/__tts-store/installed/')) { const r = await c.match(req); if (r) out.push(JSON.parse(await r.text())); }
    return out;
  }

  /** @param {string} model @param {string} tier */
  async unmark(model, tier) {
    if (this.kind === 'opfs') { await /** @type {FileSystemDirectoryHandle} */ (this.marks).removeEntry(this.markName(model, tier)).catch(() => {}); return; }
    await (await caches.open(CACHE)).delete('/__tts-store/installed/' + this.markName(model, tier));
  }
}

/** Read side used by adapters inside the engine worker: one tier's files, served shard by shard from the store. */
export class TierFiles {
  /** @param {Store} store @param {TierEntry} entry */
  constructor(store, entry) {
    this.store = store; this.entry = entry;
    /** @type {Map<string, TierFile>} */ this.byPath = new Map(entry.files.map((f) => [f.path, f]));
    this.readBytes = 0;
  }

  /** @param {string} path */
  file(path) { const f = this.byPath.get(path); if (!f) throw new Error('tier ' + this.entry.tier + ' has no file ' + path); return f; }
  /** @param {string} path */
  size(path) { return this.file(path).bytes; }
  list() { return [...this.byPath.keys()]; }

  /** The whole file in one new buffer, filled shard by shard (no other copy). Callers release it after use.
   *  @param {string} path */
  async bytes(path) {
    const f = this.file(path), out = new Uint8Array(f.bytes);
    let off = 0;
    for (const s of f.shards) { await this.store.readInto(s.sha256, out.subarray(off, off + s.bytes)); off += s.bytes; }
    this.readBytes += f.bytes;
    return out;
  }

  /** Streams a file shard by shard through one reusable buffer: yields { offset, data } where data is only valid until
   *  the next iteration (callers copy or upload it at once). Peak memory: one shard.
   *  @param {string} path */
  async *chunks(path) {
    const f = this.file(path);
    const buf = new Uint8Array(Math.max(1, ...f.shards.map((s) => s.bytes)));
    let off = 0;
    for (const s of f.shards) {
      const data = buf.subarray(0, s.bytes);
      await this.store.readInto(s.sha256, data);
      yield { offset: off, data };
      off += s.bytes;
    }
    this.readBytes += f.bytes;
  }
}

export const hex = (/** @type {ArrayBuffer} */ b) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, '0')).join('');
/** @param {BufferSource} bytes */
export async function sha256Hex(bytes) { return hex(await crypto.subtle.digest('SHA-256', bytes)); }
