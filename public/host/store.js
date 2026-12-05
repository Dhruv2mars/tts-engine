// @ts-check
// Local model store. Each stored file is a "blob" named by its content: the sha256 (Hugging Face LFS files and pack
// shards) or "git-<blob id>" (small Hugging Face files that are not in LFS). A blob shared by two models or tiers is
// stored once. Install markers record which blobs make up an installed model tier.
// Backend: OPFS (navigator.storage.getDirectory) only; installs need its sync access handles in workers.
// Writes happen in a worker (install-worker.js) through sync access handles: bytes land in place as they stream in, so
// an interrupted download resumes from what was flushed. Reads in a worker go straight into the caller's buffer.

/** @typedef {{ key: string, bytes: number }} Part */
/** @typedef {{ path: string, bytes: number, parts: Part[] }} TierFile */
/** @typedef {{ tier: import('../../src/contract').Tier, adapter: string, options?: Record<string, any>, files: TierFile[] }} TierEntry */
/** @typedef {{ model: string, tier: string, revision: string, bytes: number, keys: string[], info: any, entry: TierEntry, at: number }} Marker */

const DIR = 'tts-engine';
const inWorker = typeof globalThis.WorkerGlobalScope !== 'undefined';

export class Store {
  constructor() { /** @type {any} */ this.blobs = null; /** @type {any} */ this.marks = null; }

  static async open() {
    if (!globalThis.navigator?.storage?.getDirectory) throw new Error('no local storage: this browser has no Origin Private File System (navigator.storage.getDirectory), which tts-engine stores models in');
    const s = new Store();
    let probe;
    try {
      const root = await (await navigator.storage.getDirectory()).getDirectoryHandle(DIR, { create: true });
      s.blobs = await root.getDirectoryHandle('blobs', { create: true });
      s.marks = await root.getDirectoryHandle('installed', { create: true });
      probe = await s.blobs.getFileHandle('.probe', { create: true });
    } catch (e) { throw new Error('no local storage: the Origin Private File System is not usable here (' + String(/** @type {any} */ (e)?.message ?? e) + '; private windows may block it)'); }
    // installs write through sync access handles in a worker; the page only reads, lists and deletes
    if (inWorker && !('createSyncAccessHandle' in probe)) throw new Error('no local storage: this browser lacks OPFS sync access handles (FileSystemFileHandle.createSyncAccessHandle) in workers, which installs and loads need');
    return s;
  }

  /** Size of a complete blob, or -1. @param {string} key */
  async size(key) {
    try { return (await (await this.blobs.getFileHandle(key)).getFile()).size; } catch { return -1; }
  }

  /** @param {Part} p */
  async has(p) { return (await this.size(p.key)) === p.bytes; }

  /** Bytes of an interrupted download of this blob that are safely on disk (0 if none). @param {string} key */
  async partSize(key) {
    try { return (await (await this.blobs.getFileHandle(key + '.part')).getFile()).size; } catch { return 0; }
  }

  /** Opens an append-only writer for a blob being downloaded (worker only for OPFS), positioned after the flushed part.
   *  close() commits it under its key: a blob that exists under its key is always whole.
   *  @param {string} key @param {number} from bytes already present (from partSize, or 0 to start over) */
  async writer(key, from) {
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

  /** A reader for one blob: read(dest, at) fills dest from offset at. close() when done.
   *  @param {string} key */
  async reader(key) {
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

  /** Removes a blob and any partial download of it. @param {string} key */
  async remove(key) {
    for (const n of [key, key + '.part']) await this.blobs.removeEntry(n).catch(() => {});
  }

  /** Every stored blob: key -> bytes. Partial downloads are listed as "<key>.part". */
  async list() {
    /** @type {Map<string, number>} */ const out = new Map();
    for await (const [name, h] of this.blobs.entries()) if (h.kind === 'file' && name !== '.probe') out.set(name, (await h.getFile()).size);
    return out;
  }

  /** @param {string} model @param {string} tier */
  markName(model, tier) { return encodeURIComponent(model) + '.' + tier + '.json'; }

  /** @param {Marker} m */
  async mark(m) {
    const body = JSON.stringify(m);
    const fh = await this.marks.getFileHandle(this.markName(m.model, m.tier), { create: true });
    if ('createWritable' in fh) { const w = await fh.createWritable(); await w.write(body); await w.close(); }
    else { const h = await fh.createSyncAccessHandle(); try { const b = new TextEncoder().encode(body); h.truncate(0); h.write(b, { at: 0 }); h.flush(); } finally { h.close(); } }
  }

  /** @param {string} model @param {string} tier @returns {Promise<Marker | null>} */
  async marker(model, tier) {
    try { return JSON.parse(await (await (await this.marks.getFileHandle(this.markName(model, tier))).getFile()).text()); } catch { return null; }
  }

  /** @returns {Promise<Marker[]>} */
  async markers() {
    /** @type {Marker[]} */ const out = [];
    for await (const [, h] of this.marks.entries()) if (h.kind === 'file') { try { out.push(JSON.parse(await (await h.getFile()).text())); } catch { /* torn marker */ } }
    return out;
  }

  /** @param {string} model @param {string} tier */
  async unmark(model, tier) {
    await this.marks.removeEntry(this.markName(model, tier)).catch(() => {});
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
   *  handles. Outside a worker the file is read once into memory (no sync API there).
   *  @param {string} path @returns {Promise<{ read(offset: number, dest: ArrayBufferView): void, close(): void }>} */
  async rows(path) {
    const f = this.file(path);
    if (inWorker) {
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
