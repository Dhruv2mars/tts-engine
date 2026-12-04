// gpucore/staging: a ring of reusable MAP_READ staging buffers for GPU -> CPU readback. Model-agnostic.
// copy() records a copy into an encoder and returns a ticket; after the encoder's submit, ticket.map() starts the map
// and ticket.read(fn) hands fn a Float32Array view of the mapped bytes (valid only inside fn), then recycles the buffer.
const MAP_READ = 0x1, COPY_DST = 0x8;
export class StagingRing {
  constructor(gpu) { this.gpu = gpu; this.pool = new Map(); this.created = 0; this.reused = 0; this.mapWaitMs = 0; this.bytesRead = 0; }

  acquire(bytes) {
    const size = Math.max(256, 2 ** Math.ceil(Math.log2(bytes))); // power-of-two size classes keep the pool small
    const list = this.pool.get(size);
    if (list?.length) { this.reused++; return list.pop(); }
    this.created++;
    return this.gpu.buffer(size, MAP_READ | COPY_DST, null, 'staging');
  }

  release(buf) {
    const size = buf.size;
    if (!this.pool.has(size)) this.pool.set(size, []);
    this.pool.get(size).push(buf);
  }

  copy(encoder, src, srcOffset, bytes) {
    const buf = this.acquire(bytes);
    encoder.copyBufferToBuffer(src, srcOffset, buf, 0, Math.ceil(bytes / 4) * 4);
    const ring = this;
    const ticket = {
      buf, bytes, mapping: null, done: false,
      map() { this.mapping ??= buf.mapAsync(1 /* READ */, 0, Math.ceil(bytes / 4) * 4); return this.mapping; },
      async read(fn) {
        const t = performance.now();
        await this.map();
        ring.mapWaitMs += performance.now() - t;
        try { return fn(new Float32Array(buf.getMappedRange(0, Math.ceil(bytes / 4) * 4), 0, bytes / 4)); }
        finally { buf.unmap(); ring.release(buf); ring.bytesRead += bytes; this.done = true; }
      },
      async discard() { await this.map(); buf.unmap(); ring.release(buf); this.done = true; },
    };
    return ticket;
  }

  destroy() { for (const list of this.pool.values()) for (const b of list) this.gpu.free(b); this.pool.clear(); }
  stats() { return { created: this.created, reused: this.reused, mapWaitMs: this.mapWaitMs, bytesRead: this.bytesRead }; }
}
