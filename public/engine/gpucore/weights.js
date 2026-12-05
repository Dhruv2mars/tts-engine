// gpucore/weights: verified weight fetch (SHA256SUMS) and upload of a tensor pack into GPU buffers. Model-agnostic.
// Pack format: index JSON { tensors: { name: { offset, bytes, dtype, shape } } } + one binary blob.
const hex = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');

export async function sha256(bytes) { return hex(await crypto.subtle.digest('SHA-256', bytes)); }

/** fetchBytes(path) -> Uint8Array (the host's cached fetch). Loads dir/SHA256SUMS, then every file, verifying each.
 *  consume(name, bytes) (optional) takes each verified file in order, one at a time, so the caller can upload it and
 *  release() it before the next large file arrives (bounds peak memory to about one file). */
export async function loadVerified(fetchBytes, dir, files, { verify = true, consume = null } = {}) {
  const t0 = performance.now();
  const sums = Object.fromEntries(new TextDecoder().decode(await fetchBytes(dir + '/SHA256SUMS')).trim().split('\n')
    .map((l) => l.trim().split(/\s+/)).map(([h, f]) => [f, h]));
  const missing = files.filter((f) => !sums[f]);
  if (missing.length) throw new Error(dir + '/SHA256SUMS lacks ' + missing.join(', '));
  const out = {};
  let fetchMs = 0, verifyMs = 0, consumeMs = 0, bytes = 0;
  const check = async (f, b) => { const t = performance.now(); if (verify && (await sha256(b)) !== sums[f]) throw new Error('sha256 mismatch: ' + f); verifyMs += performance.now() - t; };
  if (!consume) {
    await Promise.all(files.map(async (f) => { out[f] = await fetchBytes(dir + '/' + f); }));
    fetchMs = performance.now() - t0;
    for (const f of files) { await check(f, out[f]); bytes += out[f].byteLength; }
  } else {
    for (const f of files) {
      let t = performance.now();
      const b = await fetchBytes(dir + '/' + f);
      fetchMs += performance.now() - t;
      bytes += b.byteLength;
      await check(f, b);
      t = performance.now();
      out[f] = await consume(f, b);
      consumeMs += performance.now() - t;
    }
  }
  return { files: out, fetchMs, verifyMs, consumeMs, bytes, totalMs: performance.now() - t0 };
}

/** Frees a fetched buffer now instead of at the next GC (ArrayBuffer.prototype.transfer detaches the backing store). */
export function release(view) { try { view?.buffer?.transfer?.(0); } catch { /* shared or already detached */ } }

/** Uploads every tensor of a pack (filter(name) -> bool) as its own STORAGE buffer. Returns { name: GPUBuffer }.
 *  mode 'map' copies through mappedAtCreation; 'write' through queue.writeBuffer in slices of at most 8 MiB. */
export function uploadPack(gpu, index, blob, { usage = 0x80 | 0x8, filter = () => true, mode = 'map' } = {}) {
  const out = {};
  for (const [name, t] of Object.entries(index.tensors)) {
    if (!filter(name)) continue;
    out[name] = upload(gpu, blob.subarray(t.offset, t.offset + t.bytes), usage, mode, name);
  }
  return out;
}

export function upload(gpu, data, usage, mode = 'map', label) {
  if (mode === 'map') return gpu.buffer(data.byteLength, usage, data, label);
  const b = gpu.buffer(data.byteLength, usage | 0x8, null, label), SL = 8 << 20;
  const n = Math.floor(data.byteLength / 4) * 4;
  for (let o = 0; o < n; o += SL) gpu.queue.writeBuffer(b, o, data, o, Math.min(SL, n - o));
  if (n < data.byteLength) { const tail = new Uint8Array(4); tail.set(data.subarray(n)); gpu.queue.writeBuffer(b, n, tail); }
  return b;
}

/** Uploads through a small ring of our own MAP_WRITE staging buffers (default 4 x 1 MiB) instead of queue.writeBuffer:
 *  writeBuffer data travels through the browser's command transfer memory and the GPU process's upload staging, and both
 *  pools stayed grown after the upload (measured: +45 MiB renderer, +66 MiB GPU process for 153 MB of weights). Here at
 *  most slots x slot bytes are in flight on each side. write() offsets and lengths must be multiples of 4 (except the end
 *  of a buffer, which is zero-padded up to 4). destroy() when done. */
export class StagedWriter {
  constructor(gpu, { slot = 1 << 20, slots = 4 } = {}) {
    this.gpu = gpu; this.slot = slot; this.ready = []; this.waiters = []; this.all = []; this.inflight = new Set();
    for (let i = 0; i < slots; i++) { const b = gpu.device.createBuffer({ size: slot, usage: 0x2 | 0x4 /* MAP_WRITE | COPY_SRC */, mappedAtCreation: true, label: 'upload' }); this.all.push(b); this.ready.push(b); }
  }
  async take() { while (!this.ready.length) await new Promise((r) => this.waiters.push(r)); return this.ready.pop(); }
  async write(dst, dstOffset, data) {
    const dev = this.gpu.device;
    for (let o = 0; o < data.length;) {
      const n = Math.min(this.slot, data.length - o), n4 = Math.ceil(n / 4) * 4;
      const sb = await this.take();
      const m = new Uint8Array(sb.getMappedRange(0, n4));
      m.set(data.subarray(o, o + n)); if (n4 > n) m.fill(0, n, n4);
      sb.unmap();
      const enc = dev.createCommandEncoder(); enc.copyBufferToBuffer(sb, 0, dst, dstOffset + o, n4); dev.queue.submit([enc.finish()]);
      const p = sb.mapAsync(0x2).then(() => { this.inflight.delete(p); this.ready.push(sb); this.waiters.shift()?.(); });
      this.inflight.add(p);
      o += n;
    }
  }
  async flush() { await Promise.all([...this.inflight]); }
  async destroy() { await this.flush(); for (const b of this.all) b.destroy(); this.all = []; this.ready = []; }
}

/** Streams a tensor pack into one STORAGE buffer per tensor. chunks: async iterable of { offset, data } covering the blob in
 *  order (data may be a reused buffer: it is consumed before the next chunk is pulled). Tensors inside one chunk upload
 *  straight from it; a tensor that straddles chunks is assembled first (peak host memory: one chunk + one tensor).
 *  capture: tensor names whose bytes are also returned on the host. Returns { buffers, captured }. */
export async function uploadPackStream(gpu, index, chunks, { usage = 0x80 | 0x8, capture = [], writer = null } = {}) {
  const entries = Object.entries(index.tensors).sort((a, b) => a[1].offset - b[1].offset);
  const buffers = {}, captured = {}, partial = new Map();
  const done = async (name, bytes) => {
    if (capture.includes(name)) captured[name] = bytes.slice();
    if (!writer) { buffers[name] = upload(gpu, bytes, usage, 'write', name); return; }
    buffers[name] = gpu.buffer(bytes.byteLength, usage | 0x8, null, name);
    await writer.write(buffers[name], 0, bytes);
  };
  for (const [name, t] of entries) if (t.bytes === 0) await done(name, new Uint8Array(0));
  let first = 0;
  for await (const { offset, data } of chunks) {
    const end = offset + data.length;
    while (first < entries.length && entries[first][1].offset + entries[first][1].bytes <= offset) first++;
    for (let i = first; i < entries.length; i++) {
      const [name, t] = entries[i];
      if (t.offset >= end) break;
      const a = Math.max(t.offset, offset), b = Math.min(t.offset + t.bytes, end);
      if (a >= b || buffers[name]) continue;
      if (t.offset >= offset && t.offset + t.bytes <= end) { await done(name, data.subarray(t.offset - offset, t.offset - offset + t.bytes)); continue; }
      let p = partial.get(name);
      if (!p) partial.set(name, (p = { buf: new Uint8Array(t.bytes), got: 0 }));
      p.buf.set(data.subarray(a - offset, b - offset), a - t.offset);
      p.got += b - a;
      if (p.got === t.bytes) { await done(name, p.buf); partial.delete(name); }
    }
  }
  const missing = entries.filter(([n]) => !buffers[n]).map(([n]) => n);
  if (missing.length) throw new Error('pack ended before tensors ' + missing.slice(0, 5).join(', '));
  return { buffers, captured };
}

/** Streams one file into one GPU buffer (same slicing as upload(..., 'write')). ranges: [[offset, bytes]] copied out to the host. */
export async function uploadStream(gpu, chunks, size, usage, label, ranges = [], writer = null) {
  const b = gpu.buffer(size, usage | 0x8, null, label), SL = 8 << 20;
  const caps = ranges.map(([, n]) => new Uint8Array(n));
  for await (const { offset, data } of chunks) {
    if (offset % 4) throw new Error('unaligned chunk');
    if (writer) {
      await writer.write(b, offset, data);
      ranges.forEach(([ro, rn], i) => { const a = Math.max(ro, offset), z = Math.min(ro + rn, offset + data.length); if (a < z) caps[i].set(data.subarray(a - offset, z - offset), a - ro); });
      continue;
    }
    const n = Math.floor(data.byteLength / 4) * 4;
    for (let o = 0; o < n; o += SL) gpu.queue.writeBuffer(b, offset + o, data, o, Math.min(SL, n - o));
    if (n < data.byteLength) { const tail = new Uint8Array(4); tail.set(data.subarray(n)); gpu.queue.writeBuffer(b, offset + n, tail); }
    ranges.forEach(([ro, rn], i) => {
      const a = Math.max(ro, offset), z = Math.min(ro + rn, offset + data.length);
      if (a < z) caps[i].set(data.subarray(a - offset, z - offset), a - ro);
    });
  }
  return { buffer: b, captured: caps };
}

/** Host view of one tensor (no copy when aligned). */
export function tensorView(index, blob, name, Type = Float32Array) {
  const t = index.tensors[name];
  if (!t) throw new Error('no tensor ' + name);
  const off = blob.byteOffset + t.offset;
  return off % Type.BYTES_PER_ELEMENT === 0 ? new Type(blob.buffer, off, t.bytes / Type.BYTES_PER_ELEMENT) : new Type(blob.slice(t.offset, t.offset + t.bytes).buffer);
}
