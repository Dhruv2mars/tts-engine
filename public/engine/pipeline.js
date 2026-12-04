// Producer side of the decoder pipeline: the autoregressive loop hands frames to one or more decoder
// workers in blocks and never waits for them. finish() resolves once every stream's audio has come back.
export class DecodePipeline {
  // `count` workers each get their own session and thread pool; streams are spread round-robin.
  static async start(url, init, bytes, count = 1) {
    const pipe = new DecodePipeline(Array.from({ length: count }, () => new Worker(url, { type: 'module' })));
    const infos = [];
    for (const [i, w] of pipe.workers.entries()) { // one at a time: parallel session creation doubles transient memory
      const own = i === count - 1 ? bytes : bytes.slice();
      infos.push(await pipe.request({ op: 'init', ...init, bytes: own }, [own.buffer], w));
    }
    pipe.info = { threads: infos[0].threads, workers: count };
    return pipe;
  }

  constructor(workers) {
    this.workers = workers; this.streams = new Map(); this.waiters = new Map(); this.seq = 0; this.error = null; this.finishing = null; this.next = 0;
    for (const w of workers) {
      w.onmessage = ({ data }) => this.receive(data);
      w.onerror = (e) => this.fail(new Error('decoder worker: ' + (e.message ?? 'crashed')));
    }
  }

  request(msg, transfer = [], worker = this.workers[0]) {
    return new Promise((resolve, reject) => {
      const req = ++this.seq;
      this.waiters.set(req, { resolve, reject });
      worker.postMessage({ ...msg, req }, transfer);
    });
  }

  receive(d) {
    if (d.req) {
      const w = this.waiters.get(d.req);
      this.waiters.delete(d.req);
      return d.error ? w?.reject(new Error(d.error)) : w?.resolve(d.value);
    }
    if (d.op === 'error') return this.fail(new Error('decoder: ' + d.error));
    const s = this.streams.get(d.id);
    if (!s) return;
    if (this.callLog && this.callLog.lastAt !== d.at) { this.callLog.lastAt = d.at; this.callLog.push([d.batch, d.T, +(d.runMs * d.batch).toFixed(1)]); }
    s.pcm.push(d.pcm);
    s.frames += d.frames;
    s.firstAt ??= d.at;
    s.runMs += d.runMs;
    s.calls++;
    if (d.end) { s.done = true; s.lastAt = d.at; this.settle(); }
  }

  fail(error) {
    this.error ??= error;
    for (const w of this.waiters.values()) w.reject(error);
    this.waiters.clear();
    this.finishing?.reject(error);
    this.finishing = null;
  }

  open(id, { block, firstBlock = block }) {
    const worker = this.next++ % this.workers.length;
    this.streams.set(id, { id, worker, block, firstBlock, buf: [], sent: 0, ended: false, posted: false, pcm: [], frames: 0, firstAt: null, lastAt: null, runMs: 0, calls: 0, done: false });
  }
  add(id, frame) { this.streams.get(id).buf.push(frame); }
  end(id) { this.streams.get(id).ended = true; }

  // Post every stream whose next block is complete (or that has ended), one message per worker.
  flush() {
    const batches = this.workers.map(() => ({ items: [], transfer: [] }));
    for (const s of this.streams.values()) {
      if (s.posted || !(s.ended || s.buf.length >= (s.sent ? s.block : s.firstBlock))) continue;
      const size = s.buf[0]?.length ?? 0, data = new Float32Array(s.buf.length * size);
      s.buf.forEach((f, i) => data.set(f, i * size));
      batches[s.worker].items.push({ id: s.id, data, end: s.ended, block: s.block, firstBlock: s.firstBlock });
      batches[s.worker].transfer.push(data.buffer);
      s.sent += s.buf.length;
      s.buf = [];
      s.posted = s.ended;
    }
    batches.forEach((b, i) => { if (b.items.length) this.workers[i].postMessage({ op: 'frames', items: b.items }, b.transfer); });
  }

  finish() {
    this.flush();
    return new Promise((resolve, reject) => {
      if (this.error) return reject(this.error);
      this.finishing = { resolve, reject };
      this.settle();
    });
  }

  settle() {
    if (!this.finishing || [...this.streams.values()].some((s) => !s.done)) return;
    const result = this.streams;
    this.streams = new Map();
    this.next = 0;
    this.finishing.resolve(result);
    this.finishing = null;
  }

  /** Sum of the decoder workers' WASM heaps. */
  async memory() {
    const v = await Promise.all(this.workers.map((w) => this.request({ op: 'memory' }, [], w).catch(() => 0)));
    return v.reduce((a, b) => a + b, 0);
  }

  terminate() { this.cancel(); for (const w of this.workers) w.terminate(); this.workers = []; }

  cancel() {
    const ids = [...this.streams.keys()];
    this.streams.clear();
    this.next = 0;
    for (const w of this.workers) w.postMessage({ op: 'drop', ids });
  }
}
