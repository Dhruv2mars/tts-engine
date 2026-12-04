// gpucore/pacer: keeps at most `depth` paced command buffers in flight on one queue. Model-agnostic.
// Each paced submit may carry staging tickets; next() waits for the oldest submit's tickets (its work is then done on the
// GPU) and returns its tag. Unpaced submits (e.g. a decoder block queued behind the loop) go through submitFree().
export class SubmitPacer {
  constructor(gpu, depth = 2) { this.gpu = gpu; this.depth = Math.max(1, depth); this.queue = []; this.submits = 0; this.encodeMs = 0; this.waitMs = 0; }
  get inFlight() { return this.queue.length; }
  get full() { return this.queue.length >= this.depth; }

  submit(encoder, tickets = [], tag = null) {
    this.gpu.queue.submit([encoder.finish()]);
    this.submits++;
    for (const t of tickets) t.map();
    this.queue.push({ tickets, tag, at: performance.now() });
  }

  submitFree(encoder) { this.gpu.queue.submit([encoder.finish()]); this.submits++; }

  /** Waits for the oldest paced submit; returns { tag, tickets, latencyMs } with the tickets mapped (caller reads them). */
  async next() {
    const e = this.queue.shift();
    if (!e) return null;
    const t = performance.now();
    await Promise.all(e.tickets.map((x) => x.map()));
    this.waitMs += performance.now() - t;
    return { ...e, latencyMs: performance.now() - e.at };
  }

  async drain() { const out = []; while (this.queue.length) out.push(await this.next()); return out; }
}
