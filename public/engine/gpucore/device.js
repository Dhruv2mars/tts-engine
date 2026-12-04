// gpucore/device: one WebGPU adapter + device + queue per worker, shared by every model adapter.
// Model-agnostic: feature/limit negotiation, buffer allocation with byte accounting, captured GPU errors.
export class Gpu {
  /** required: features the caller cannot run without (throws if missing); optional: taken when present;
   *  limits: limit names raised to the adapter's maximum. Throws a readable Error on any failure (caller falls back). */
  static async open({ required = [], optional = [], limits = [], powerPreference = 'high-performance' } = {}) {
    if (!globalThis.navigator?.gpu) throw new Error('WebGPU unavailable (navigator.gpu missing)');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference });
    if (!adapter) throw new Error('WebGPU: no adapter');
    if (adapter.info?.isFallbackAdapter) throw new Error('WebGPU: only a software fallback adapter');
    const missing = required.filter((f) => !adapter.features.has(f));
    if (missing.length) throw new Error('WebGPU adapter lacks ' + missing.join(', '));
    const requiredFeatures = [...required, ...optional.filter((f) => adapter.features.has(f))];
    const requiredLimits = {};
    for (const n of limits) requiredLimits[n] = adapter.limits[n];
    const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
    if (!device) throw new Error('WebGPU: requestDevice returned null');
    return new Gpu(adapter, device);
  }

  constructor(adapter, device) {
    this.adapter = adapter;
    this.device = device;
    this.queue = device.queue;
    this.bytes = 0; // live buffer bytes
    this.peakBytes = 0;
    this.buffers = 0;
    this.errors = [];
    this.lost = null;
    device.addEventListener('uncapturederror', (e) => { if (this.errors.length < 20) this.errors.push(String(e.error?.message ?? e).slice(0, 400)); });
    device.lost.then((info) => { this.lost = { reason: info.reason, message: info.message }; });
    this.sizes = new WeakMap();
  }

  has(feature) { return this.device.features.has(feature); }

  get info() {
    const i = this.adapter.info ?? {};
    return { vendor: i.vendor, architecture: i.architecture, description: i.description, features: [...this.device.features],
      subgroupSize: [i.subgroupMinSize, i.subgroupMaxSize] };
  }

  /** Buffer of at least `size` bytes (rounded to 16). `data` (ArrayBufferView) is copied in via mappedAtCreation. */
  buffer(size, usage, data = null, label = undefined) {
    size = Math.max(16, Math.ceil(size / 16) * 16);
    const b = this.device.createBuffer({ size, usage, mappedAtCreation: !!data, label });
    if (data) {
      new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      b.unmap();
    }
    this.sizes.set(b, size);
    this.bytes += size;
    this.buffers++;
    this.peakBytes = Math.max(this.peakBytes, this.bytes);
    return b;
  }

  free(b) {
    if (!b) return;
    const size = this.sizes.get(b);
    if (size !== undefined) { this.bytes -= size; this.buffers--; this.sizes.delete(b); }
    b.destroy();
  }

  stats() { return { bytes: this.bytes, peakBytes: this.peakBytes, buffers: this.buffers, errors: this.errors.slice(), lost: this.lost }; }
}

export const STORAGE = 0x80, COPY_SRC = 0x4, COPY_DST = 0x8, UNIFORM = 0x40, MAP_READ = 0x1; // GPUBufferUsage, usable without a GPU global
