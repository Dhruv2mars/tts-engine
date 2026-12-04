// @ts-check
// GPU allocation accounting for this worker: wraps GPUDevice.createBuffer / GPUBuffer.destroy / GPUDevice.destroy, so it
// counts every buffer any engine creates (weights, state, scratch, staging), not just the ones an engine reports itself.
// A destroyed or lost device returns all its buffers. gpuBytes() = bytes of live buffers on live devices.
/** @type {Map<any, number>} */ const perDevice = new Map();
/** @type {WeakMap<any, number>} */ const sizes = new WeakMap();
/** @type {WeakMap<any, any>} */ const owner = new WeakMap();
const G = /** @type {any} */ (globalThis);
if (G.GPUDevice && G.GPUBuffer && !G.GPUDevice.prototype.__ttsTracked) {
  const D = G.GPUDevice.prototype, B = G.GPUBuffer.prototype;
  D.__ttsTracked = true;
  const createBuffer = D.createBuffer, destroyBuffer = B.destroy, destroyDevice = D.destroy;
  D.createBuffer = function (/** @type {any} */ desc) {
    const b = createBuffer.call(this, desc);
    if (!perDevice.has(this)) { perDevice.set(this, 0); this.lost?.then(() => perDevice.delete(this)); }
    sizes.set(b, desc.size); owner.set(b, this);
    perDevice.set(this, (perDevice.get(this) ?? 0) + desc.size);
    return b;
  };
  B.destroy = function () {
    const s = sizes.get(this), d = owner.get(this);
    if (s !== undefined) { sizes.delete(this); if (perDevice.has(d)) perDevice.set(d, (perDevice.get(d) ?? 0) - s); }
    return destroyBuffer.call(this);
  };
  D.destroy = function () { perDevice.delete(this); return destroyDevice.call(this); };
}

export function gpuBytes() { let n = 0; for (const v of perDevice.values()) n += v; return n; }
