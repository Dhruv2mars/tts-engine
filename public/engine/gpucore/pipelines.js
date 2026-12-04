// gpucore/pipelines: compute pipeline + bind group layout cache keyed by WGSL source. Model-agnostic.
// Binding kinds: 'ro' read-only storage, 'rw' storage, 'u' uniform, 'ud' uniform with dynamic offset.
export class Pipelines {
  constructor(gpu) {
    this.gpu = gpu;
    this.layouts = new Map();
    this.pipes = new Map();
    this.compileMs = 0; // summed wall time of the compile promises (they overlap, so this is an upper bound)
    this.created = 0;
  }

  layout(kinds) {
    const key = kinds.join(',');
    if (!this.layouts.has(key)) {
      const type = (k) => (k === 'rw' ? { type: 'storage' } : k === 'ro' ? { type: 'read-only-storage' } : k === 'u' ? { type: 'uniform' } : { type: 'uniform', hasDynamicOffset: true });
      this.layouts.set(key, this.gpu.device.createBindGroupLayout({ entries: kinds.map((k, i) => ({ binding: i, visibility: 4 /* COMPUTE */, buffer: type(k) })) }));
    }
    return this.layouts.get(key);
  }

  /** groups: array of binding-kind arrays, one per bind group, or 'auto'. Returns { pipeline, layouts } (cached). */
  compute(code, groups = 'auto', name = '') {
    const key = (groups === 'auto' ? 'auto' : groups.map((g) => g.join(',')).join('|')) + '\n' + code;
    if (this.pipes.has(key)) return this.pipes.get(key);
    const dev = this.gpu.device, t0 = performance.now();
    const layouts = groups === 'auto' ? null : groups.map((g) => this.layout(g));
    const module = dev.createShaderModule({ code, label: name });
    const entry = { pipeline: null, layouts, name, ready: null };
    entry.ready = dev.createComputePipelineAsync({ layout: layouts ? dev.createPipelineLayout({ bindGroupLayouts: layouts }) : 'auto', compute: { module, entryPoint: 'main' } })
      .then((p) => { entry.pipeline = p; this.compileMs += performance.now() - t0; return entry; },
        async (e) => { const info = await module.getCompilationInfo(); throw new Error(name + ': ' + e.message + ' ' + info.messages.map((m) => m.lineNum + ':' + m.message).join(' | ')); });
    this.created++;
    this.pipes.set(key, entry);
    return entry;
  }

  bindGroup(entry, index, buffers) {
    const layout = entry.layouts ? entry.layouts[index] : entry.pipeline.getBindGroupLayout(index);
    return this.gpu.device.createBindGroup({ layout, entries: buffers.map((b, i) => ({ binding: i, resource: b.buffer ? b : { buffer: b } })) });
  }
}
