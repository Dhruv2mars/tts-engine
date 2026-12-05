// Engine worker for the footprint lab. Files live in OPFS (installed once); the GPU engine streams them shard by shard
// into GPU buffers through a sync access handle and a reused chunk buffer, so no whole file is ever on the host.
import { wasmHeapBytes } from '/engine/wasm-mem.js'; // first: tracks every WebAssembly.Memory this worker creates
const MODELS = {
  gpu: { files: ['SHA256SUMS', 'loop.json', 'loop.bin', 'text-lut.bin', 'mimi.json', 'mimi.bin', 'tokenizer.model', 'inaya.safetensors', 'bundle.json'].map((f) => 'inaya-gpu/' + f) },
  wasm: { files: ['inaya/bundle.json', 'inaya/tokenizer.model', 'inaya/inaya.safetensors', 'inaya-v2/mimi_decoder.onnx', 'inaya-v2/text_conditioner.onnx', 'inaya-v2/flow_main_weight_int8.onnx', 'inaya-v2/flow_one_step.onnx'] },
};
let engine = null, cfg = null;
const key = (p) => p.replace(/\//g, '__');
async function root() { return (await navigator.storage.getDirectory()).getDirectoryHandle('fp', { create: true }); }

async function install(c) {
  const dir = await root(), t0 = performance.now();
  let bytes = 0;
  for (const p of MODELS[c.tier].files) {
    self.postMessage({ log: 'install ' + p });
    const res = await fetch('/models/' + p);
    if (!res.ok) throw new Error('fetch ' + p + ': ' + res.status);
    const h = await (await dir.getFileHandle(key(p), { create: true })).createSyncAccessHandle();
    h.truncate(0);
    let at = 0;
    for await (const part of res.body) { h.write(part, { at }); at += part.byteLength; }
    h.flush(); h.close(); bytes += at;
  }
  return { bytes, ms: performance.now() - t0 };
}

/** OPFS-backed source: bytes(name), size(name), chunks(name) yielding a reused buffer (consumed before the next pull). */
async function opfsSource(prefix, chunkBytes) {
  const dir = await root(), handles = new Map();
  const h = async (n) => { if (!handles.has(n)) handles.set(n, await (await dir.getFileHandle(key(prefix + n))).createSyncAccessHandle()); return handles.get(n); };
  const sizes = new Map();
  for (const n of MODELS[cfg.tier].files) if (n.startsWith(prefix)) { const s = await h(n.slice(prefix.length)); sizes.set(n.slice(prefix.length), s.getSize()); }
  const buf = new Uint8Array(chunkBytes), kept = new Set();
  return {
    size: (n) => sizes.get(n),
    async bytes(n) { const s = await h(n), out = new Uint8Array(s.getSize()); s.read(out, { at: 0 }); return out; },
    async *chunks(n) { const s = await h(n), size = s.getSize(); for (let at = 0; at < size; at += chunkBytes) { const k = s.read(buf.subarray(0, Math.min(chunkBytes, size - at)), { at }); yield { offset: at, data: buf.subarray(0, k) }; } },
    close() { for (const [n, s] of handles) if (!kept.has(n)) s.close(); handles.clear(); },
    /** Row reader that outlives the source: read(offset, dest Float32Array) straight from OPFS. */
    async rows(n) {
      const s = await h(n); kept.add(n);
      return { read(at, dest) { s.read(new Uint8Array(dest.buffer, dest.byteOffset, dest.byteLength), { at }); }, close() { s.close(); } };
    },
  };
}

async function init(c) {
  cfg = c;
  const t0 = performance.now(), o = c.engineOpts ?? {};
  if (c.tier === 'gpu') {
    const { PocketGpuEngine } = await import('/engine/pocket-gpu.js');
    const src = await opfsSource('inaya-gpu/', c.policy?.chunk ?? (1 << 20));
    engine = new PocketGpuEngine();
    try { await engine.init({ source: src, opts: o }); } finally { src.close(); }
    return { engine: engine.id, tier: 'gpu', initMs: performance.now() - t0, cold: engine.cold, gpuBytes: engine.gpu.bytes };
  }
  const ort = await import('/ort/ort.wasm.min.mjs');
  ort.env.wasm.wasmPaths = '/ort/';
  const res = await fetch('/ort/ort-wasm-simd-threaded.wasm');
  const wasmBinary = new Uint8Array(await res.arrayBuffer());
  ort.env.wasm.wasmBinary = wasmBinary;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? (o.lmThreads ?? c.threads ?? 4) : 1;
  ort.env.wasm.proxy = false;
  const src = await opfsSource('', 1 << 20);
  const { PocketV2Engine } = await import('/engine/pocket2.js');
  engine = new PocketV2Engine();
  try {
    await engine.init({ ort, loadBytes: (p) => src.bytes(p), sessionOptions: { executionProviders: ['wasm'], graphOptimizationLevel: 'all', ...(c.sessionOptions ?? {}) },
      opts: o, ortUrl: '/ort/ort.wasm.min.mjs', wasmBinary, wasmPaths: '/ort/' });
  } finally { src.close(); }
  return { engine: engine.id, tier: 'wasm', initMs: performance.now() - t0 };
}

async function synth(o) {
  const r = await engine.synth(o.text, { ...(cfg.engineOpts ?? {}), seed: o.seed, teacher: o.teacher, recordTrace: !!o.teacher });
  const a = r.audio;
  const sha = [...new Uint8Array(await crypto.subtle.digest('SHA-256', a.buffer.slice(a.byteOffset, a.byteOffset + a.byteLength)))].map((b) => b.toString(16).padStart(2, '0')).join('');
  return { wallMs: r.wallMs, firstAudioMs: r.firstAudioMs, samples: a.length, sampleRate: r.sampleRate, audioMs: a.length * 1000 / r.sampleRate, pcmSha256: sha,
    gpuBytes: r.prof?.gpuBytes ?? null, gpuPeakBytes: r.prof?.gpuPeakBytes ?? null, chunkFrames: r.chunkFrames, kvRetries: r.prof?.kvRetries ?? 0,
    ...(o.keep ? { audio: a } : {}), ...(r.trace && o.teacher ? { trace: r.trace } : {}) };
}

function dispose() {
  try { engine?.decoder?.terminate?.(); } catch {}
  try { engine?.dispose ? engine.dispose() : engine?.gpu?.device.destroy(); } catch {}
  engine = null;
}

self.onmessage = async ({ data }) => {
  try {
    let value;
    if (data.op === 'install') value = await install(data.cfg);
    else if (data.op === 'init') value = await init(data.cfg);
    else if (data.op === 'synth') value = await synth(data);
    else if (data.op === 'resources') value = { gpuBytes: engine?.gpu?.bytes ?? 0, gpuPeakBytes: engine?.gpu?.peakBytes ?? 0, wasmDecoderHeap: engine?.decoder ? await engine.decoder.memory() : 0, wasmLmHeap: wasmHeapBytes() };
    else if (data.op === 'dispose') { dispose(); return; }
    else if (data.op === 'probeDevice') { const { Gpu } = await import('/engine/gpucore/device.js'); self.__probeGpu = await Gpu.open({ required: ['subgroups'] }); value = { ok: true }; }
    else if (data.op === 'probeDrop') { self.__probeGpu?.device.destroy(); self.__probeGpu = null; value = { ok: true }; }
    self.postMessage({ id: data.id, value }, value?.audio ? [value.audio.buffer] : []);
  } catch (e) { self.postMessage({ id: data.id, error: String(e?.stack ?? e).slice(0, 1500) }); }
};
