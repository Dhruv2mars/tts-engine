// @ts-check
// One model per worker. Loads the model's adapter (named by the registry), feeds it files from the local store, and
// runs one request at a time. Encoding (WAV / Ogg Opus / raw PCM) and hashing happen here, off the page's thread.
// Adapter contract (public/engine/adapters/<model>.js):
//   export async function load(ctx) -> { sampleRate, speak({ text, voice, seed }) -> { audio: Float32Array, sampleRate, firstAudioMs? },
//                                       memory?() -> { wasmHeapBytes? } (heaps in workers the adapter owns), unload?() }
//   ctx = { model, tier, options, files (TierFiles: bytes(path), chunks(path), size(path)), threads, baseUrl, crossOriginIsolated, onProgress(stage) }
import { wasmHeapBytes } from './wasm-mem.js';
import { gpuBytes } from './gpu-mem.js';
import { Store, TierFiles, sha256Hex } from '../host/store.js';
import { encodeWav, encodeOggOpus } from './audio.js';

/** @type {any} */ let model = null;
let busy = false;

/** @param {Float32Array} audio @param {number} sr @param {string} format */
async function encode(audio, sr, format) {
  if (format === 'wav') return { bytes: encodeWav(audio, sr), mimeType: 'audio/wav' };
  if (format === 'pcm') return { bytes: new Uint8Array(audio.buffer, audio.byteOffset, audio.byteLength).slice(), mimeType: `audio/pcm;encoding=float32le;rate=${sr};channels=1` };
  if (format === 'opus') {
    if (typeof AudioEncoder === 'undefined') throw new Error('Opus needs WebCodecs AudioEncoder, which this browser lacks; use wav or pcm');
    return { bytes: await encodeOggOpus(audio, sr), mimeType: 'audio/ogg; codecs=opus' };
  }
  throw new Error('unknown format ' + format);
}

self.onmessage = async ({ data }) => {
  /** @param {any} value @param {Transferable[]} [transfer] */
  const reply = (value, transfer = []) => self.postMessage({ id: data.id, value }, { transfer });
  try {
    if (data.op === 'load') {
      if (model) throw new Error('this worker already holds a model');
      const store = await Store.open({ prefer: data.storage });
      const files = new TierFiles(store, data.tier);
      if (data.verifyOnLoad) {
        const readInto = store.readInto.bind(store);
        store.readInto = async (sha, dest) => { await readInto(sha, dest); if ((await sha256Hex(dest)) !== sha) throw new Error('stored shard ' + sha.slice(0, 12) + ' is corrupt; reinstall the model'); return dest; };
      }
      const adapter = await import(data.adapterUrl);
      const t0 = performance.now();
      model = await adapter.load({
        model: data.model, tier: data.tier.tier, options: data.tier.options ?? {}, files, threads: data.threads, baseUrl: data.baseUrl,
        crossOriginIsolated: self.crossOriginIsolated, onProgress: (/** @type {string} */ stage) => self.postMessage({ type: 'progress', stage }),
      });
      reply({ sampleRate: model.sampleRate, loadMs: performance.now() - t0, readBytes: files.readBytes, gpuBytes: gpuBytes(), wasmHeapBytes: wasmHeapBytes() });
    } else if (data.op === 'speak') {
      if (!model) throw new Error('no model loaded');
      if (busy) throw new Error('worker busy');
      busy = true;
      try {
        const t0 = performance.now();
        const r = await model.speak({ text: data.text, voice: data.voice, seed: data.seed });
        const genMs = performance.now() - t0;
        const audio = /** @type {Float32Array} */ (r.audio), sr = r.sampleRate ?? model.sampleRate;
        if (!(audio instanceof Float32Array) || !audio.length) throw new Error('engine returned no audio');
        for (let i = 0; i < audio.length; i++) if (!Number.isFinite(audio[i])) throw new Error('engine returned non-finite audio');
        const te = performance.now();
        const { bytes, mimeType } = await encode(audio, sr, data.format);
        const sha256 = await sha256Hex(bytes);
        reply({ bytes, mimeType, sha256, sampleRate: sr, durationMs: (audio.length / sr) * 1000, samples: audio.length,
          firstAudioMs: r.firstAudioMs ?? genMs, genMs, encodeMs: performance.now() - te }, [bytes.buffer]);
      } finally { busy = false; }
    } else if (data.op === 'memory') {
      const own = model?.memory ? await model.memory() : {};
      reply({ gpuBytes: gpuBytes(), wasmHeapBytes: wasmHeapBytes() + (own.wasmHeapBytes ?? 0) });
    } else if (data.op === 'unload') {
      const m = model; model = null;
      await m?.unload?.();
      reply({ gpuBytes: gpuBytes(), wasmHeapBytes: wasmHeapBytes() });
    } else throw new Error('unknown op ' + data.op);
  } catch (e) {
    self.postMessage({ id: data.id, error: String(/** @type {any} */ (e)?.message ?? e), name: /** @type {any} */ (e)?.name });
  }
};
