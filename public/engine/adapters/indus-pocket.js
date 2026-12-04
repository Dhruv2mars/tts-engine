// @ts-check
// Indus Pocket adapter. gpu tier: our WebGPU engine (pocket-gpu.js), weights streamed shard by shard into GPU buffers.
// wasm tier: batched ONNX graphs on WASM threads (pocket2.js) with decoder workers.
import { initOrt, release } from './ort.js';

/** @param {any} ctx */
export async function load(ctx) {
  if (ctx.tier === 'gpu') {
    const { PocketGpuEngine } = await import('../pocket-gpu.js');
    const e = new PocketGpuEngine();
    try { await e.init({ source: ctx.files, opts: { ...ctx.options }, onProgress: ctx.onProgress }); }
    catch (err) { e.gpu?.device.destroy(); throw err; }
    return {
      sampleRate: e.sampleRate,
      /** @param {{ text: string, seed: number }} r */
      async speak({ text, seed }) { const r = await e.synth(text, { seed }); return { audio: r.audio, sampleRate: r.sampleRate, firstAudioMs: r.firstAudioMs }; },
      async unload() { e.gpu?.device.destroy(); /** @type {any} */ (e).lut = null; },
    };
  }
  if (ctx.tier !== 'wasm') throw new Error('indus-pocket has no tier ' + ctx.tier);
  const { PocketV2Engine } = await import('../pocket2.js');
  const { ort, ortUrl, wasmPaths, wasmBinary, sessionOptions } = await initOrt(ctx, { binary: true });
  const e = new PocketV2Engine();
  const name = (/** @type {string} */ p) => p.split('/').pop() ?? p; // engine paths (inaya/x, inaya-v2/x) -> tier file names
  await e.init({ ort, loadBytes: (/** @type {string} */ p) => ctx.files.bytes(name(p)), sessionOptions, opts: { ...ctx.options }, ortUrl, wasmBinary, wasmPaths, onProgress: ctx.onProgress });
  return {
    sampleRate: e.sampleRate,
    /** @param {{ text: string, seed: number }} r */
    async speak({ text, seed }) { const r = await e.synth(text, { seed }); return { audio: r.audio, sampleRate: r.sampleRate, firstAudioMs: r.firstAudioMs }; },
    async memory() { return { wasmHeapBytes: await e.decoder.memory() }; },
    async unload() { e.decoder.terminate(); await release(e.text, e.main, e.flow); },
  };
}
