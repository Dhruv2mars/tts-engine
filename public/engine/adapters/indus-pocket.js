// @ts-check
// Indus Pocket adapter. gpu tier: our WebGPU engine (pocket-gpu.js), weights streamed shard by shard into GPU buffers,
// reading the pack's derived files plus the original bundle.json, tokenizer.model and inaya.safetensors from the Hugging
// Face repo. stock tier: the Hugging Face repo's own four graphs on unmodified onnxruntime-web (lib/pocket-v1.js, the
// prototype's reference driver).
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
      async unload() { e.dispose(); },
    };
  }
  if (ctx.tier !== 'stock') throw new Error('indus-pocket has no tier ' + ctx.tier);
  const { PocketEngine } = await import('./lib/pocket-v1.js');
  const { ort, sessionOptions } = await initOrt(ctx);
  const e = new PocketEngine();
  await e.init({ ort, loadBytes: (/** @type {string} */ p) => ctx.files.bytes(p.split('/').pop() ?? p), sessionOptions, onProgress: ctx.onProgress });
  return {
    sampleRate: e.sampleRate,
    /** @param {{ text: string, seed: number }} r */
    async speak({ text, seed }) { const r = await e.synth(text, { seed }); return { audio: r.audio, sampleRate: r.sampleRate, firstAudioMs: r.firstAudioMs }; },
    async unload() { await release(e.text, e.main, e.flow, e.mimi); },
  };
}
