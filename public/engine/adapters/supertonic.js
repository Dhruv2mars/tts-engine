// @ts-check
// Supertonic 3 on stock onnxruntime-web (WASM).
import { initOrt, release } from './ort.js';
import { SupertonicEngine } from '../supertonic.js';

/** @param {any} ctx */
export async function load(ctx) {
  const { ort, sessionOptions } = await initOrt(ctx);
  const e = new SupertonicEngine();
  const name = (/** @type {string} */ p) => p.replace(/^supertonic\/(onnx\/)?/, '');
  await e.init({ ort, loadBytes: (/** @type {string} */ p) => ctx.files.bytes(name(p)), sessionOptions, onProgress: ctx.onProgress });
  return {
    sampleRate: e.sampleRate,
    /** @param {{ text: string, voice: string, seed: number }} r */
    async speak({ text, voice, seed }) { const r = await e.synth(text, { voice, seed }); return { audio: r.audio, sampleRate: r.sampleRate, firstAudioMs: r.firstAudioMs }; },
    async unload() { await release(e.dp, e.enc, e.vec, e.voc); },
  };
}
