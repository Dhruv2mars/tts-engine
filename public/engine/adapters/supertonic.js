// @ts-check
// Supertonic 3 on stock onnxruntime-web (WASM).
import { initOrt, release } from './ort.js';
import { SupertonicEngine } from '../supertonic.js';

/** @param {any} ctx */
export async function load(ctx) {
  const { ort, sessionOptions } = await initOrt(ctx);
  const e = new SupertonicEngine();
  const name = (/** @type {string} */ p) => p.replace(/^supertonic\//, '');
  await e.init({ ort, loadBytes: (/** @type {string} */ p) => ctx.files.bytes(name(p)), sessionOptions, onProgress: ctx.onProgress });
  return {
    sampleRate: e.sampleRate,
    /** @param {{ text: string, voice: string, seed: number, language?: string }} r language: the Supertonic language tag
     *  (one of the 31 BCP 47 codes in the recipe); without it the engine picks hi for Devanagari text, else en. */
    async speak({ text, voice, seed, language }) { const r = await e.synth(text, { voice, seed, ...(language ? { lang: language.split('-')[0].toLowerCase() } : {}) }); return { audio: r.audio, sampleRate: r.sampleRate, firstAudioMs: r.firstAudioMs }; },
    async unload() { await release(e.dp, e.enc, e.vec, e.voc); },
  };
}
