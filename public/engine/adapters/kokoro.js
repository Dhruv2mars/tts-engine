// @ts-check
// Kokoro 82M on stock onnxruntime-web (WASM) with the eSpeak NG phonemizer (vendored, GPL-3.0).
import { initOrt, release } from './ort.js';
import { KokoroEngine } from '../kokoro.js';

/** @param {any} ctx */
export async function load(ctx) {
  const { ort, sessionOptions } = await initOrt(ctx);
  const e = new KokoroEngine();
  const espeak = new URL('vendor/espeak/', ctx.baseUrl).href;
  const name = (/** @type {string} */ p) => p.replace(/^kokoro\/(onnx\/)?/, '');
  await e.init({
    ort, loadBytes: (/** @type {string} */ p) => ctx.files.bytes(name(p)), sessionOptions, onProgress: ctx.onProgress,
    loadEspeak: async () => (await import(espeak + 'espeak-ng.js')).default({ locateFile: (/** @type {string} */ f) => espeak + f }),
  });
  return {
    sampleRate: e.sampleRate,
    /** @param {{ text: string, voice: string }} r */
    async speak({ text, voice }) { const r = await e.synth(text, { voice }); return { audio: r.audio, sampleRate: r.sampleRate, firstAudioMs: r.firstAudioMs }; },
    async unload() { await release(e.session); /** @type {any} */ (e).espeak = null; },
  };
}
