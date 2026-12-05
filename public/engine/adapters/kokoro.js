// @ts-check
// Kokoro 82M on stock onnxruntime-web (WASM) with the eSpeak NG phonemizer. eSpeak NG (GPL-3.0) is upstream's own
// Emscripten worker, built by tools/espeak/build.sh and served unmodified from vendor/espeak/ with its source; it runs in
// its own Worker and this adapter only talks to it by messages (engine/espeak.js).
// Files are the Hugging Face repo's own paths (onnx/model_quantized.onnx, tokenizer.json, voices/<id>.bin).
import { initOrt, release } from './ort.js';
import { KokoroEngine } from '../kokoro.js';
import { startEspeak, ESPEAK_HEAP_BYTES } from '../espeak.js';

export const LANGUAGES = ['en-US', 'hi'];

/** BCP 47 tag -> the kokoro.js G2P mode that phonemises all of the text in that eSpeak NG voice. @param {string} language */
export function g2pMode(language) {
  const [lang, region] = language.toLowerCase().split('-');
  if (lang === 'hi') return 'espeak-hi';
  if (lang === 'en' && (!region || region === 'us')) return 'espeak-en';
  throw Object.assign(new Error('Kokoro speaks ' + LANGUAGES.join(' and ') + ', not "' + language + '"'), { code: 'invalid_input', valid: LANGUAGES });
}

/** @param {any} ctx */
export async function load(ctx) {
  const { ort, sessionOptions } = await initOrt(ctx);
  const e = new KokoroEngine();
  const name = (/** @type {string} */ p) => p.replace(/^kokoro\//, '');
  const espeak = startEspeak(new URL('vendor/espeak/espeakng.worker.js', ctx.baseUrl)); // starts while the model loads
  espeak.catch(() => {}); // awaited (and reported) by init
  try {
    await e.init({ ort, loadBytes: (/** @type {string} */ p) => ctx.files.bytes(name(p)), sessionOptions, onProgress: ctx.onProgress, phonemizer: espeak });
  } catch (err) { (await espeak.catch(() => null))?.terminate(); await release(/** @type {any} */ (e).session); throw err; }
  return {
    sampleRate: e.sampleRate,
    /** @param {{ text: string, voice: string, language?: string }} r language: "en-US" or "hi" (the host passes one of
     *  the recipe's languages) puts the whole text through that eSpeak NG voice; without it, script runs pick it
     *  (Devanagari as hi, Latin as en-US), which is how Hinglish works. */
    async speak({ text, voice, language }) {
      const r = await e.synth(text, { voice, g2p: language === undefined ? 'runs' : g2pMode(language) });
      return { audio: r.audio, sampleRate: r.sampleRate, firstAudioMs: r.firstAudioMs };
    },
    /** The eSpeak NG worker's heap (its own worker, so the host's WASM tracker does not see it). */
    async memory() { return { wasmHeapBytes: ESPEAK_HEAP_BYTES }; },
    async unload() { await release(e.session); /** @type {any} */ (e).phonemizer?.terminate(); /** @type {any} */ (e).phonemizer = null; },
  };
}
