// @ts-check
// Client for eSpeak NG's own Emscripten worker (vendor/espeak/espeakng.worker.js), built by tools/espeak/build.sh from
// the upstream release with upstream's emscripten/ port, unmodified. eSpeak NG is GPL-3.0-or-later: it runs as a
// separate program in its own Worker, and this module only exchanges messages with it using upstream's protocol
// (emscripten/post.js): { method, args, callback } -> { callback, done, result: [value] }. Text goes in, phonemes come
// out; nothing here is linked with it.

/** The worker's WASM heap: fixed size, no growth (build.sh INITIAL_MEMORY). Its own MEMFS data copy lives in its JS heap. */
export const ESPEAK_HEAP_BYTES = 8 * 1024 * 1024;

/**
 * Splits the worker's IPA trace into words of phoneme tokens: words are separated by whitespace (a clause ends with a
 * newline), phonemes by '_' (tools/espeak/patches/0001); empty phoneme names give '__' and are dropped. Language-switch
 * markers such as "(en)" are dropped.
 * @param {string} ipa @returns {string[][]}
 */
export function parseIpa(ipa) {
  return ipa.trim().replace(/\([a-z-]+\)_?/g, '').split(/\s+/).filter(Boolean).map((w) => w.split('_').filter(Boolean));
}

/**
 * Starts the worker and resolves once eSpeak NG has initialised (upstream posts 'ready').
 * @param {string | URL} workerUrl URL of espeakng.worker.js
 */
export async function startEspeak(workerUrl) {
  const worker = new Worker(workerUrl, { name: 'espeak-ng' });
  /** @type {Map<number, { resolve: (v: any) => void, reject: (e: Error) => void }>} */
  const pending = new Map();
  /** @type {Error | null} */ let dead = null;
  let next = 1;
  const fail = (/** @type {Error} */ err) => { dead ??= err; for (const p of pending.values()) p.reject(err); pending.clear(); };
  try {
    await new Promise((resolve, reject) => {
      worker.onmessage = ({ data }) => { if (data === 'ready') resolve(undefined); };
      worker.onerror = (e) => { e.preventDefault(); reject(new Error('eSpeak NG worker failed to start: ' + (e.message || 'load error'))); };
    });
  } catch (e) { worker.terminate(); throw e; }
  worker.onmessage = ({ data }) => {
    const p = pending.get(data?.callback);
    if (p) { pending.delete(data.callback); p.resolve(data.result?.[0]); }
  };
  worker.onerror = (e) => { e.preventDefault(); fail(new Error('eSpeak NG worker: ' + (e.message || 'error'))); };
  /** @param {string} method @param {any[]} args */
  const call = (method, ...args) => new Promise((resolve, reject) => {
    if (dead) return reject(dead);
    const id = next++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ method, args, callback: id });
  });
  return {
    /** Phonemes of text in a voice (e.g. 'gmw/en-US', 'inc/hi'), as words of IPA tokens.
     *  @param {string} text @param {string} voice @returns {Promise<string[][]>} */
    async words(text, voice) {
      const v = await call('set_voice', voice);
      if (v !== 0) throw new Error('eSpeak NG: no voice ' + voice + ' (error ' + v + ')');
      const r = await call('synthesize_ipa', text);
      if (!r || r.code !== 0) throw new Error('eSpeak NG synthesize_ipa failed (code ' + r?.code + ')');
      return parseIpa(r.ipa);
    },
    terminate() { worker.terminate(); fail(new Error('eSpeak NG worker terminated')); },
  };
}
