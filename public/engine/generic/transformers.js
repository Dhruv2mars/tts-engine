// @ts-check
// Generic adapter: any repo planGeneric() accepts, run by Transformers.js (vendored, self-contained build) on its own
// onnxruntime-web WASM backend (stock tier). Every file Transformers.js asks for is served from the local store the host
// filled at install: env.fetch is replaced, so the pipeline never touches the network for planned files and never
// keeps a second copy in Cache Storage. A file outside the plan that exists in the repo is fetched from Hugging Face
// and reported (extraFetchBytes); one that does not exist gets a 404 at once.
import { randomNodes, withSeed } from './onnx-seed.js';
const HF = 'https://huggingface.co/';

/** @param {any} ctx */
export async function load(ctx) {
  const vendor = new URL('vendor/transformers/', ctx.baseUrl).href;
  const T = await import(vendor + 'transformers.min.js');
  const { env, pipeline, AutoModel, Tensor, random } = T;
  const o = ctx.options;
  let extraFetchBytes = 0;
  /** graphs that sample noise inside the graph (VITS): re-created per request with the request's seed baked in */
  /** @type {{ path: string, session: string, seed: number, fresh: boolean } | null} */ let seeded = null;
  /** repo-relative path of each repo a model reads -> local file path in ctx.files */
  const repos = new Map([[o.repo, { prefix: '', paths: new Set(o.paths) }]]);
  if (o.extra?.vocoder) repos.set(o.extra.vocoder.repo, { prefix: o.extra.vocoder.repo + '/', paths: new Set(o.extra.vocoder.paths) });

  /** @param {string} path */
  const stream = (path) => {
    const it = ctx.files.chunks(path);
    return new Response(new ReadableStream({
      async pull(c) { const { value, done } = await it.next(); if (done) c.close(); else c.enqueue(value.data.slice()); },
      cancel() { it.return?.(); },
    }), { status: 200, headers: { 'content-length': String(ctx.files.size(path)), 'content-type': 'application/octet-stream' } });
  };
  env.fetch = async (/** @type {any} */ input, /** @type {any} */ init) => {
    const url = String(input?.url ?? input);
    if (url.startsWith(HF)) {
      const m = /^https:\/\/huggingface\.co\/(?:(datasets)\/)?([^/]+\/[^/]+)\/resolve\/[^/]+\/(.+)$/.exec(url.split('?')[0]);
      if (m) {
        const [, ds, repo, enc] = m, path = decodeURIComponent(enc);
        if (ds) { const local = 'datasets/' + repo + '/' + path; if (ctx.files.has(local)) return stream(local); }
        const r = repos.get(repo);
        if (r) {
          if (!r.prefix && o.arch === 'vits' && path.endsWith('.onnx') && ctx.files.has(path)) { // whole graph needed to seed it
            const b = await ctx.files.bytes(path);
            if (randomNodes(b)) { seeded = { path, session: 'model', seed: 0, fresh: true }; return new Response(withSeed(b, 0)); }
            return new Response(b);
          }
          if (ctx.files.has(r.prefix + path)) return stream(r.prefix + path);
          if (!r.paths.has(path)) return new Response('not in repo', { status: 404 });
        }
      }
    }
    const res = await fetch(url, { ...init, credentials: 'omit', referrerPolicy: 'no-referrer' }); // outside the plan: count it
    extraFetchBytes += Number(res.headers.get('content-length') ?? 0);
    return res;
  };
  env.allowLocalModels = false;
  env.allowRemoteModels = true;
  env.useBrowserCache = false;
  env.useFSCache = false;
  env.useWasmCache = false;
  const wasm = env.backends.onnx.wasm;
  wasm.wasmPaths = { mjs: vendor + 'ort-wasm-simd-threaded.mjs', wasm: vendor + 'ort-wasm-simd-threaded.wasm' };
  wasm.numThreads = ctx.crossOriginIsolated ? ctx.threads : 1;
  wasm.proxy = false;
  const opts = { revision: o.revision, dtype: o.dtype, device: 'wasm', session_options: { graphOptimizationLevel: 'all' } };
  ctx.onProgress('creating ONNX Runtime sessions (Transformers.js)');
  const tts = await pipeline('text-to-speech', o.repo, opts);
  let vocoder = null;
  if (o.extra?.vocoder) { vocoder = await AutoModel.from_pretrained(o.extra.vocoder.repo, { ...opts, revision: o.extra.vocoder.revision }); tts.vocoder = vocoder; }
  /** @type {Map<string, Float32Array>} */ const embeddings = new Map();
  /** @param {string} path */
  const embedding = async (path) => {
    if (!embeddings.has(path)) { const b = await ctx.files.bytes(path); embeddings.set(path, new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4)); }
    return embeddings.get(path);
  };
  const sampleRate = tts.model.config.sampling_rate ?? vocoder?.config?.sampling_rate ?? 16000;
  return {
    sampleRate,
    get extraFetchBytes() { return extraFetchBytes; },
    /** @param {{ text: string, voice: string, seed: number }} r */
    async speak({ text, voice, seed }) {
      random.seed(seed); // Transformers.js draws its noise (supertonic latents) from this seedable MT19937
      if (seeded && (!seeded.fresh || seeded.seed !== seed)) { // in-graph noise: a fresh session seeded for this request
        const old = tts.model.sessions[seeded.session], Session = old.constructor;
        const bytes = withSeed(await ctx.files.bytes(seeded.path), seed);
        await old.release(); // free the old heap first: lower peak
        const s = await Session.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all', logSeverityLevel: 3 });
        s.config = old.config;
        tts.model.sessions[seeded.session] = s;
        seeded.seed = seed;
      }
      if (seeded) seeded.fresh = false;
      /** @type {any} */ const call = {};
      if (o.arch === 'speecht5') call.speaker_embeddings = await embedding(o.extra.embeddings);
      if (o.arch === 'supertonic') call.speaker_embeddings = await embedding('voices/' + voice + '.bin');
      const t0 = performance.now();
      if (o.arch === 'speecht5') {
        // Transformers.js 4.3.2's text-to-audio pipeline treats the task as text-only, loads no processor and so routes
        // SpeechT5 to the waveform path (wrong graph inputs). Run the spectrogram path it would have taken.
        const { input_ids } = tts.tokenizer(text, { padding: true, truncation: true });
        const emb = call.speaker_embeddings;
        const { waveform } = await tts.model.generate_speech(input_ids, new Tensor('float32', emb, [1, emb.length]), { vocoder });
        return { audio: /** @type {Float32Array} */ (waveform.data), sampleRate, firstAudioMs: performance.now() - t0 };
      }
      const out = await tts(text, call);
      return { audio: out.audio, sampleRate: out.sampling_rate ?? sampleRate, firstAudioMs: performance.now() - t0 };
    },
    async unload() { await tts.dispose?.(); await vocoder?.dispose?.(); embeddings.clear(); },
  };
}
