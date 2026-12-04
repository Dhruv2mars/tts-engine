// Supertonic 3 driver (ported from supertone-inc/supertonic nodejs/helper.js, MIT). No phonemizer or tokenizer:
// text is mapped codepoint -> id and wrapped in a language tag. Voices are shared across all 31 languages.
import { gaussian } from './text.js';

export class SupertonicEngine {
  id = 'supertonic';
  voices = ['F1', 'F2', 'M1', 'M2'];

  async init({ ort, loadBytes, sessionOptions = {}, variant, onProgress = () => {} }) {
    this.ort = ort; this.loadBytes = loadBytes; this.variant = variant ?? 'fp32'; this.styles = new Map();
    const names = ['duration_predictor', 'text_encoder', 'vector_estimator', 'vocoder'];
    const t0 = performance.now();
    const [cfg, idx] = await Promise.all([loadBytes('supertonic/onnx/tts.json'), loadBytes('supertonic/onnx/unicode_indexer.json')]);
    this.fetchMs = performance.now() - t0;
    this.bytes = cfg.byteLength + idx.byteLength;
    const dec = new TextDecoder();
    this.cfg = JSON.parse(dec.decode(cfg)); this.indexer = JSON.parse(dec.decode(idx));
    this.sampleRate = this.cfg.ae.sample_rate;
    onProgress('creating sessions');
    this.sessionMs = 0;
    // One graph in memory at a time: read it, hand it to ONNX Runtime (which copies it into its heap), release it.
    const sessions = [];
    for (const n of names) {
      const tf = performance.now(), b = await loadBytes(`supertonic/onnx/${n}.onnx`);
      const ts = performance.now(); this.fetchMs += ts - tf; this.bytes += b.byteLength;
      try { sessions.push(await ort.InferenceSession.create(b, sessionOptions)); } finally { try { b.buffer.transfer?.(0); } catch { /* shared */ } }
      this.sessionMs += performance.now() - ts;
    }
    [this.dp, this.enc, this.vec, this.voc] = sessions;
  }

  async style(name) {
    if (!this.styles.has(name)) {
      const j = JSON.parse(new TextDecoder().decode(await this.loadBytes(`supertonic/voice_styles/${name}.json`)));
      const T = (s) => new this.ort.Tensor('float32', Float32Array.from(s.data.flat(Infinity)), s.dims);
      this.styles.set(name, { ttl: T(j.style_ttl), dp: T(j.style_dp) });
    }
    return this.styles.get(name);
  }

  prep(text, lang) {
    let t = text.normalize('NFKD').replace(/[–‑—]/g, '-').replace(/[_\[\]|/#→←]/g, ' ').replace(/[“”]/g, '"').replace(/[‘’´`]/g, "'")
      .replace(/।/g, '.').replace(/ ([,.!?;:'])/g, '$1').replace(/\s+/g, ' ').trim();
    if (!/[.!?;:,'")\]}…]$/.test(t)) t += '.';
    return `<${lang}>${t}</${lang}>`;
  }

  async synth(text, { voice = 'F1', lang, steps = 5, speed = 1.05, seed = 0, onFrame = () => {} } = {}) {
    const ort = this.ort, t0 = performance.now(), st = await this.style(voice);
    lang ??= /[ऀ-ॿ]/.test(text) ? 'hi' : 'en';
    const sentences = text.replace(/\s+/g, ' ').trim().match(/[^.!?।]+[.!?।]*\s*/g) || [text];
    const rnd = gaussian(seed), pcm = []; let firstAudioMs = null;
    const { base_chunk_size: base } = this.cfg.ae, ccf = this.cfg.ttl.chunk_compress_factor, ldim = this.cfg.ttl.latent_dim * ccf;
    for (const s of sentences) {
      const p = this.prep(s, lang), ids = Array.from(p).map((c) => { const v = this.indexer[c.codePointAt(0)]; return v == null || v < 0 ? 0 : v; });
      const n = ids.length;
      const textIds = new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, n]);
      const textMask = new ort.Tensor('float32', new Float32Array(n).fill(1), [1, 1, n]);
      const dur = (await this.dp.run({ text_ids: textIds, style_dp: st.dp, text_mask: textMask })).duration.data[0] / speed;
      const textEmb = (await this.enc.run({ text_ids: textIds, style_ttl: st.ttl, text_mask: textMask })).text_emb;
      const chunk = base * ccf, len = Math.floor((Math.floor(dur * this.sampleRate) + chunk - 1) / chunk);
      let latent = new Float32Array(ldim * len); for (let i = 0; i < latent.length; i++) latent[i] = rnd();
      const latentMask = new ort.Tensor('float32', new Float32Array(len).fill(1), [1, 1, len]);
      for (let step = 0; step < steps; step++) {
        const r = await this.vec.run({
          noisy_latent: new ort.Tensor('float32', latent, [1, ldim, len]), text_emb: textEmb, style_ttl: st.ttl, text_mask: textMask, latent_mask: latentMask,
          total_step: new ort.Tensor('float32', Float32Array.of(steps), [1]), current_step: new ort.Tensor('float32', Float32Array.of(step), [1]),
        });
        latent = new Float32Array(r.denoised_latent.data);
      }
      const wav = new Float32Array((await this.voc.run({ latent: new ort.Tensor('float32', latent, [1, ldim, len]) })).wav_tts.data).subarray(0, Math.floor(dur * this.sampleRate));
      if (firstAudioMs === null) firstAudioMs = performance.now() - t0;
      if (pcm.length) pcm.push(new Float32Array(Math.floor(0.25 * this.sampleRate)));
      pcm.push(wav); onFrame(wav);
    }
    const total = pcm.reduce((a, f) => a + f.length, 0), audio = new Float32Array(total);
    let o = 0; for (const f of pcm) { audio.set(f, o); o += f.length; }
    for (const x of audio) if (!Number.isFinite(x)) throw new Error('non-finite audio');
    return { audio, sampleRate: this.sampleRate, firstAudioMs, genMs: performance.now() - t0, chunks: sentences.length };
  }
}
