// Copied unchanged (imports re-pointed) from the prototype's app/public/engine/pocket.js: Indus Pocket on the ORIGINAL
// graphs of the Hugging Face repo, for the stock tier. Owned by the host (adapters/), not part of the tuned engines.
// Indus Pocket TTS (Inaya) driver over the community ONNX export.
// Follows models/inaya/INFERENCE.md; deviations are flagged with NOTE.
import { SentencePieceBPE, readSafetensors, chunkText, hasDigits } from '../../text.js';
import { gaussianNoise, FLOW_NOISE } from '../../rng.js';

const SR = 24000, LAT = 32, DIM = 1024;

export class PocketEngine {
  id = 'indus-pocket';
  sampleRate = SR;
  voices = ['inaya'];

  async init({ ort, loadBytes, sessionOptions = {}, variant, mainSessionOptions, onProgress = () => {} }) {
    this.ort = ort; this.variant = ['fp32', 'int8w-raw'].includes(variant) ? variant : 'int8w-fold';
    // int8w-fold: 76 MB INT8-stored weights, folded to FP32 at session creation. Without this flag ORT rewrites
    // DQ->MatMul into MatMulNBits, which is fast natively but ~40x slower in WASM (measured).
    if (this.variant === 'int8w-fold') mainSessionOptions = { ...sessionOptions, extra: { session: { disable_quant_qdq: '1' } } };
    const files = ['text_conditioner.onnx', this.variant === 'fp32' ? 'flow_main_fp32_folded.onnx' : 'flow_main_weight_int8.onnx', 'flow_one_step.onnx', 'mimi_decoder.onnx'];
    const t0 = performance.now();
    const [bundle, tok, voice, ...graphs] = await Promise.all([
      loadBytes('inaya/bundle.json'), loadBytes('inaya/tokenizer.model'), loadBytes('inaya/inaya.safetensors'),
      ...files.map((f) => loadBytes('inaya/' + f)),
    ]);
    this.fetchMs = performance.now() - t0;
    this.bytes = [bundle, tok, voice, ...graphs].reduce((a, b) => a + b.byteLength, 0);
    this.bundle = JSON.parse(new TextDecoder().decode(bundle));
    this.tok = new SentencePieceBPE(tok);
    const st = readSafetensors(voice);
    this.voiceCaches = [0, 1, 2, 3, 4, 5].map((i) => st[`transformer.layers.${i}.self_attn/cache`]);
    const t1 = performance.now();
    onProgress('creating sessions');
    const mk = (b) => ort.InferenceSession.create(b, sessionOptions);
    // Sequential: parallel creation doubles transient memory in WASM.
    this.text = await mk(graphs[0]); this.main = await ort.InferenceSession.create(graphs[1], mainSessionOptions ?? sessionOptions);
    this.flow = await mk(graphs[2]); this.mimi = await mk(graphs[3]);
    this.sessionMs = performance.now() - t1;
  }

  prepare(text) {
    // Mirrors pocket_tts.prepare_text_prompt (native runtime) rather than the export author's raw path.
    let t = text.replace(/\s+/g, ' ').trim();
    if (!t) throw new Error('empty text');
    if (hasDigits(t)) throw new Error('digits are not normalised in this prototype: write numbers as words');
    const words = t.split(' ').length;
    t = t[0].toUpperCase() + t.slice(1);
    if (!/[.!?।,;:…]$/.test(t)) t += '.';
    if (this.tok.encode(t).length < 5) t = '        ' + t;
    return { text: t, framesAfterEos: (words <= 4 ? 3 : 1) + 2 };
  }

  async synth(text, { seed = 0, maxTokens = 80, reference = false, onFrame = () => {} } = {}) {
    const t0 = performance.now();
    const ort = this.ort, T = (d, s, type = 'float32') => new ort.Tensor(type, d, s);
    // NOTE: export author's app uses 32 tokens/chunk; native speak.py uses 80. Default follows native.
    const chunks = chunkText(text, (s) => this.tok.encode(s).length, maxTokens);
    const std = Math.sqrt(this.bundle.temperature ?? 0.3);
    const pcm = [], chunkFrames = []; let steps = 0, firstAudioMs = null;
    const prof = { text: 0, prefill: 0, main: 0, flow: 0, mimi: 0 };
    const timed = async (k, f) => { const t = performance.now(); const r = await f(); prof[k] += performance.now() - t; return r; };
    for (const [chunkIndex, raw] of chunks.entries()) {
      const { text: prepared, framesAfterEos } = reference ? { text: raw, framesAfterEos: 3 } : this.prepare(raw);
      const startFrame = pcm.length;
      const ids = this.tok.encode(prepared);
      const emb = (await timed('text', () => this.text.run({ tokens: T(BigInt64Array.from(ids, BigInt), [1, ids.length], 'int64') }))).embeddings;
      let feeds = { sequence: T(new Float32Array(0), [1, 0, LAT]), text_embeddings: emb };
      this.voiceCaches.forEach((c, i) => { feeds['cache_' + i] = T(c.data, c.shape); });
      let out = await timed('prefill', () => this.main.run(feeds));
      let caches = [0, 1, 2, 3, 4, 5].map((i) => out['present_' + i]);
      let states = this.bundle.mimi_state.map((s) => T(new Float32Array(s.shape.reduce((a, b) => a * b, 1)), s.shape));
      let seq = T(new Float32Array(LAT).fill(NaN), [1, 1, LAT]);
      const emptyText = T(new Float32Array(0), [1, 0, DIM]);
      const budget = reference ? Math.min(250, Math.max(75, 8 * ids.length + 50)) : Math.max(75, 8 * ids.length + 50);
      let eosAt = null, done = false;
      for (let step = 0; step < budget; step++, steps++) {
        feeds = { sequence: seq, text_embeddings: emptyText };
        caches.forEach((c, i) => { feeds['cache_' + i] = c; });
        out = await timed('main', () => this.main.run(feeds));
        caches = [0, 1, 2, 3, 4, 5].map((i) => out['present_' + i]);
        if (eosAt === null && out.eos_logit.data[0] > (this.bundle.eos_threshold ?? -4)) eosAt = step;
        if (eosAt !== null && step >= eosAt + framesAfterEos) { done = true; break; }
        const lat = (await timed('flow', () => this.flow.run({ conditioning: T(out.conditioning.data, [1, DIM]), noise: T(gaussianNoise(seed, chunkIndex, step, FLOW_NOISE, LAT, std), [1, LAT]) }))).latent;
        seq = T(lat.data, [1, 1, LAT]);
        const mf = { latent: seq };
        states.forEach((s, i) => { mf['state_' + i] = s; });
        const mo = await timed('mimi', () => this.mimi.run(mf));
        states = states.map((_, i) => mo['new_state_' + i]);
        const frame = new Float32Array(mo.pcm.data);
        for (const v of frame) if (!Number.isFinite(v)) throw new Error('non-finite audio');
        if (firstAudioMs === null) firstAudioMs = performance.now() - t0;
        pcm.push(frame); onFrame(frame);
      }
      chunkFrames.push(pcm.length - startFrame);
      if (!done) throw new Error(`chunk hit ${budget}-frame budget before EOS (refusing truncated audio)`);
    }
    const n = pcm.reduce((a, f) => a + f.length, 0), audio = new Float32Array(n);
    let o = 0; for (const f of pcm) { audio.set(f, o); o += f.length; }
    return { audio, sampleRate: SR, firstAudioMs, genMs: performance.now() - t0, steps, chunks: chunks.length, chunkFrames, prof };
  }
}
