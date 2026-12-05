// Kokoro-82M v1.0 ONNX driver with an eSpeak NG front-end. eSpeak NG runs as its own program in its own Worker
// (engine/espeak.js); this driver only sends it text and gets phonemes back.
// G2P mode "runs" (default): each script run is phonemised in its own language (Devanagari -> hi, Latin -> en-US)
// and the phoneme strings are joined into ONE utterance, so a single voice vector speaks Hinglish in one pass.
// "espeak-hi" / "espeak-en": the whole text in one eSpeak voice (inc/hi, gmw/en-US), for an explicit language.

const VOCAB = '$;:,.!?—…"()“” ̃ʣʥʦʨᵝꭧAIOQSTWYᵊabcdefhijklmnopqrstuvwxyzɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃʈʧʊʋʌɣɤχʎʒʔˈˌːʰʲ↓→↗↘ᵻ';
let V2I = new Map(); // filled from the model's own tokenizer.json (ids are NOT contiguous)
const TIE = { 'aɪ': 'I', 'aʊ': 'W', 'eɪ': 'A', 'oʊ': 'O', 'əʊ': 'Q', 'ɔɪ': 'Y', 'tʃ': 'ʧ', 'dʒ': 'ʤ', 'ts': 'ʦ', 'dz': 'ʣ' };
const PUNCT = /([;:,.!?—…"()“”।\n]+)/;

function mapToken(tok, lang) {
  const m = tok.match(/^([ˈˌ]?)(.*)$/);
  let s = m[2];
  if (TIE[s]) s = TIE[s];
  s = s.replace(/r\./g, 'ɽ'); // espeak's ASCII-ish retroflex flap
  if (lang === 'en') {
    s = s.replace(/əl/g, 'ᵊl').replace(/ɚ/g, 'əɹ').replace(/r/g, 'ɹ').replace(/ɐ/g, 'ə').replace(/x|ç/g, 'k')
      .replace(/ɜː/g, 'ɜɹ').replace(/ː/g, '').replace(/ɾ/g, 'T').replace(/ʔ/g, 't').replace(/e/g, 'A').replace(/o/g, 'ɔ').replace(/ʲ/g, '');
  }
  return m[1] + s;
}

export class KokoroEngine {
  id = 'kokoro';
  sampleRate = 24000;
  voices = ['hf_alpha', 'hf_beta', 'hm_omega', 'hm_psi', 'af_heart', 'af_bella', 'hf_alpha+af_heart'];

  // phonemizer: { words(text, voice) -> Promise<string[][]> } (words of eSpeak IPA tokens), e.g. engine/espeak.js.
  async init({ ort, loadBytes, phonemizer, sessionOptions = {}, variant = 'model_quantized', onProgress = () => {} }) {
    this.ort = ort; this.loadBytes = loadBytes; this.variant = variant = variant ?? 'model_quantized';
    const t0 = performance.now();
    const model = await loadBytes(`kokoro/onnx/${variant}.onnx`);
    V2I = new Map(Object.entries(JSON.parse(new TextDecoder().decode(await loadBytes('kokoro/tokenizer.json'))).model.vocab));
    this.fetchMs = performance.now() - t0; this.bytes = model.byteLength;
    const t1 = performance.now();
    onProgress('creating session');
    this.session = await ort.InferenceSession.create(model, sessionOptions);
    try { model.buffer.transfer?.(0); } catch { /* shared */ } // ONNX Runtime has its own copy now
    this.phonemizer = await phonemizer;
    this.sessionMs = performance.now() - t1;
    this.voiceData = new Map();
  }

  async espeakIPA(text, voice, lang) {
    const words = await this.phonemizer.words(text, voice);
    return words.map((w) => w.map((t) => mapToken(t.replace(/-/g, ''), lang)).join('')).join(' ');
  }

  // Returns a phoneme string in Kokoro's alphabet.
  async g2p(text, mode = 'runs') {
    const parts = text.replace(/\s+/g, ' ').trim().split(PUNCT);
    let out = '';
    for (const part of parts) {
      if (!part) continue;
      if (PUNCT.test(part)) { out = out.trimEnd() + part.replace(/।/g, '.').replace(/\n/g, ' ') + ' '; continue; }
      const anyHi = /[ऀ-ॿ]/.test(part);
      if (mode === 'espeak-en') { out += await this.espeakIPA(part, 'gmw/en-US', 'en') + ' '; continue; } // language given: en-US
      if (mode === 'espeak-hi' || !/[A-Za-z]/.test(part) || !anyHi) {
        // single language segment (or let espeak's own hi->en switch handle Latin words)
        out += (anyHi || mode === 'espeak-hi' ? await this.espeakIPA(part, 'inc/hi', 'hi') : await this.espeakIPA(part, 'gmw/en-US', 'en')) + ' ';
        continue;
      }
      // mixed segment: split into script runs
      const runs = part.match(/[ऀ-ॿ][ऀ-ॿ\s]*|[A-Za-z][A-Za-z'\s-]*|[^ऀ-ॿA-Za-z]+/g) || [];
      for (const run of runs) {
        if (!run.trim()) continue;
        if (/[ऀ-ॿ]/.test(run)) out += await this.espeakIPA(run, 'inc/hi', 'hi') + ' ';
        else if (/[A-Za-z]/.test(run)) out += await this.espeakIPA(run, 'gmw/en-US', 'en') + ' ';
      }
    }
    return Array.from(out.trim()).filter((c) => V2I.has(c)).join('');
  }

  async voice(name) {
    if (this.voiceData.has(name)) return this.voiceData.get(name);
    const names = name.split('+');
    const bins = await Promise.all(names.map(async (n) => new Float32Array((await this.loadBytes(`kokoro/voices/${n}.bin`)).slice(0).buffer)));
    const v = new Float32Array(bins[0].length);
    for (const b of bins) for (let i = 0; i < v.length; i++) v[i] += b[i] / bins.length;
    this.voiceData.set(name, v);
    return v;
  }

  async synth(text, { voice = 'hf_alpha', speed = 1, g2p = 'runs', onFrame = () => {} } = {}) {
    const ort = this.ort, t0 = performance.now();
    const sentences = text.replace(/\s+/g, ' ').trim().match(/[^.!?।]+[.!?।]*\s*/g) || [text];
    const v = await this.voice(voice);
    const pcm = []; let firstAudioMs = null, phonemes = '';
    // One forward pass per sentence: gives a first-audio point and keeps inputs under the 510-token limit.
    for (const s of sentences) {
      const ph = await this.g2p(s, g2p); phonemes += (phonemes ? ' ' : '') + ph;
      const ids = Array.from(ph).map((c) => V2I.get(c)).slice(0, 508);
      if (!ids.length) continue;
      const input = BigInt64Array.from([0, ...ids, 0], BigInt);
      const style = v.slice(ids.length * 256, ids.length * 256 + 256);
      const out = await this.session.run({
        input_ids: new ort.Tensor('int64', input, [1, input.length]),
        style: new ort.Tensor('float32', style, [1, 256]),
        speed: new ort.Tensor('float32', Float32Array.of(speed), [1]),
      });
      const wav = new Float32Array(Object.values(out)[0].data);
      if (firstAudioMs === null) firstAudioMs = performance.now() - t0;
      pcm.push(wav); onFrame(wav);
    }
    const n = pcm.reduce((a, f) => a + f.length, 0), audio = new Float32Array(n);
    let o = 0; for (const f of pcm) { audio.set(f, o); o += f.length; }
    for (const x of audio) if (!Number.isFinite(x)) throw new Error('non-finite audio');
    return { audio, sampleRate: 24000, firstAudioMs, genMs: performance.now() - t0, chunks: sentences.length, phonemes };
  }
}
