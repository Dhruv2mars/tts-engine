// @ts-check
// Generic loader planning (runs on the page, metadata only): decides whether Transformers.js can run a Hugging Face repo
// that has no recipe, and lists exactly the files it will read, so the host downloads and verifies them like any other
// model. Transformers.js 4.3.2 runs these text-to-speech architectures in the browser: vits (MMS-TTS and other VITS
// exports) and supertonic. speecht5 is planned (vocoder repo + speaker embedding) but disabled: see planGeneric().
import { repoInfo, smallJson, hubFile } from '../../host/hf.js';

export const TRANSFORMERS_VERSION = '4.3.2';
const VOCODER = 'Xenova/speecht5_hifigan';
const EMBEDDINGS = { repo: 'Xenova/transformers.js-docs', path: 'speaker_embeddings.bin', kind: /** @type {'dataset'} */ ('dataset') };
const AUX = ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'preprocessor_config.json', 'processor_config.json'];
const SUFFIX = { fp32: '', q8: '_quantized', fp16: '_fp16' };
const SPEECHT5_ENABLED = false;

/** @param {import('../../host/hf.js').RepoInfo} info
 *  @returns {Promise<{ ok: false, reason: string } | { ok: true, arch: string, dtype: string, files: any[], options: any, voices: any[], sampleRate: number, languages: string[] }>} */
export async function planGeneric(info) {
  const names = new Set(info.siblings.map((s) => s.rfilename));
  const onnx = [...names].filter((n) => n.endsWith('.onnx'));
  const weights = [...names].filter((n) => /\.(safetensors|bin|pth|pt|ckpt|gguf|h5|msgpack|tflite|mlmodel|nemo)$/.test(n));
  if (!onnx.length) {
    return { ok: false, reason: 'no ONNX files in ' + info.id + (weights.length ? ' (it ships ' + [...new Set(weights.map((w) => w.split('.').pop()))].join(', ') + ' weights, which a browser cannot run)' : '') +
      '. Use an ONNX export of this model: search huggingface.co for "' + info.id.split('/')[1] + ' onnx" (onnx-community/ and Xenova/ host many), or add a recipe.' };
  }
  if (!names.has('config.json')) return { ok: false, reason: info.id + ' has ONNX files but no config.json, so the architecture is unknown; it needs a recipe (public/recipes/) to run.' };
  const config = await smallJson(info.id, info.sha, 'config.json');
  const arch = config.model_type;
  if (arch === 'musicgen') return { ok: false, reason: info.id + ' is a music generation model (musicgen), not text-to-speech.' };
  if (arch === 'speecht5') {
    // Measured 2026-12-05: Transformers.js 4.3.2 loads Xenova/speecht5_tts but its own generate_speech() fails in the
    // browser build ("Missing the following inputs: speaker_embeddings, encoder_hidden_states, output_sequence"), and its
    // text-to-audio pipeline never loads the SpeechT5 processor. Planning code for it stays below for when that is fixed.
    if (!SPEECHT5_ENABLED) return { ok: false, reason: info.id + ' is SpeechT5, which Transformers.js ' + TRANSFORMERS_VERSION + ' cannot generate with in the browser (its decoder loop drops inputs); use an MMS/VITS or Supertonic ONNX repo, or add a recipe.' };
  }
  if (!['vits', 'speecht5', 'supertonic'].includes(arch)) {
    return { ok: false, reason: 'unknown architecture "' + (arch ?? 'none') + '": the generic loader (Transformers.js ' + TRANSFORMERS_VERSION + ') runs vits, speecht5 and supertonic text-to-speech models only; this one needs a recipe and an adapter.' };
  }
  const graphs = arch === 'vits' ? ['model'] : arch === 'speecht5' ? ['encoder_model', 'decoder_model_merged'] : ['text_encoder', 'latent_denoiser', 'voice_decoder'];
  const has = (/** @type {string} */ dt) => graphs.every((g) => names.has('onnx/' + g + SUFFIX[/** @type {keyof typeof SUFFIX} */ (dt)] + '.onnx'));
  const dtype = has('q8') ? 'q8' : has('fp32') ? 'fp32' : has('fp16') ? 'fp16' : null; // q8 first: smallest download and heap
  if (!dtype) return { ok: false, reason: info.id + ': the ONNX files are not in the layout Transformers.js expects (onnx/' + graphs.join('.onnx, onnx/') + '.onnx)' };
  const sfx = SUFFIX[/** @type {keyof typeof SUFFIX} */ (dtype)];
  const paths = AUX.filter((p) => names.has(p));
  for (const g of graphs) {
    const base = 'onnx/' + g + sfx + '.onnx';
    paths.push(base, ...[...names].filter((n) => n.startsWith(base + '_data')).sort());
  }
  /** @type {any[]} */ const files = paths.map((p) => hubFile(info, p));
  const options = { arch, repo: info.id, revision: info.sha, dtype, paths: [...names], extra: /** @type {Record<string, any>} */ ({}) };
  let voices = [{ id: 'default', name: 'Default', languages: [] }];
  let sampleRate = config.sampling_rate ?? 16000;
  if (arch === 'speecht5') {
    const voc = await repoInfo(VOCODER);
    const vfiles = ['config.json', 'onnx/model' + (voc.siblings.some((s) => s.rfilename === 'onnx/model' + sfx + '.onnx') ? sfx : '') + '.onnx'];
    for (const p of vfiles) files.push({ ...hubFile(voc, p), path: VOCODER + '/' + p });
    const vcfg = await smallJson(VOCODER, voc.sha, 'config.json');
    sampleRate = vcfg.sampling_rate ?? 16000;
    const emb = await repoInfo(EMBEDDINGS.repo, undefined, 'dataset');
    files.push({ ...hubFile(emb, EMBEDDINGS.path, 'dataset'), path: 'datasets/' + EMBEDDINGS.repo + '/' + EMBEDDINGS.path });
    options.extra = { vocoder: { repo: VOCODER, revision: voc.sha, paths: voc.siblings.map((s) => s.rfilename) }, embeddings: 'datasets/' + EMBEDDINGS.repo + '/' + EMBEDDINGS.path };
    voices = [{ id: 'default', name: 'CMU ARCTIC speaker (Transformers.js default embedding)', languages: ['en'] }];
  } else if (arch === 'supertonic') {
    const vs = [...names].filter((n) => /^voices\/[^/]+\.bin$/.test(n)).sort();
    if (!vs.length) return { ok: false, reason: info.id + ': supertonic model without voices/*.bin speaker embeddings' };
    for (const v of vs) files.push(hubFile(info, v));
    voices = vs.map((v) => { const id = v.slice(7, -4); return { id, name: id, languages: [] }; });
    sampleRate = config.sampling_rate ?? 44100;
  }
  const card = info.cardData ?? {};
  const languages = [].concat(card.language ?? []).filter((x) => typeof x === 'string');
  for (const v of voices) if (!v.languages.length) v.languages = languages;
  return { ok: true, arch, dtype, files, options, voices, sampleRate, languages };
}
