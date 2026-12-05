// One set of tool definitions drives every agent interface: explicit WebMCP tools, window.ttsEngineTools,
// URL mode, and the generated /llms.txt and /agents.md. Handlers are thin calls into TtsHost (src/contract.d.ts)
// and never throw: failures resolve { ok: false, error: { code, message, hint?, valid? } }.
import type { ModelInfo, SpeakResult, TtsHost } from '../contract';
import { accept, accepted, licenceFile, restricted } from './licence';

export type Json = Record<string, unknown>;
export type ToolErrorBody = { code: string; message: string; hint?: string; valid?: unknown[] };
export type ToolResult = Json & { ok: boolean };
export type CallContext = { signal?: AbortSignal; onProgress?: (p: Json) => void };
export type Schema = Record<string, any>;
export interface ToolDef {
  name: string;
  title: string;
  description: string;
  inputSchema: Schema;
  outputSchema: Schema;
  annotations: { readOnlyHint?: boolean; destructiveHint?: boolean; idempotentHint?: boolean };
  example: { args: Json; result: Json };
  run(host: TtsHost, args: any, ctx: CallContext): Promise<ToolResult>;
}

export const INLINE_LIMIT_BYTES = 1_000_000;
export const MAX_TEXT_CHARS = 20_000;
export const EXAMPLE_MODEL = 'onnx-community/Kokoro-82M-v1.0-ONNX';
const EXT: Record<string, string> = { wav: 'wav', opus: 'opus', pcm: 'pcm' };

export class ToolFailure extends Error {
  constructor(public code: string, message: string, public extra: { hint?: string; valid?: unknown[] } = {}) { super(message); }
}

const REPO_RE = /^[A-Za-z0-9][\w.-]*\/[\w.-]+(@[\w./-]+)?$/;

/** "owner/name", "owner/name@rev" or a huggingface.co URL -> "owner/name[@rev]". */
export function normalizeRef(input: string): string {
  const s = input.trim();
  const m = s.match(/^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/(?:models\/)?([^/\s?#]+)\/([^/\s?#]+)(?:\/(?:tree|blob|resolve)\/([^/\s?#]+))?/i);
  if (m) return m[1] + '/' + m[2] + (m[3] && m[3] !== 'main' ? '@' + decodeURIComponent(m[3]) : '');
  return s;
}

export const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '');
export const audioFilename = (model: string, voice: string, sha256: string, format: string) =>
  slug(model) + '-' + slug(voice) + '-' + sha256.slice(0, 12) + '.' + (EXT[format] ?? 'bin');

export function triggerDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = filename; a.hidden = true;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

function toBase64(bytes: Uint8Array): string {
  const b = bytes as Uint8Array & { toBase64?: () => string };
  if (typeof b.toBase64 === 'function') return b.toBase64();
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

export const publicModel = (m: ModelInfo) => ({
  id: m.id, name: m.name, description: m.description, source: m.source,
  support: m.support, runnable: m.support !== 'unsupported' && !!m.activeTier,
  ...(m.unsupportedReason ? { unsupportedReason: m.unsupportedReason } : {}),
  languages: m.languages, voices: m.voices, defaultVoice: m.voices[0]?.id ?? null, sampleRate: m.sampleRate,
  license: m.license, tiers: m.tiers, activeTier: m.activeTier, downloadBytes: m.downloadBytes,
  installed: m.installed, loaded: m.loaded,
  ...(m.tierNote ? { tierNote: m.tierNote } : {}),
  ...(m.resolvedFrom ? { resolvedFrom: m.resolvedFrom, aliasNote: m.aliasNote ?? '' } : {}),
});

export const ABORTED_MESSAGE = 'The call was cancelled. Downloaded and partly downloaded files are kept, so the next install_model, load_model or speak of this model resumes the download.';
const checkAbort = (signal?: AbortSignal) => { if (signal?.aborted) throw new ToolFailure('aborted', ABORTED_MESSAGE); };

/** Resolve even when the host ignores the signal, so a cancelled call returns at once. */
function abortable<T>(p: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return p;
  checkAbort(signal);
  return new Promise<T>((resolve, reject) => {
    const on = () => reject(new ToolFailure('aborted', ABORTED_MESSAGE));
    signal.addEventListener('abort', on, { once: true });
    p.then(resolve, reject).finally(() => signal.removeEventListener('abort', on));
  });
}

async function knownIds(host: TtsHost) {
  try { return (await host.listModels()).filter((m) => m.support !== 'unsupported').map((m) => m.id); } catch { return []; }
}

function parseRef(raw: string): string {
  const ref = normalizeRef(raw);
  if (!REPO_RE.test(ref)) {
    throw new ToolFailure('invalid_input', '"' + raw + '" is not a Hugging Face repo id.',
      { hint: 'Pass "owner/name" (optionally "owner/name@revision") or a https://huggingface.co/owner/name URL. Call list_models for featured ids.' });
  }
  return ref;
}

async function resolveModel(host: TtsHost, raw: string, signal?: AbortSignal): Promise<ModelInfo> {
  const ref = parseRef(raw);
  try { return await abortable(host.resolve(ref), signal); }
  catch (e) {
    if (e instanceof ToolFailure) throw e;
    throw new ToolFailure('unknown_model', 'Could not look up "' + ref + '" on Hugging Face: ' + String((e as Error)?.message ?? e),
      { hint: 'Check the repo id and that the repo is public, or use one of the ids in valid.', valid: await knownIds(host) });
  }
}

/** "en" -> "en-US" when the model lists "en-US" (same rule as the host): equal, or one tag a prefix of the other at a
 *  subtag boundary, case-insensitive. */
export function matchLanguage(want: string, langs: string[]): string | undefined {
  const w = want.toLowerCase();
  return langs.find((l) => l.toLowerCase() === w) ?? langs.find((l) => { const x = l.toLowerCase(); return x.startsWith(w + '-') || w.startsWith(x + '-'); });
}

/** Licences with use-based restrictions (OpenRAIL-M and the like) need accept_license: true before the model's first
 *  download; the answer is remembered in this browser, shared with the page's own licence panel (src/agent/licence.ts). */
async function requireLicence(m: ModelInfo, acceptLicense: unknown) {
  if (m.installed) return;
  const r = restricted(m, await licenceFile());
  if (!r || accepted(m.id, m.license.name)) return;
  if (acceptLicense === true) { accept(m.id, m.license.name, r.url, 'agent'); return; }
  const terms = r.restrictions ? ' In short (' + r.restrictions.replace(/\s*Read the full licen[cs]e[^.]*\.\s*$/i, '').replace(/^([^:]+):\s*/, '$1): ') : '';
  throw new ToolFailure('license_required', '"' + m.id + '" is licensed under ' + r.name + ', which restricts how the model and the speech it makes may be used, so its first download needs your explicit acceptance.' + terms
    + (terms.endsWith('.') ? '' : '.') + ' Full licence: ' + r.url + '.',
  { hint: 'Read the licence. If you, and the person you act for, accept its terms, call again with accept_license: true (CLI: --accept-license). This browser then remembers the acceptance, as the page\'s "Accept licence and continue" button does.' });
}

/** Adds licenseAcceptance ("required" | "accepted") to a model whose licence restricts use. */
async function withLicence<M extends ReturnType<typeof publicModel>>(m: M): Promise<M & { licenseAcceptance?: 'required' | 'accepted' }> {
  const r = restricted(m, await licenceFile());
  return r ? { ...m, licenseAcceptance: accepted(m.id, m.license.name) ? 'accepted' : 'required' } : m;
}

async function requireRunnable(host: TtsHost, m: ModelInfo) {
  if (m.support === 'unsupported') {
    throw new ToolFailure('unsupported_model', '"' + m.id + '" cannot run in this app: ' + (m.unsupportedReason ?? 'no recipe or generic loader handles it') + '.',
      { hint: 'Use a featured model (valid lists them) or another repo that ships ONNX text-to-speech weights.', valid: await knownIds(host) });
  }
  if (!m.activeTier) {
    throw new ToolFailure('no_supported_tier', 'This browser cannot run "' + m.id + '": it ships tiers ' + m.tiers.join(', ') + ' and none is available here.',
      { hint: 'Use a Chromium browser with WebGPU, or a cross-origin-isolated page for WASM threads.', valid: await knownIds(host) });
  }
}

const errorSchema = {
  type: 'object',
  description: 'Present only when ok is false.',
  properties: {
    code: { type: 'string', description: 'invalid_input | unknown_tool | unknown_model | unsupported_model | unknown_voice | no_supported_tier | license_required | aborted | host_error' },
    message: { type: 'string', description: 'What went wrong, in one sentence.' },
    hint: { type: 'string', description: 'What to change before retrying.' },
    valid: { type: 'array', description: 'Accepted values, e.g. runnable model ids or voice ids.' },
  },
  required: ['code', 'message'],
};
const out = (props: Schema, required: string[]) => ({
  type: 'object',
  description: 'ok true: ' + required.join(', ') + ' are present. ok false: only error is present.',
  properties: { ok: { type: 'boolean' }, ...props, error: errorSchema },
  required: ['ok'],
});
const modelProp = {
  type: 'string', minLength: 1,
  description: 'Hugging Face repo id "owner/name" (optionally "owner/name@revision") or a https://huggingface.co/owner/name URL. list_models gives featured ids, e.g. "' + EXAMPLE_MODEL + '".',
};
const modelOut = {
  type: 'object',
  properties: {
    id: { type: 'string', description: 'Canonical repo id; pass it back as model.' },
    name: { type: 'string' }, description: { type: 'string' },
    source: { type: 'object', properties: { repo: { type: 'string' }, revision: { type: 'string' }, url: { type: 'string' } } },
    support: { type: 'string', enum: ['recipe', 'generic', 'unsupported'], description: 'recipe: curated, may use accelerated tiers. generic: stock ONNX loader. unsupported: cannot run.' },
    runnable: { type: 'boolean', description: 'true when speak will work in this browser.' },
    unsupportedReason: { type: 'string', description: 'Why it cannot run (only when support is unsupported).' },
    languages: { type: 'array', items: { type: 'string' }, description: 'BCP 47 codes.' },
    voices: { type: 'array', items: { type: 'object', properties: { id: { type: 'string' }, name: { type: 'string' }, languages: { type: 'array', items: { type: 'string' } } } } },
    defaultVoice: { type: ['string', 'null'] },
    sampleRate: { type: 'integer' },
    license: { type: 'object', properties: { name: { type: 'string' }, url: { type: 'string' }, attribution: { type: 'string' } } },
    tiers: { type: 'array', items: { type: 'string', enum: ['gpu', 'wasm', 'stock'] } },
    activeTier: { type: ['string', 'null'], description: 'Tier this browser will use; null when none works here.' },
    downloadBytes: { type: 'integer', description: 'Bytes the first use downloads from Hugging Face (cached after).' },
    installed: { type: 'boolean' }, loaded: { type: 'boolean' },
    tierNote: { type: 'string', description: 'Why activeTier is not the best tier this session (e.g. a pack was unreachable and it fell back).' },
    resolvedFrom: { type: 'string', description: 'The ref you passed, when it named another repo this app maps to id (e.g. a PyTorch-only original to its ONNX export).' },
    aliasNote: { type: 'string', description: 'Why resolvedFrom maps to id.' },
    licenseAcceptance: { type: 'string', enum: ['required', 'accepted'], description: 'Present when the licence restricts use (e.g. OpenRAIL-M): required means the first download needs accept_license: true; accepted means this browser has accepted it.' },
  },
};
const acceptProp = {
  type: 'boolean',
  description: 'Accept the model\'s licence. Needed only for licences with use-based restrictions (e.g. Supertonic 3, OpenRAIL-M; resolve_model shows licenseAcceptance "required"), before the first download; without it such a call fails with license_required, whose message summarises the restrictions and links the licence. Remembered in this browser.',
};
const releaseProp = {
  type: 'integer', minimum: 0, maximum: 86_400_000,
  description: 'Free the model this many ms after its last request (worker, GPU and WASM memory); the next call reloads it from local storage without downloading and reports timings.reload true and the reload time in timings.loadMs. Default 5000. 0 keeps it loaded until unload_model. Applies to this model from this call on.',
};
const resourcesOut = {
  type: 'object',
  description: 'Host resources(). Fields the browser cannot report are null.',
  properties: {
    backend: { type: 'object', properties: { webgpu: { type: 'boolean' }, adapter: { type: ['string', 'null'] }, crossOriginIsolated: { type: 'boolean' }, threads: { type: 'integer' } } },
    memory: { type: 'object', properties: { gpuBytes: { type: 'number' }, wasmHeapBytes: { type: 'number' }, jsHeapBytes: { type: ['number', 'null'] }, agentBytes: { type: ['number', 'null'] } } },
    storage: { type: 'object', properties: { usedBytes: { type: 'number' }, quotaBytes: { type: 'number' }, perModel: { type: 'object' } } },
    loaded: {
      type: 'array',
      description: 'Models loaded this session. state loaded: in memory. state released: freed after releaseAfterMs idle (0 bytes held); the next speak reloads it in about loadMs ms.',
      items: { type: 'object', properties: { model: { type: 'string' }, tier: { type: 'string' }, state: { type: 'string', enum: ['loaded', 'released'] }, gpuBytes: { type: 'number' }, wasmHeapBytes: { type: 'number' }, idleMs: { type: 'number' }, releaseAfterMs: { type: 'number' }, loadMs: { type: 'number' } } },
    },
    busy: { type: 'boolean' },
  },
};

const exModel = {
  id: EXAMPLE_MODEL, name: 'Kokoro 82M', description: '82M-parameter English TTS.', source: { repo: EXAMPLE_MODEL, revision: 'main', url: 'https://huggingface.co/' + EXAMPLE_MODEL },
  support: 'recipe', runnable: true, languages: ['en'], voices: [{ id: 'af_heart', name: 'Heart', languages: ['en'] }], defaultVoice: 'af_heart', sampleRate: 24000,
  license: { name: 'Apache-2.0', url: 'https://www.apache.org/licenses/LICENSE-2.0', attribution: 'Kokoro by hexgrad.' },
  tiers: ['gpu', 'stock'], activeTier: 'gpu', downloadBytes: 92_000_000, installed: false, loaded: false,
};

export const TOOLS: ToolDef[] = [
  {
    name: 'list_models',
    title: 'List text-to-speech models',
    description: 'List the featured text-to-speech models and every model installed in this browser, with voices, languages, licence, download size, the tier this browser will use, and whether each is installed (cached) and loaded (in memory). Never downloads model files. Any other Hugging Face repo can be tried with resolve_model.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    outputSchema: out({ models: { type: 'array', items: modelOut } }, ['models']),
    annotations: { readOnlyHint: true },
    example: { args: {}, result: { ok: true, models: [exModel] } },
    async run(host) { return { ok: true, models: await Promise.all((await host.listModels()).map((m) => withLicence(publicModel(m)))) }; },
  },
  {
    name: 'resolve_model',
    title: 'Look up a Hugging Face model',
    description: 'Look up any Hugging Face repo (metadata only, no weights): whether this app can run it and on which tier, its voices, licence and download size. A repo it cannot run returns runnable false with unsupportedReason. A repo that does not exist returns error unknown_model.',
    inputSchema: { type: 'object', properties: { model: modelProp }, required: ['model'], additionalProperties: false },
    outputSchema: out({ model: modelOut }, ['model']),
    annotations: { readOnlyHint: true },
    example: { args: { model: 'https://huggingface.co/' + EXAMPLE_MODEL }, result: { ok: true, model: exModel } },
    async run(host, { model }, { signal }) { return { ok: true, model: await withLicence(publicModel(await resolveModel(host, model, signal))) }; },
  },
  {
    name: 'install_model',
    title: 'Install a model',
    description: 'Download a model\'s files for this browser\'s tier from Hugging Face into local storage and verify them. Idempotent and resumable: a cancelled or interrupted download keeps what it fetched and the next call continues from there. Optional: speak installs on demand; call this to pre-fetch. A model whose licence restricts use (licenseAcceptance "required") needs accept_license: true the first time.',
    inputSchema: { type: 'object', properties: { model: modelProp, accept_license: acceptProp }, required: ['model'], additionalProperties: false },
    outputSchema: out({
      model: { type: 'string' }, tier: { type: 'string' },
      downloadBytes: { type: 'integer' }, storageBytes: { type: ['integer', 'null'], description: 'Bytes the model occupies in local storage now.' },
      alreadyInstalled: { type: 'boolean' }, ms: { type: 'number' },
    }, ['model', 'tier', 'downloadBytes', 'alreadyInstalled', 'ms']),
    annotations: { idempotentHint: true },
    example: { args: { model: EXAMPLE_MODEL }, result: { ok: true, model: EXAMPLE_MODEL, tier: 'gpu', downloadBytes: 92_000_000, storageBytes: 92_000_000, alreadyInstalled: false, ms: 8123 } },
    async run(host, { model, accept_license }, { signal, onProgress }) {
      const m = await resolveModel(host, model, signal);
      await requireRunnable(host, m);
      await requireLicence(m, accept_license);
      const t0 = performance.now();
      await abortable(host.install(m.id, { signal, onProgress: (p) => onProgress?.({ ...p }) }), signal);
      const res = await host.resources();
      return { ok: true, model: m.id, tier: m.activeTier, downloadBytes: m.downloadBytes, storageBytes: res.storage.perModel[m.id] ?? null,
        alreadyInstalled: m.installed, ms: Math.round(performance.now() - t0) };
    },
  },
  {
    name: 'load_model',
    title: 'Load a model into memory',
    description: 'Bring a model into memory ahead of speak (installs it first if needed) and set how long it stays there after its last request. Optional: speak loads on demand. By default a model is released 5000 ms after its last request so an idle page costs almost nothing; the next speak reloads it from local storage (no download) and reports the reload time.',
    inputSchema: { type: 'object', properties: { model: modelProp, releaseAfterMs: releaseProp, accept_license: acceptProp }, required: ['model'], additionalProperties: false },
    outputSchema: out({ model: { type: 'string' }, tier: { type: 'string' }, loadMs: { type: 'number', description: 'Time to load (0 when it was already loaded).' }, releaseAfterMs: { type: 'number' }, resources: resourcesOut }, ['model', 'tier', 'loadMs', 'releaseAfterMs', 'resources']),
    annotations: { idempotentHint: true },
    example: { args: { model: EXAMPLE_MODEL, releaseAfterMs: 60000 }, result: { ok: true, model: EXAMPLE_MODEL, tier: 'gpu', loadMs: 140, releaseAfterMs: 60000, resources: { '…': 'as get_resources' } } },
    async run(host, { model, releaseAfterMs, accept_license }, { signal, onProgress }) {
      const m = await resolveModel(host, model, signal);
      await requireRunnable(host, m);
      await requireLicence(m, accept_license);
      const off = onProgress ? host.on((e) => { if (e.type === 'install-progress' && e.progress.modelId === m.id) onProgress({ ...e.progress }); }) : null;
      const t0 = performance.now();
      try { await abortable(host.load(m.id, { ...(releaseAfterMs === undefined ? {} : { releaseAfterMs }), signal }), signal); }
      finally { off?.(); }
      const loadMs = m.loaded ? 0 : Math.round(performance.now() - t0);
      const res = await host.resources();
      const row = res.loaded.find((l) => l.model === m.id);
      return { ok: true, model: m.id, tier: row?.tier ?? m.activeTier, loadMs, releaseAfterMs: row?.releaseAfterMs ?? releaseAfterMs ?? 5000, resources: res };
    },
  },
  {
    name: 'speak',
    title: 'Generate speech',
    description: 'Synthesize speech from text in this browser and return the encoded audio. One call is enough: the model is downloaded from Hugging Face (first use only, then cached), installed and loaded on demand. delivery: "inline" returns base64 (default when the audio is under ' + INLINE_LIMIT_BYTES + ' bytes); "download" saves a file named <model-slug>-<voice>-<sha256[0:12]>.<ext> to the browser\'s download folder (default above that); "url" returns a blob: URL usable inside this page only. Always returns sha256 of the audio bytes, bytes, durationMs, sampleRate, tier and timings. Same text, voice, format and seed on the same tier give byte-identical audio.',
    inputSchema: {
      type: 'object',
      properties: {
        model: modelProp,
        text: { type: 'string', minLength: 1, maxLength: MAX_TEXT_CHARS, description: 'Text to speak, in a language the model lists. Up to ' + MAX_TEXT_CHARS + ' characters; long text is chunked internally.' },
        voice: { type: 'string', description: 'Voice id from the model\'s voices. Default: its first voice.' },
        format: { type: 'string', enum: ['wav', 'opus', 'pcm'], default: 'wav', description: 'wav: 16-bit PCM WAV. opus: Ogg Opus, about 10x smaller. pcm: raw samples, no header.' },
        seed: { type: 'integer', minimum: 0, maximum: 4294967295, description: 'Fixes sampling noise so the output is reproducible.' },
        delivery: { type: 'string', enum: ['inline', 'download', 'url'], description: 'How to return the audio. Default: inline under ' + INLINE_LIMIT_BYTES + ' bytes, else download.' },
        language: { type: 'string', description: 'BCP 47 code of the text\'s language, one of the model\'s languages ("en" matches "en-US"). Multilingual models use it to pick the language; Kokoro ("en-US", "hi") puts all of the text through that phonemizer voice. Default: the model detects it (Kokoro: Devanagari runs as hi, Latin runs as en-US, so Hinglish works).' },
        releaseAfterMs: releaseProp,
        accept_license: acceptProp,
      },
      required: ['model', 'text'],
      additionalProperties: false,
    },
    outputSchema: out({
      model: { type: 'string' }, voice: { type: 'string' }, format: { type: 'string' }, mimeType: { type: 'string' },
      delivery: { type: 'string', enum: ['inline', 'download', 'url'] },
      filename: { type: 'string', description: 'The download name; the saved file has it when delivery is download.' },
      base64: { type: 'string', description: 'Audio bytes (delivery inline only).' },
      url: { type: 'string', description: 'blob: URL valid while this page is open (delivery url only).' },
      sha256: { type: 'string', description: 'Lowercase hex SHA-256 of the audio bytes.' },
      bytes: { type: 'integer' }, durationMs: { type: 'number' }, sampleRate: { type: 'integer' },
      tier: { type: 'string', enum: ['gpu', 'wasm', 'stock'] },
      timings: { type: 'object', properties: { totalMs: { type: 'number' }, firstAudioMs: { type: 'number' }, loadMs: { type: 'number', description: 'Time spent loading the model into memory (0 when it was loaded).' }, reload: { type: 'boolean', description: 'true when the model had been released after idle and this call reloaded it.' }, callMs: { type: 'number', description: 'Wall time of this call, including any download.' } } },
    }, ['model', 'voice', 'format', 'mimeType', 'delivery', 'filename', 'sha256', 'bytes', 'durationMs', 'sampleRate', 'tier', 'timings']),
    annotations: {},
    example: {
      args: { model: EXAMPLE_MODEL, text: 'Your order has shipped.', voice: 'af_heart', format: 'opus', seed: 7, delivery: 'download' },
      result: { ok: true, model: EXAMPLE_MODEL, voice: 'af_heart', format: 'opus', mimeType: 'audio/ogg; codecs=opus', delivery: 'download',
        filename: 'onnx-community-kokoro-82m-v1.0-onnx-af_heart-3f2a9c01b7de.opus', sha256: '3f2a9c01b7de…', bytes: 18342, durationMs: 2480, sampleRate: 24000, tier: 'gpu',
        timings: { totalMs: 610, firstAudioMs: 240, loadMs: 0, reload: false, callMs: 640 } },
    },
    async run(host, args, { signal, onProgress }) {
      const t0 = performance.now();
      const m = await resolveModel(host, args.model, signal);
      await requireRunnable(host, m);
      const voice: string = args.voice ?? m.voices[0]?.id;
      if (!m.voices.some((v) => v.id === voice)) {
        throw new ToolFailure('unknown_voice', 'Model "' + m.id + '" has no voice "' + voice + '".', { hint: 'Omit voice for the default, or use one of valid.', valid: m.voices.map((v) => v.id) });
      }
      if (!String(args.text).trim()) throw new ToolFailure('invalid_input', 'text is blank.', { hint: 'Pass the words to speak.' });
      const format: 'wav' | 'opus' | 'pcm' = args.format ?? 'wav';
      if (args.language !== undefined && m.languages.length && !matchLanguage(args.language, m.languages)) {
        throw new ToolFailure('invalid_input', 'Model "' + m.id + '" does not list language "' + args.language + '".', { hint: 'Omit language to let the model detect it, or use one of valid.', valid: m.languages });
      }
      await requireLicence(m, args.accept_license);
      const off = onProgress ? host.on((e) => { if (e.type === 'install-progress' && e.progress.modelId === m.id) onProgress({ ...e.progress }); }) : null;
      let r: SpeakResult;
      try { r = await abortable(host.speak({ model: m.id, text: args.text, voice, format, seed: args.seed, language: args.language, releaseAfterMs: args.releaseAfterMs, signal }), signal); }
      finally { off?.(); }
      const filename = audioFilename(r.model, r.voice, r.sha256, format);
      const delivery: string = args.delivery ?? (r.bytes <= INLINE_LIMIT_BYTES ? 'inline' : 'download');
      const res: ToolResult = {
        ok: true, model: r.model, voice: r.voice, format, mimeType: r.mimeType, delivery, filename,
        sha256: r.sha256, bytes: r.bytes, durationMs: r.durationMs, sampleRate: r.sampleRate, tier: r.tier,
        timings: { ...r.timings, callMs: Math.round(performance.now() - t0) },
      };
      if (delivery === 'inline') res.base64 = toBase64(new Uint8Array(await r.blob.arrayBuffer()));
      else if (delivery === 'download') triggerDownload(r.blob, filename);
      else res.url = URL.createObjectURL(r.blob);
      return res;
    },
  },
  {
    name: 'get_resources',
    title: 'Report memory and storage',
    description: 'Report what the engine costs the machine now: WebGPU and thread support, GPU bytes, WASM heap bytes, JS heap, local storage per model (a partial download counts), which models are loaded on which tier, and whether a download or generation is running. Answers in milliseconds; detail "full" adds memory.agentBytes (the browser\'s own measurement of the page), which takes several seconds.',
    inputSchema: { type: 'object', properties: { detail: { type: 'string', enum: ['fast', 'full'], default: 'fast', description: 'fast (default): answers in milliseconds, memory.agentBytes is null. full: also measures memory.agentBytes with performance.measureUserAgentSpecificMemory(), which takes several seconds (up to 8).' } }, additionalProperties: false },
    outputSchema: out({ resources: resourcesOut }, ['resources']),
    annotations: { readOnlyHint: true },
    example: { args: {}, result: { ok: true, resources: { backend: { webgpu: true, adapter: 'apple m1', crossOriginIsolated: true, threads: 4 }, memory: { gpuBytes: 180_000_000, wasmHeapBytes: 0, jsHeapBytes: 9_000_000, agentBytes: null }, storage: { usedBytes: 92_000_000, quotaBytes: 60_000_000_000, perModel: { [EXAMPLE_MODEL]: 92_000_000 } }, loaded: [{ model: EXAMPLE_MODEL, tier: 'gpu', state: 'loaded', gpuBytes: 180_000_000, wasmHeapBytes: 0, idleMs: 1200, releaseAfterMs: 5000, loadMs: 140 }], busy: false } } },
    async run(host, { detail }) { return { ok: true, resources: await host.resources(detail === 'full' ? { detail: 'full' } : {}) }; },
  },
  {
    name: 'unload_model',
    title: 'Free a model\'s memory',
    description: 'Free all memory held for a model (GPU buffers, WASM heaps, workers). Its files stay installed, so the next speak reloads it without downloading. Omit model to unload everything.',
    inputSchema: { type: 'object', properties: { model: { ...modelProp, description: 'Model id to unload; omit to unload all.' } }, additionalProperties: false },
    outputSchema: out({
      unloaded: { type: 'array', items: { type: 'string' } },
      freed: { type: 'object', properties: { gpuBytes: { type: 'number' }, wasmHeapBytes: { type: 'number' } } },
      resources: resourcesOut,
    }, ['unloaded', 'freed', 'resources']),
    annotations: { idempotentHint: true },
    example: { args: { model: EXAMPLE_MODEL }, result: { ok: true, unloaded: [EXAMPLE_MODEL], freed: { gpuBytes: 180_000_000, wasmHeapBytes: 0 }, resources: { '…': 'as get_resources' } } },
    async run(host, { model }) {
      const id = model === undefined ? undefined : parseRef(model);
      const before = await host.resources();
      await host.unload(id);
      const after = await host.resources();
      return {
        ok: true,
        unloaded: before.loaded.map((l) => l.model).filter((m) => id === undefined || m === id),
        freed: { gpuBytes: before.memory.gpuBytes - after.memory.gpuBytes, wasmHeapBytes: before.memory.wasmHeapBytes - after.memory.wasmHeapBytes },
        resources: after,
      };
    },
  },
  {
    name: 'uninstall_model',
    title: 'Delete a model\'s files',
    description: 'Unload a model and delete its downloaded files from local storage. The next speak with it downloads it from Hugging Face again.',
    inputSchema: { type: 'object', properties: { model: modelProp }, required: ['model'], additionalProperties: false },
    outputSchema: out({ model: { type: 'string' }, freedStorageBytes: { type: 'number' }, storageUsedBytes: { type: 'number' } }, ['model', 'freedStorageBytes', 'storageUsedBytes']),
    annotations: { destructiveHint: true, idempotentHint: true },
    example: { args: { model: EXAMPLE_MODEL }, result: { ok: true, model: EXAMPLE_MODEL, freedStorageBytes: 92_000_000, storageUsedBytes: 0 } },
    async run(host, { model }) {
      const id = parseRef(model);
      const before = await host.resources();
      await host.unload(id);
      await host.uninstall(id);
      const after = await host.resources();
      return { ok: true, model: id, freedStorageBytes: Math.max(0, before.storage.usedBytes - after.storage.usedBytes), storageUsedBytes: after.storage.usedBytes };
    },
  },
];

export const TOOL_NAMES = TOOLS.map((t) => t.name);
const HOST_CODES = new Set(['invalid_input', 'unknown_model', 'unsupported_model', 'unknown_voice', 'no_supported_tier', 'license_required']);

function fail(code: string, message: string, extra: { hint?: string; valid?: unknown[] } = {}): ToolResult {
  const error: ToolErrorBody = { code, message };
  if (extra.hint) error.hint = extra.hint;
  if (extra.valid) error.valid = extra.valid;
  return { ok: false, error };
}

function check(schema: Schema, value: unknown, path: string): string | null {
  const types: string[] = ([] as string[]).concat(schema.type ?? []);
  const kind = value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value;
  const ok = !types.length || types.some((t) => t === kind || (t === 'integer' && Number.isInteger(value)) || (t === 'number' && kind === 'number' && Number.isFinite(value)));
  if (!ok) return path + ' must be ' + types.join(' or ') + ', got ' + kind;
  if (schema.enum && !schema.enum.includes(value)) return path + ' must be one of ' + schema.enum.map((e: unknown) => JSON.stringify(e)).join(', ');
  if (typeof value === 'string') {
    if (schema.minLength !== undefined && value.length < schema.minLength) return path + ' must not be empty';
    if (schema.maxLength !== undefined && value.length > schema.maxLength) return path + ' is ' + value.length + ' characters; the limit is ' + schema.maxLength;
  }
  if (typeof value === 'number') {
    if (schema.minimum !== undefined && value < schema.minimum) return path + ' must be >= ' + schema.minimum;
    if (schema.maximum !== undefined && value > schema.maximum) return path + ' must be <= ' + schema.maximum;
  }
  return null;
}

export function validate(tool: ToolDef, args: unknown): ToolResult | null {
  const s = tool.inputSchema;
  const props: Schema = s.properties ?? {};
  if (args == null) args = {};
  if (typeof args !== 'object' || Array.isArray(args)) return fail('invalid_input', 'Arguments must be a JSON object.', { hint: 'For example ' + JSON.stringify(tool.example.args) });
  const a = args as Json;
  for (const k of Object.keys(a)) if (!(k in props)) return fail('invalid_input', 'Unknown argument "' + k + '" for ' + tool.name + '.', { valid: Object.keys(props) });
  for (const k of s.required ?? []) if (a[k] === undefined) return fail('invalid_input', 'Missing required argument "' + k + '".', { hint: props[k]?.description });
  for (const [k, v] of Object.entries(a)) {
    if (v === undefined) continue;
    const msg = check(props[k], v, k);
    if (msg) return fail('invalid_input', msg + '.', { hint: props[k]?.description, valid: props[k]?.enum });
  }
  return null;
}

/** Run one tool by name. Always resolves to the tool's JSON. */
export async function callTool(getHost: () => Promise<TtsHost>, name: string, args: unknown, ctx: CallContext = {}): Promise<ToolResult> {
  const tool = TOOLS.find((t) => t.name === name);
  if (!tool) return fail('unknown_tool', 'No tool "' + name + '".', { valid: TOOL_NAMES });
  const bad = validate(tool, args);
  if (bad) return bad;
  try {
    checkAbort(ctx.signal);
    const host = await getHost();
    return await tool.run(host, args ?? {}, ctx);
  } catch (e) {
    if (e instanceof ToolFailure) return fail(e.code, e.message, e.extra);
    const err = e as Error & { code?: unknown; hint?: string; valid?: unknown[] };
    if (err?.name === 'AbortError' || ctx.signal?.aborted) return fail('aborted', ABORTED_MESSAGE);
    // host errors that carry a tool error code (e.g. invalid_input for a language the model does not speak)
    if (typeof err?.code === 'string' && HOST_CODES.has(err.code)) return fail(err.code, String(err.message), { hint: err.hint, valid: err.valid });
    return fail('host_error', String(err?.message ?? err), { hint: 'Call get_resources, then retry once; if it repeats, try another model or format.' });
  }
}

/** What a model sees: everything but the handler. */
export const describeTools = () => TOOLS.map(({ run: _run, example: _ex, ...t }) => t);
