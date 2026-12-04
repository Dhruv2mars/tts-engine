// @ts-check
// The agent tool set. One definition per tool drives everything: WebMCP registration (webmcp.js),
// window.ttsEngineTools.call, URL mode (url-mode.js) and the served docs (docs.js -> /llms.txt, /agents.md).
// Every handler is a thin call into TtsHost (src/contract.d.ts). Handlers never throw for bad input:
// they resolve { ok: false, error: { code, message, hint?, valid? } } so the agent sees an actionable reason.

/** @typedef {import('../../src/contract').TtsHost} TtsHost */
/** @typedef {import('../../src/contract').ModelInfo} ModelInfo */
/** @typedef {import('../../src/contract').SpeakResult} SpeakResult */
/** @typedef {import('../../src/contract').HostEvent} HostEvent */
/** @typedef {{ code: string, message: string, hint?: string, valid?: unknown[] }} ToolErrorBody */
/** @typedef {{ ok: false, error: ToolErrorBody }} ToolError */
/** @typedef {{ signal?: AbortSignal, onProgress?: (p: Record<string, unknown>) => void }} CallContext */
/**
 * @typedef {object} ToolDef
 * @property {string} name
 * @property {string} title
 * @property {string} description
 * @property {Record<string, any>} inputSchema
 * @property {Record<string, any>} outputSchema
 * @property {{ readOnlyHint?: boolean, consequentialHint?: boolean, untrustedContentHint?: boolean }} annotations
 * @property {{ args: Record<string, unknown>, result: Record<string, unknown> }} example
 * @property {(host: TtsHost, args: any, ctx: CallContext) => Promise<Record<string, unknown>>} run
 */

export const INLINE_LIMIT_BYTES = 1_000_000; // encoded audio above this defaults to delivery "download"
export const MAX_TEXT_CHARS = 20_000;
const EXT = { wav: 'wav', opus: 'opus', pcm: 'pcm' };

export class ToolFailure extends Error {
  /** @param {string} code @param {string} message @param {{ hint?: string, valid?: unknown[] }} [extra] */
  constructor(code, message, extra = {}) { super(message); this.code = code; this.hint = extra.hint; this.valid = extra.valid; }
}

const errorSchema = {
  type: 'object',
  description: 'Present when ok is false.',
  properties: {
    code: { type: 'string', description: 'Machine-readable reason: invalid_input, unknown_model, unknown_voice, no_supported_tier, aborted, host_error.' },
    message: { type: 'string' },
    hint: { type: 'string', description: 'What to change before retrying.' },
    valid: { type: 'array', description: 'Accepted values, when the error is about a value outside a set.' },
  },
  required: ['code', 'message'],
};
/** @param {Record<string, any>} props @param {string[]} required  fields always present when ok is true */
const out = (props, required) => ({
  type: 'object',
  description: 'On success ok is true and these fields are present: ' + required.join(', ') + '. On failure ok is false and only error is present.',
  properties: { ok: { type: 'boolean', description: 'false means the call failed; read error.' }, ...props, error: errorSchema },
  required: ['ok'],
});

const modelProp = { type: 'string', minLength: 1, description: 'Model id from list_models, e.g. "indus-pocket".' };

const modelOut = {
  type: 'object',
  properties: {
    id: { type: 'string' }, name: { type: 'string' }, description: { type: 'string' },
    languages: { type: 'array', items: { type: 'string' }, description: 'BCP 47 codes.' },
    voices: { type: 'array', items: { type: 'object', properties: { id: { type: 'string' }, name: { type: 'string' }, languages: { type: 'array', items: { type: 'string' } } } } },
    defaultVoice: { type: 'string' },
    sampleRate: { type: 'integer' },
    license: { type: 'object', properties: { name: { type: 'string' }, url: { type: 'string' }, attribution: { type: 'string' } } },
    tiers: { type: 'array', items: { type: 'string', enum: ['gpu', 'wasm', 'stock'] } },
    activeTier: { type: ['string', 'null'], description: 'Tier this browser will use; null = this browser cannot run the model.' },
    downloadBytes: { type: 'integer', description: 'Bytes the first use downloads (cached after that).' },
    installed: { type: 'boolean' }, loaded: { type: 'boolean' },
  },
};

const resourcesOut = {
  type: 'object',
  description: 'Host resources() verbatim. Fields the browser cannot report are null.',
  properties: {
    backend: { type: 'object', properties: { webgpu: { type: 'boolean' }, adapter: { type: ['string', 'null'] }, crossOriginIsolated: { type: 'boolean' }, threads: { type: 'integer' } } },
    memory: { type: 'object', properties: { gpuBytes: { type: 'number' }, wasmHeapBytes: { type: 'number' }, jsHeapBytes: { type: ['number', 'null'] }, agentBytes: { type: ['number', 'null'] } } },
    storage: { type: 'object', properties: { usedBytes: { type: 'number' }, quotaBytes: { type: 'number' }, perModel: { type: 'object' } } },
    loaded: { type: 'array', items: { type: 'object', properties: { model: { type: 'string' }, tier: { type: 'string' }, gpuBytes: { type: 'number' }, wasmHeapBytes: { type: 'number' }, idleMs: { type: 'number' } } } },
    busy: { type: 'boolean' },
  },
};

/** @param {ModelInfo} m */
const publicModel = (m) => ({
  id: m.id, name: m.name, description: m.description, languages: m.languages,
  voices: m.voices, defaultVoice: m.voices[0]?.id ?? null, sampleRate: m.sampleRate, license: m.license,
  tiers: m.tiers, activeTier: m.activeTier, downloadBytes: m.downloadBytes, installed: m.installed, loaded: m.loaded,
});

/** @param {TtsHost} host @param {string} id */
async function findModel(host, id) {
  const models = await host.listModels();
  const m = models.find((x) => x.id === id);
  if (!m) throw new ToolFailure('unknown_model', 'No model "' + id + '".', { hint: 'Use one of the ids in valid (from list_models).', valid: models.map((x) => x.id) });
  return m;
}

/** @param {ModelInfo} m */
function requireTier(m) {
  if (m.activeTier) return;
  throw new ToolFailure('no_supported_tier', 'This browser cannot run "' + m.id + '": it ships tiers ' + m.tiers.join(', ') + ' and none is supported here.',
    { hint: 'Open the page in a Chromium browser with WebGPU, or serve it cross-origin isolated (COOP/COEP) for the WASM tier.' });
}

/** @param {AbortSignal | undefined} signal */
function checkAbort(signal) { if (signal?.aborted) throw new ToolFailure('aborted', 'The call was cancelled.'); }

/** @param {Uint8Array} bytes */
function toBase64(bytes) {
  const b = /** @type {any} */ (bytes);
  if (typeof b.toBase64 === 'function') return b.toBase64();
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, /** @type {any} */ (bytes.subarray(i, i + 0x8000)));
  return btoa(s);
}

/** Blob URLs handed out with delivery "url"; they live as long as the page. */
export const blobUrls = new Map();

/** @param {SpeakResult} r @param {string} format */
export const audioFilename = (r, format) => r.model + '-' + r.voice + '-' + r.sha256.slice(0, 12) + '.' + (EXT[/** @type {'wav'} */ (format)] ?? 'bin');

/** Trigger a browser download of a blob under a fixed name. @param {Blob} blob @param {string} filename */
export function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = filename; a.style.display = 'none';
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

/** Last speak result, for the UI (player + download link). */
/** @type {{ result: SpeakResult, filename: string } | null} */
export let lastAudio = null;
/** @type {Set<(a: { result: SpeakResult, filename: string }) => void>} */
export const audioListeners = new Set();

/** @type {ToolDef[]} */
export const TOOLS = [
  {
    name: 'list_models',
    title: 'List TTS models',
    description: 'List the text-to-speech models this page can run in the browser, with voices, languages, download size, licence, and whether each is installed (cached locally) and loaded (in memory). Call this to choose a model and voice id for speak. Never downloads anything.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    outputSchema: out({ models: { type: 'array', items: modelOut } }, ['models']),
    annotations: { readOnlyHint: true },
    example: {
      args: {},
      result: { ok: true, models: [{ id: 'indus-pocket', name: 'Indus Pocket TTS', languages: ['hi', 'en'], voices: [{ id: 'inaya', name: 'Inaya', languages: ['hi', 'en'] }], defaultVoice: 'inaya', sampleRate: 24000, license: { name: 'CC BY 4.0', url: 'https://creativecommons.org/licenses/by/4.0/', attribution: '...' }, tiers: ['gpu', 'wasm'], activeTier: 'gpu', downloadBytes: 123456789, installed: false, loaded: false }] },
    },
    async run(host) {
      return { ok: true, models: (await host.listModels()).map(publicModel) };
    },
  },
  {
    name: 'install_model',
    title: 'Install a TTS model',
    description: 'Download a model\'s files for this browser\'s tier into local storage and verify them. Idempotent and resumable. Optional: speak installs on demand; call this only to pre-fetch. First install downloads 100-200 MB.',
    inputSchema: { type: 'object', properties: { model: modelProp }, required: ['model'], additionalProperties: false },
    outputSchema: out({
      model: { type: 'string' }, tier: { type: 'string' },
      downloadBytes: { type: 'integer', description: 'Bytes of the installed files.' },
      storageBytes: { type: ['integer', 'null'], description: 'Bytes this model now occupies in local storage.' },
      alreadyInstalled: { type: 'boolean' }, ms: { type: 'number' },
      progress: { type: 'array', description: 'Sampled progress events: phase, loadedBytes, totalBytes, atMs.' },
    }, ['model', 'downloadBytes', 'alreadyInstalled']),
    annotations: {},
    example: { args: { model: 'indus-pocket' }, result: { ok: true, model: 'indus-pocket', tier: 'gpu', downloadBytes: 123456789, storageBytes: 123456789, alreadyInstalled: false, ms: 8123, progress: [{ phase: 'download', loadedBytes: 0, totalBytes: 123456789, atMs: 3 }, { phase: 'done', loadedBytes: 123456789, totalBytes: 123456789, atMs: 8120 }] } },
    async run(host, { model }, { signal, onProgress }) {
      const m = await findModel(host, model);
      requireTier(m);
      checkAbort(signal);
      const t0 = performance.now();
      /** @type {Record<string, unknown>[]} */
      const progress = [];
      let lastPhase = '', lastPct = -1;
      await host.install(m.id, (p) => {
        const pct = p.totalBytes ? Math.floor((p.loadedBytes / p.totalBytes) * 10) : 0;
        const row = { phase: p.phase, loadedBytes: p.loadedBytes, totalBytes: p.totalBytes, atMs: Math.round(performance.now() - t0) };
        onProgress?.(row);
        if (p.phase !== lastPhase || pct !== lastPct) { progress.push(row); lastPhase = p.phase; lastPct = pct; }
      });
      const res = await host.resources();
      return { ok: true, model: m.id, tier: m.activeTier, downloadBytes: m.downloadBytes, storageBytes: res.storage.perModel[m.id] ?? null,
        alreadyInstalled: m.installed, ms: Math.round(performance.now() - t0), progress };
    },
  },
  {
    name: 'speak',
    title: 'Generate speech audio',
    description: 'Synthesize speech from text entirely in this browser and return the encoded audio. One call is enough: the model is downloaded (first use only, 100-200 MB, then cached) and loaded on demand. Long text is fine (chunked internally). Delivery: "inline" puts base64 audio in the result (default when the audio is under 1 MB); "download" saves a file named <model>-<voice>-<sha256[0:12]>.<ext> to the browser\'s download folder and returns the filename (default for larger audio); "url" returns a blob: URL usable inside this page only. Always returns sha256 of the audio bytes so a saved file can be verified. Same text + seed + voice + format on the same tier gives byte-identical audio.',
    inputSchema: {
      type: 'object',
      properties: {
        model: modelProp,
        text: { type: 'string', minLength: 1, maxLength: MAX_TEXT_CHARS, description: 'Text to speak, in a language the model lists. Up to ' + MAX_TEXT_CHARS + ' characters.' },
        voice: { type: 'string', description: 'Voice id from list_models for this model. Default: the model\'s first voice.' },
        format: { type: 'string', enum: ['wav', 'opus', 'pcm'], default: 'wav', description: 'wav = 16-bit PCM WAV; opus = Ogg Opus (much smaller); pcm = raw samples, no header.' },
        seed: { type: 'integer', minimum: 0, maximum: 4294967295, description: 'Fixes sampling noise for reproducible output.' },
        delivery: { type: 'string', enum: ['inline', 'download', 'url'], description: 'How to return the audio. Default: inline if the audio is under 1 MB, else download.' },
      },
      required: ['model', 'text'],
      additionalProperties: false,
    },
    outputSchema: out({
      model: { type: 'string' }, voice: { type: 'string' }, format: { type: 'string' }, mimeType: { type: 'string' },
      delivery: { type: 'string', enum: ['inline', 'download', 'url'] },
      base64: { type: 'string', description: 'Audio bytes, base64 (delivery "inline" only).' },
      filename: { type: 'string', description: 'Download filename (always set; the saved file has this name for delivery "download").' },
      url: { type: 'string', description: 'blob: URL valid while this page is open (delivery "url" only).' },
      sha256: { type: 'string', description: 'Lowercase hex SHA-256 of the audio bytes.' },
      bytes: { type: 'integer' }, durationMs: { type: 'number' }, sampleRate: { type: 'integer' },
      tier: { type: 'string', enum: ['gpu', 'wasm', 'stock'] },
      timings: { type: 'object', properties: { totalMs: { type: 'number' }, firstAudioMs: { type: 'number' }, loadMs: { type: 'number' }, callMs: { type: 'number', description: 'Wall time of this tool call, including any install.' } } },
    }, ['model', 'voice', 'format', 'mimeType', 'delivery', 'filename', 'sha256', 'bytes', 'durationMs', 'sampleRate', 'tier', 'timings']),
    annotations: {},
    example: {
      args: { model: 'indus-pocket', text: 'Namaste! Your order has shipped.', voice: 'inaya', format: 'opus', seed: 7, delivery: 'download' },
      result: { ok: true, model: 'indus-pocket', voice: 'inaya', format: 'opus', mimeType: 'audio/ogg; codecs=opus', delivery: 'download', filename: 'indus-pocket-inaya-3f2a9c01b7de.opus', sha256: '3f2a9c01b7de...', bytes: 18342, durationMs: 2480, sampleRate: 24000, tier: 'gpu', timings: { totalMs: 610, firstAudioMs: 240, loadMs: 0, callMs: 640 } },
    },
    async run(host, args, { signal, onProgress }) {
      const m = await findModel(host, args.model);
      requireTier(m);
      const voice = args.voice ?? m.voices[0]?.id;
      if (!m.voices.some((v) => v.id === voice)) {
        throw new ToolFailure('unknown_voice', 'Model "' + m.id + '" has no voice "' + voice + '".', { hint: 'Omit voice for the default, or use one of valid.', valid: m.voices.map((v) => v.id) });
      }
      if (!args.text.trim()) throw new ToolFailure('invalid_input', 'text is blank.', { hint: 'Pass the words to speak.' });
      const format = args.format ?? 'wav';
      checkAbort(signal);
      const t0 = performance.now();
      const off = onProgress ? host.on((e) => { if (e.type === 'install-progress' && e.progress.modelId === m.id) onProgress({ ...e.progress }); }) : null;
      let r;
      try {
        r = await host.speak({ model: m.id, text: args.text, voice, format, seed: args.seed, signal });
      } finally { off?.(); }
      checkAbort(signal);
      const filename = audioFilename(r, format);
      const delivery = args.delivery ?? (r.bytes <= INLINE_LIMIT_BYTES ? 'inline' : 'download');
      lastAudio = { result: r, filename };
      for (const fn of audioListeners) fn(lastAudio);
      /** @type {Record<string, unknown>} */
      const res = {
        ok: true, model: r.model, voice: r.voice, format, mimeType: r.mimeType, delivery, filename,
        sha256: r.sha256, bytes: r.bytes, durationMs: r.durationMs, sampleRate: r.sampleRate, tier: r.tier,
        timings: { ...r.timings, callMs: Math.round(performance.now() - t0) },
      };
      if (delivery === 'inline') res.base64 = toBase64(new Uint8Array(await r.blob.arrayBuffer()));
      else if (delivery === 'download') triggerDownload(r.blob, filename);
      else { const url = URL.createObjectURL(r.blob); blobUrls.set(url, r.blob); res.url = url; }
      return res;
    },
  },
  {
    name: 'get_resources',
    title: 'Report memory and storage use',
    description: 'Report what the engine is costing the machine now: WebGPU and thread support, GPU bytes, WASM heap bytes, local storage per model, which models are loaded and on which tier, and whether a generation is running.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    outputSchema: out({ resources: resourcesOut }, ['resources']),
    annotations: { readOnlyHint: true },
    example: { args: {}, result: { ok: true, resources: { backend: { webgpu: true, adapter: 'apple m1', crossOriginIsolated: true, threads: 4 }, memory: { gpuBytes: 412000000, wasmHeapBytes: 67108864, jsHeapBytes: 21000000, agentBytes: null }, storage: { usedBytes: 123456789, quotaBytes: 60000000000, perModel: { 'indus-pocket': 123456789 } }, loaded: [{ model: 'indus-pocket', tier: 'gpu', gpuBytes: 412000000, wasmHeapBytes: 0, idleMs: 1200 }], busy: false } } },
    async run(host) { return { ok: true, resources: await host.resources() }; },
  },
  {
    name: 'unload_model',
    title: 'Free a model\'s memory',
    description: 'Free all memory held for a model (GPU buffers, WASM heaps, workers). Files stay installed, so the next speak reloads it without downloading. Omit model to unload everything.',
    inputSchema: { type: 'object', properties: { model: { ...modelProp, description: 'Model id to unload. Omit to unload all models.' } }, additionalProperties: false },
    outputSchema: out({
      unloaded: { type: 'array', items: { type: 'string' } },
      freed: { type: 'object', properties: { gpuBytes: { type: 'number' }, wasmHeapBytes: { type: 'number' } } },
      resources: resourcesOut,
    }, ['unloaded', 'freed', 'resources']),
    annotations: {},
    example: { args: { model: 'indus-pocket' }, result: { ok: true, unloaded: ['indus-pocket'], freed: { gpuBytes: 412000000, wasmHeapBytes: 0 }, resources: { '...': 'as get_resources' } } },
    async run(host, { model }) {
      if (model !== undefined) await findModel(host, model);
      const before = await host.resources();
      await host.unload(model);
      const after = await host.resources();
      return {
        ok: true,
        unloaded: before.loaded.map((l) => l.model).filter((id) => model === undefined || id === model),
        freed: { gpuBytes: before.memory.gpuBytes - after.memory.gpuBytes, wasmHeapBytes: before.memory.wasmHeapBytes - after.memory.wasmHeapBytes },
        resources: after,
      };
    },
  },
  {
    name: 'uninstall_model',
    title: 'Delete a model\'s files',
    description: 'Unload a model and delete its downloaded files from local storage. The next speak with it downloads 100-200 MB again.',
    inputSchema: { type: 'object', properties: { model: modelProp }, required: ['model'], additionalProperties: false },
    outputSchema: out({ model: { type: 'string' }, freedStorageBytes: { type: 'number' }, storageUsedBytes: { type: 'number' } }, ['model', 'freedStorageBytes']),
    annotations: {},
    example: { args: { model: 'indus-pocket' }, result: { ok: true, model: 'indus-pocket', freedStorageBytes: 123456789, storageUsedBytes: 0 } },
    async run(host, { model }) {
      const m = await findModel(host, model);
      const before = await host.resources();
      await host.unload(m.id);
      await host.uninstall(m.id);
      const after = await host.resources();
      return { ok: true, model: m.id, freedStorageBytes: Math.max(0, before.storage.usedBytes - after.storage.usedBytes), storageUsedBytes: after.storage.usedBytes };
    },
  },
];

export const TOOL_NAMES = TOOLS.map((t) => t.name);

// ---- input validation (the JSON Schema subset the tool schemas use) ----

/** @param {any} schema @param {unknown} value @param {string} path @returns {string | null} */
function check(schema, value, path) {
  const types = [].concat(schema.type ?? []);
  const kind = value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value;
  const ok = !types.length || types.some((t) => t === kind || (t === 'integer' && Number.isInteger(value)) || (t === 'number' && kind === 'number' && Number.isFinite(value)));
  if (!ok) return path + ' must be ' + types.join(' or ') + ', got ' + kind;
  if (schema.enum && !schema.enum.includes(value)) return path + ' must be one of ' + schema.enum.map((/** @type {unknown} */ e) => JSON.stringify(e)).join(', ');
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

/** @param {ToolDef} tool @param {unknown} args @returns {ToolError | null} */
export function validate(tool, args) {
  const s = tool.inputSchema;
  const props = s.properties ?? {};
  if (args === undefined || args === null) args = {};
  if (typeof args !== 'object' || Array.isArray(args)) return fail('invalid_input', 'Arguments must be a JSON object.', { hint: 'Pass e.g. ' + JSON.stringify(tool.example.args) });
  const a = /** @type {Record<string, unknown>} */ (args);
  for (const k of Object.keys(a)) {
    if (!(k in props) && s.additionalProperties === false) return fail('invalid_input', 'Unknown argument "' + k + '" for ' + tool.name + '.', { valid: Object.keys(props) });
  }
  for (const k of s.required ?? []) if (a[k] === undefined) return fail('invalid_input', 'Missing required argument "' + k + '".', { hint: props[k]?.description, valid: props[k]?.enum });
  for (const [k, v] of Object.entries(a)) {
    if (v === undefined) continue;
    const msg = check(props[k], v, k);
    if (msg) return fail('invalid_input', msg + '.', { hint: props[k]?.description, valid: props[k]?.enum });
  }
  return null;
}

/** @param {string} code @param {string} message @param {{ hint?: string, valid?: unknown[] }} [extra] @returns {ToolError} */
function fail(code, message, extra = {}) {
  /** @type {ToolErrorBody} */
  const error = { code, message };
  if (extra.hint) error.hint = extra.hint;
  if (extra.valid) error.valid = extra.valid;
  return { ok: false, error };
}

/**
 * Run one tool by name. Resolves to the tool's JSON result; failures resolve { ok: false, error }.
 * @param {() => Promise<TtsHost>} getHost
 * @param {string} name
 * @param {unknown} args
 * @param {CallContext} [ctx]
 * @returns {Promise<Record<string, unknown>>}
 */
export async function callTool(getHost, name, args, ctx = {}) {
  const tool = TOOLS.find((t) => t.name === name);
  if (!tool) return fail('unknown_tool', 'No tool "' + name + '".', { valid: TOOL_NAMES });
  const bad = validate(tool, args);
  if (bad) return bad;
  try {
    checkAbort(ctx.signal);
    const host = await getHost();
    return await tool.run(host, args ?? {}, ctx);
  } catch (e) {
    if (e instanceof ToolFailure) return fail(e.code, e.message, { hint: e.hint, valid: e.valid });
    const err = /** @type {Error} */ (e);
    if (err?.name === 'AbortError' || ctx.signal?.aborted) return fail('aborted', 'The call was cancelled.');
    return fail('host_error', String(err?.message ?? err), { hint: 'Check get_resources; retry once; if it repeats, try another model or format.' });
  }
}
