// Page drivers: how to load / generate / unload on a given app.
//  proto: the research prototype (app/, window.__tts); unload = terminate its engine worker (recorded by an init-script hook).
//  host:  the product (tts-engine/, window.ttsEngine per src/contract.d.ts).
import { readFileSync } from 'node:fs';
const pool = JSON.parse(readFileSync(new URL('./script-pool.json', import.meta.url), 'utf8'));
export const SEEDS = [1051, 2047, 3089];
/** The climb's frozen 30 s script (same shuffle as app/bench/lib/script.mjs). */
export function buildScript(seed, lang = 'all') {
  const s = lang === 'all' ? [...pool] : [...pool.filter((x) => x.language === lang), ...pool.filter((x) => x.language === lang)]; let state = seed >>> 0;
  for (let i = s.length - 1; i > 0; i--) { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; const j = (state >>> 0) % (i + 1); [s[i], s[j]] = [s[j], s[i]]; }
  return { seed, text: s.map((x) => x.text).join(' ') };
}
const VOICES = { 'indus-pocket-gpu': 'inaya', 'indus-pocket-v2': 'inaya', 'indus-pocket': 'inaya', supertonic: 'F1', kokoro: 'hf_alpha' };
const PCM_ENGINES = new Set(['indus-pocket-gpu', 'indus-pocket-v2', 'indus-pocket-compiled']);

const workerHook = () => {
  const W = window.Worker; window.__fpWorkers = [];
  window.Worker = class extends W { constructor(...a) { super(...a); window.__fpWorkers.push(this); } };
};

export function protoDriver(cfg) {
  const load = { engine: cfg.engine, backend: cfg.backend, threads: cfg.threads, voice: cfg.voice ?? VOICES[cfg.engine], ...(cfg.engineOpts ?? {}) };
  const pcm = PCM_ENGINES.has(cfg.engine);
  return {
    kind: 'proto', path: '/?nosw=1', loadOptions: load,
    async prepare(page) { await page.addInitScript(workerHook); },
    async ready(page) { await page.waitForFunction(() => window.__tts?.ready, null, { timeout: 60000 }); await page.evaluate(() => window.__tts.ready); },
    /** proto has no separate install: a load fills the Cache API; a page reload then gives "installed, not loaded". */
    async install(page) { await page.evaluate((o) => window.__tts.load(o), load); await this.unload(page); await page.reload(); await this.ready(page); },
    async load(page) { const info = await page.evaluate((o) => window.__tts.load(o), load); return { engine: info.engine, backend: info.backend, threads: info.threads, loadMs: Math.round(info.loadMs), fallback: info.fallback ?? null, cold: info.cold ?? null, variant: info.variant }; },
    async generate(page, { text, seed, keep = false }) {
      if (pcm) return page.evaluate(async ({ o, keep }) => {
        const r = await window.__tts.generate(o); const a = r.audio;
        const sha = [...new Uint8Array(await crypto.subtle.digest('SHA-256', a.buffer))].map((b) => b.toString(16).padStart(2, '0')).join('');
        window.__fpPcm = keep ? a : null;
        return { wallMs: r.wallMs, firstAudioMs: r.firstAudioMs, samples: a.length, sampleRate: r.sampleRate, audioMs: a.length * 1000 / r.sampleRate, pcmSha256: sha, gpuBytes: r.prof?.gpuBytes ?? null, gpuPeakBytes: r.prof?.gpuPeakBytes ?? null };
      }, { o: { ...load, text, seed, benchmark: true }, keep });
      return page.evaluate(async (o) => { const m = await window.__tts.generate(o); return { wallMs: m.genMs, firstAudioMs: m.firstAudioMs, audioMs: m.durationMs, sampleRate: m.sampleRate, wavSha256: m.sha256 }; },
        { ...load, text, seed, format: 'wav', inline: false });
    },
    async pcm(page) {
      const b64 = await page.evaluate(() => { const u = new Uint8Array(window.__fpPcm.buffer); let s = ''; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000)); window.__fpPcm = null; return btoa(s); });
      return Buffer.from(b64, 'base64');
    },
    async unload(page) { await page.evaluate(() => { for (const w of window.__fpWorkers) w.terminate(); window.__fpWorkers.length = 0; }); },
    async resources() { return null; },
  };
}

/** lab: bench/footprint/lab (engines from public/engine, files in OPFS, release policy in cfg.engineOpts.policy). */
export function labDriver(cfg) {
  const { policy, sessionOptions, ...engineOpts } = cfg.engineOpts ?? {};
  const c = { tier: cfg.tier ?? (cfg.backend === 'wasm' ? 'wasm' : 'gpu'), threads: cfg.threads, policy: policy ?? {}, sessionOptions, engineOpts };
  return {
    kind: 'lab', path: '/', loadOptions: c,
    async prepare() {},
    async ready(page) { await page.waitForFunction(() => window.__fp?.ready, null, { timeout: 60000 }); },
    async install(page) { return page.evaluate((c) => window.__fp.install(c), c); },
    async load(page) { const i = await page.evaluate((c) => window.__fp.load(c), c); return { engine: i.engine, tier: i.tier, loadMs: Math.round(i.loadMs), cold: i.cold ?? null }; },
    async generate(page, { text, seed, keep = false }) {
      return page.evaluate(async ({ text, seed, keep }) => {
        const r = await window.__fp.generate({ text, seed, keep });
        window.__fpPcm = keep ? r.audio : null; delete r.audio; return r;
      }, { text, seed, keep });
    },
    async pcm(page) {
      const b64 = await page.evaluate(() => { const u = new Uint8Array(window.__fpPcm.buffer); let s = ''; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000)); window.__fpPcm = null; return btoa(s); });
      return Buffer.from(b64, 'base64');
    },
    async unload(page) { await page.evaluate(() => window.__fp.unload()); },
    async resources(page) { return page.evaluate(async () => ({ ...(await window.__fp.resources()), storage: await window.__fp.storage() })); },
  };
}

export const MODELS = { indus: 'sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8', kokoro: 'onnx-community/Kokoro-82M-v1.0-ONNX', supertonic: 'Supertone/supertonic-3' };
const HOST_VOICES = { [MODELS.kokoro]: 'hf_alpha', [MODELS.supertonic]: 'F1' }; // as the prototype baselines

/** host: the product (Vite build in dist/, or SITE=<dir>), driven the way an agent drives it, in one of three modes:
 *   ui   /        the human UI is mounted; the agent calls window.ttsEngineTools (same handlers as WebMCP)
 *   js   /?ui=0   no UI bundle; window.ttsEngineTools
 *   url  /?tool=  every call is a page load in URL mode; the result is read from #tool-result
 *  cfg.engineOpts.releaseAfterMs is passed on load and speak (undefined = the host default, 5000; 0 = kept resident). */
export function hostDriver(cfg) {
  const model = MODELS[cfg.model] ?? cfg.model ?? MODELS.indus;
  const mode = cfg.mode ?? 'js';
  const { releaseAfterMs, urlGapMs } = cfg.engineOpts ?? {}; // urlGapMs: URL mode only, a pause before each speak (an agent's think time)
  const rel = releaseAfterMs === undefined ? {} : { releaseAfterMs };
  const voice = HOST_VOICES[model];
  const urlOf = (tool, args) => '/?' + new URLSearchParams({ tool, ...Object.fromEntries(Object.entries(args).filter(([, v]) => v !== undefined).map(([k, v]) => [k, String(v)])) });
  let base = '';
  const toolPage = async (page, tool, args) => {
    await page.goto(base + urlOf(tool, args));
    await page.waitForFunction(() => ['done', 'error'].includes(document.documentElement.dataset.toolState), null, { timeout: 15 * 60000, polling: 100 });
    const res = await page.evaluate(() => { const r = JSON.parse(document.getElementById('tool-result').textContent); if (r.base64) r.base64 = r.base64.length; return r; });
    if (!res.ok) throw new Error(tool + ': ' + JSON.stringify(res.error));
    return res;
  };
  const call = async (page, tool, args) => {
    if (mode === 'url') return toolPage(page, tool, args);
    const res = await page.evaluate(async ({ tool, args }) => { const r = await window.ttsEngineTools.call(tool, args); if (r.base64) r.base64 = r.base64.length; return r; }, { tool, args });
    if (!res.ok) throw new Error(tool + ': ' + JSON.stringify(res.error));
    return res;
  };
  return {
    kind: 'host', mode, model, path: mode === 'ui' ? '/' : mode === 'js' ? '/?ui=0' : urlOf('list_models', {}), loadOptions: { model, mode, ...rel },
    async prepare(page) { base = new URL(page.url() === 'about:blank' ? 'http://x/' : page.url()).origin; },
    async ready(page) {
      base = new URL(page.url()).origin;
      if (mode === 'url') { await page.waitForFunction(() => ['done', 'error'].includes(document.documentElement.dataset.toolState), null, { timeout: 60000 }); return; }
      await page.waitForFunction(() => window.ttsEngineTools, null, { timeout: 60000 });
      await page.evaluate(() => window.ttsEngineTools.ready);
      if (mode === 'ui') await page.waitForFunction(() => document.getElementById('root')?.childElementCount > 0, null, { timeout: 60000 });
    },
    async install(page) { return call(page, 'install_model', { model }); },
    async load(page) {
      let r;
      try { r = await call(page, 'load_model', { model, ...rel }); }
      catch (e) { // a build from before load_model existed: the host's load() (js/ui), or one short speak (url)
        if (!/unknown_tool/.test(e.message)) throw e;
        const t0 = Date.now();
        if (mode === 'url') { const s = await call(page, 'speak', { model, text: 'Hello.', format: 'pcm', delivery: 'url', ...(voice ? { voice } : {}) }); r = { loadMs: s.timings.loadMs, tier: s.tier }; }
        else { await page.evaluate((m) => window.ttsEngine.load(m), model); r = { loadMs: Date.now() - t0, tier: null }; }
      }
      return { loadMs: r.loadMs, tier: r.tier, releaseAfterMs: r.releaseAfterMs, engine: model + '@' + r.tier };
    },
    async generate(page, { text, seed }) {
      // inline: the agent gets the bytes and the page keeps nothing (delivery url would pin a blob per call in the browser process)
      if (mode === 'url' && urlGapMs) await new Promise((res) => setTimeout(res, urlGapMs));
      const r = await call(page, 'speak', { model, text, seed, format: 'pcm', delivery: 'inline', ...(voice ? { voice } : {}), ...rel });
      delete r.base64;
      const t = r.timings;
      // URL mode: every call is a fresh page that loads the model first; wallMs is the generation alone, the load is reloadMs.
      const reloadMs = (t.reload ?? t.loadMs > 0) || mode === 'url' ? Math.round(t.loadMs) : 0; // builds before timings.reload: any load
      return { wallMs: t.totalMs - t.loadMs, callMs: t.callMs, firstAudioMs: t.firstAudioMs, audioMs: r.durationMs, sampleRate: r.sampleRate, tier: r.tier,
        pcmSha256: r.sha256, reloadMs, reload: !!t.reload, loadMs: t.loadMs };
    },
    async pcm() { throw new Error('host driver: --save-pcm is not supported (compare sha256 instead)'); },
    async unload(page) { if (mode === 'url') await toolPage(page, 'unload_model', {}); else await call(page, 'unload_model', {}); },
    async resources(page) {
      const r = await page.evaluate(() => window.ttsEngine?.resources() ?? null);
      return r && { ...r, storage: { ...r.storage, usage: r.storage.usedBytes, quota: r.storage.quotaBytes } };
    },
  };
}
