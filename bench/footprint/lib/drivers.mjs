// Page drivers: how to load / generate / unload on a given app.
//  proto: the research prototype (app/, window.__tts); unload = terminate its engine worker (recorded by an init-script hook).
//  host:  the product (tts-engine/, window.ttsEngine per src/contract.d.ts).
import { readFileSync } from 'node:fs';
const pool = JSON.parse(readFileSync(new URL('./script-pool.json', import.meta.url), 'utf8'));
export const SEEDS = [1051, 2047, 3089];
/** The climb's frozen 30 s script (same shuffle as app/bench/lib/script.mjs). */
export function buildScript(seed) {
  const s = [...pool]; let state = seed >>> 0;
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

export function hostDriver(cfg) {
  const model = cfg.model ?? 'indus-pocket';
  const opts = cfg.engineOpts ?? {};
  return {
    kind: 'host', path: cfg.path ?? '/', loadOptions: { model, tier: cfg.tier, ...opts },
    async prepare(page) {
      // Tier / low-memory selection is passed to the host through localStorage (read by the host at boot) and the URL.
      await page.addInitScript((o) => { try { localStorage.setItem('tts-engine:bench', JSON.stringify(o)); } catch {} }, { tier: cfg.tier, ...opts });
    },
    async ready(page) { await page.waitForFunction(() => window.ttsEngine, null, { timeout: 60000 }); },
    async install(page) { await page.evaluate((m) => window.ttsEngine.install(m), model); },
    async load(page) { const t = Date.now(); await page.evaluate((m) => window.ttsEngine.load(m), model); return { loadMs: Date.now() - t, models: await page.evaluate(() => window.ttsEngine.listModels()) .then((l) => l.filter((m) => m.loaded).map((m) => ({ id: m.id, activeTier: m.activeTier }))) }; },
    async generate(page, { text, seed, keep = false }) {
      return page.evaluate(async ({ model, text, seed, keep }) => {
        const r = await window.ttsEngine.speak({ model, text, seed, format: 'pcm' });
        const buf = await r.blob.arrayBuffer();
        const sha = [...new Uint8Array(await crypto.subtle.digest('SHA-256', buf))].map((b) => b.toString(16).padStart(2, '0')).join('');
        window.__fpPcm = keep ? new Uint8Array(buf) : null;
        return { wallMs: r.timings.totalMs, firstAudioMs: r.timings.firstAudioMs, audioMs: r.durationMs, sampleRate: r.sampleRate, tier: r.tier, pcmSha256: sha, blobSha256: r.sha256, mime: r.mimeType };
      }, { model, text, seed, keep });
    },
    async pcm(page) {
      const b64 = await page.evaluate(() => { const u = window.__fpPcm; let s = ''; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000)); window.__fpPcm = null; return btoa(s); });
      return Buffer.from(b64, 'base64');
    },
    async unload(page) { await page.evaluate(() => window.ttsEngine.unload()); },
    async resources(page) { return page.evaluate(() => window.ttsEngine.resources()); },
  };
}
