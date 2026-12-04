// @ts-check
// Mock TtsHost (selected with ?mock=1): implements src/contract.d.ts with a synthetic tone, so the agent layer
// and UI can be built and tested without model files. Formats: wav and pcm (opus is rejected: no encoder here).

/** @typedef {import('../../src/contract').TtsHost} TtsHost */
/** @typedef {import('../../src/contract').ModelInfo} ModelInfo */
/** @typedef {import('../../src/contract').HostEvent} HostEvent */

const MODELS = [
  { id: 'mock-tone', name: 'Mock tone', description: 'Synthetic sine tone, one beep per word. For testing the agent layer.', languages: ['en', 'hi'],
    voices: [{ id: 'low', name: 'Low (220 Hz)', languages: ['en', 'hi'] }, { id: 'high', name: 'High (440 Hz)', languages: ['en', 'hi'] }],
    sampleRate: 24000, license: { name: 'CC0-1.0', url: 'https://creativecommons.org/publicdomain/zero/1.0/', attribution: 'Generated in the page; no model.' },
    tiers: /** @type {const} */ (['wasm']), downloadBytes: 4_000_000 },
];
const FREQ = { low: 220, high: 440 };
const KEY = 'tts-mock-installed';

/** @param {Uint8Array} b */
const hex = async (b) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', /** @type {BufferSource} */ (b)))].map((x) => x.toString(16).padStart(2, '0')).join('');

/** @param {Int16Array} pcm @param {number} rate */
function wav(pcm, rate) {
  const buf = new ArrayBuffer(44 + pcm.byteLength), v = new DataView(buf);
  const str = (/** @type {number} */ o, /** @type {string} */ s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + pcm.byteLength, true); str(8, 'WAVE'); str(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true);
  v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, 'data'); v.setUint32(40, pcm.byteLength, true);
  new Int16Array(buf, 44).set(pcm);
  return new Uint8Array(buf);
}

/** @param {Record<string, unknown>} [_options] @returns {TtsHost} */
export function createHost(_options = {}) {
  const installed = new Set(JSON.parse(localStorage.getItem(KEY) ?? '[]'));
  /** @type {Map<string, number>} */
  const loaded = new Map(); // model -> last use
  /** @type {Set<(e: HostEvent) => void>} */
  const listeners = new Set();
  /** @param {HostEvent} e */
  const emit = (e) => { for (const l of listeners) l(e); };
  let queue = Promise.resolve();
  let busy = false;
  const save = () => localStorage.setItem(KEY, JSON.stringify([...installed]));
  const find = (/** @type {string} */ id) => { const m = MODELS.find((x) => x.id === id); if (!m) throw new Error('unknown model ' + id); return m; };

  /** @type {TtsHost} */
  const host = {
    version: 'mock-0.1',
    async listModels() {
      return MODELS.map((m) => /** @type {ModelInfo} */ ({ ...m, tiers: [...m.tiers], activeTier: 'wasm', installed: installed.has(m.id), loaded: loaded.has(m.id) }));
    },
    async install(id, onProgress) {
      const m = find(id);
      if (installed.has(id)) { onProgress?.({ modelId: id, phase: 'done', loadedBytes: m.downloadBytes, totalBytes: m.downloadBytes }); return; }
      emit({ type: 'state', model: id, state: 'installing' });
      for (let i = 0; i <= 4; i++) {
        const p = { modelId: id, phase: /** @type {const} */ ('download'), loadedBytes: (m.downloadBytes * i) / 4, totalBytes: m.downloadBytes };
        onProgress?.(p); emit({ type: 'install-progress', progress: p });
        await new Promise((r) => setTimeout(r, 40));
      }
      const done = { modelId: id, phase: /** @type {const} */ ('done'), loadedBytes: m.downloadBytes, totalBytes: m.downloadBytes };
      onProgress?.(done); emit({ type: 'install-progress', progress: done });
      installed.add(id); save();
      emit({ type: 'state', model: id, state: 'installed' });
    },
    async uninstall(id) { find(id); loaded.delete(id); installed.delete(id); save(); emit({ type: 'state', model: id, state: 'unloaded' }); },
    async load(id) {
      find(id);
      if (!installed.has(id)) await host.install(id);
      if (!loaded.has(id)) { emit({ type: 'state', model: id, state: 'loading' }); await new Promise((r) => setTimeout(r, 30)); }
      loaded.set(id, performance.now());
      emit({ type: 'state', model: id, state: 'ready' });
    },
    async unload(id) {
      for (const k of [...loaded.keys()]) if (!id || k === id) { loaded.delete(k); emit({ type: 'state', model: k, state: 'unloaded' }); }
    },
    speak(req) {
      const run = async () => {
        const m = find(req.model);
        const voice = req.voice ?? m.voices[0].id;
        if (!m.voices.some((v) => v.id === voice)) throw new Error('unknown voice ' + voice);
        const format = req.format ?? 'wav';
        if (format === 'opus') throw new Error('the mock host encodes wav and pcm only');
        const t0 = performance.now();
        const wasLoaded = loaded.has(m.id);
        await host.load(m.id);
        const loadMs = wasLoaded ? 0 : performance.now() - t0;
        busy = true; emit({ type: 'state', model: m.id, state: 'speaking' });
        try {
          const words = req.text.trim().split(/\s+/);
          const rate = m.sampleRate, wordLen = Math.round(rate * 0.28), gap = Math.round(rate * 0.07);
          const pcm = new Int16Array(words.length * (wordLen + gap));
          let s = (req.seed ?? 1) >>> 0 || 1;
          const f = FREQ[/** @type {'low'} */ (voice)] ?? 330;
          for (let w = 0; w < words.length; w++) {
            if (req.signal?.aborted) throw new DOMException('aborted', 'AbortError');
            const base = w * (wordLen + gap), fw = f * (1 + (words[w].length % 5) * 0.06);
            for (let i = 0; i < wordLen; i++) {
              s ^= s << 13; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
              const env = Math.sin((Math.PI * i) / wordLen);
              pcm[base + i] = Math.round(9000 * env * Math.sin((2 * Math.PI * fw * i) / rate) + ((s / 4294967296) - 0.5) * 300);
            }
          }
          const bytes = format === 'pcm' ? new Uint8Array(pcm.buffer) : wav(pcm, rate);
          const mimeType = format === 'pcm' ? 'audio/L16;rate=' + rate + ';channels=1' : 'audio/wav';
          const totalMs = performance.now() - t0;
          loaded.set(m.id, performance.now());
          return { blob: new Blob([/** @type {BlobPart} */ (bytes)], { type: mimeType }), mimeType, sampleRate: rate, durationMs: (pcm.length / rate) * 1000,
            bytes: bytes.length, sha256: await hex(bytes), model: m.id, voice, tier: /** @type {const} */ ('wasm'),
            timings: { totalMs, firstAudioMs: Math.min(totalMs, loadMs + 5), loadMs } };
        } finally { busy = false; emit({ type: 'state', model: m.id, state: 'ready' }); }
      };
      const p = queue.then(run, run);
      queue = p.then(() => {}, () => {});
      return p;
    },
    async resources() {
      const est = await navigator.storage?.estimate?.().catch(() => null);
      const perModel = Object.fromEntries([...installed].map((id) => [id, find(id).downloadBytes]));
      const now = performance.now();
      const loadedRows = [...loaded].map(([model, at]) => ({ model, tier: /** @type {const} */ ('wasm'), gpuBytes: 0, wasmHeapBytes: 8 << 20, idleMs: Math.round(now - at) }));
      const mem = /** @type {any} */ (performance).memory;
      const gpu = /** @type {any} */ (navigator).gpu;
      const adapter = gpu ? await gpu.requestAdapter().catch(() => null) : null;
      return {
        backend: { webgpu: !!adapter, adapter: adapter?.info?.description || adapter?.info?.vendor || null, crossOriginIsolated: self.crossOriginIsolated, threads: navigator.hardwareConcurrency },
        memory: { gpuBytes: 0, wasmHeapBytes: loadedRows.length * (8 << 20), jsHeapBytes: mem?.usedJSHeapSize ?? null, agentBytes: null },
        storage: { usedBytes: Object.values(perModel).reduce((a, b) => a + b, 0), quotaBytes: est?.quota ?? 0, perModel },
        loaded: loadedRows, busy,
      };
    },
    on(l) { listeners.add(l); return () => listeners.delete(l); },
  };
  return host;
}
