// @ts-check
// Engine host: implements TtsHost (src/contract.d.ts). Model-agnostic: everything model-specific comes from
// public/registry.json (files, tiers, requirements) and the adapter module the registry names.
// One worker per loaded model (engine/host-worker.js); all generation requests run one at a time.
import { Store, sha256Hex } from './store.js';

/** @typedef {import('../../src/contract').TtsHost} TtsHost */
/** @typedef {import('../../src/contract').Tier} Tier */
/** @typedef {import('../../src/contract').ModelInfo} ModelInfo */
/** @typedef {import('../../src/contract').InstallProgress} InstallProgress */
/** @typedef {import('../../src/contract').SpeakRequest} SpeakRequest */
/** @typedef {import('../../src/contract').SpeakResult} SpeakResult */
/** @typedef {import('../../src/contract').Resources} Resources */
/** @typedef {import('../../src/contract').HostEvent} HostEvent */
/** @typedef {import('./store.js').TierEntry} TierEntry */
/** @typedef {{ id: string, name: string, description: string, languages: string[], voices: {id: string, name: string, languages: string[]}[], sampleRate: number,
 *   license: { name: string, url: string, attribution: string }, adapter: string, tiers: (TierEntry & { runtimeBytes: number })[] }} RegistryModel */

/**
 * @typedef {object} HostOptions
 * @property {string | URL} [registryUrl]   registry location; adapters, shards and runtime files resolve relative to it (default: ../registry.json from this module)
 * @property {number} [idleUnloadMs]        unload a model after this long without requests (default 60000; 0 disables)
 * @property {number} [threads]             WASM threads per model when cross-origin isolated (default min(4, hardwareConcurrency))
 * @property {Tier[]} [tiers]               tiers this host may use (default all); e.g. ['wasm', 'stock'] to keep off the GPU
 * @property {'opfs' | 'cache'} [storage]   preferred storage backend (default OPFS, falls back to Cache Storage)
 * @property {string | false} [serviceWorker]  service worker that keeps the app usable offline (default '/sw.js'; false = none)
 * @property {number} [agentMemoryTimeoutMs] how long resources() waits for measureUserAgentSpecificMemory (default 8000; 0 = skip)
 * @property {boolean} [verifyOnLoad]       re-hash every shard while loading (default false: shards are hashed at install)
 */

export const VERSION = '0.1.0';
const RUNTIME_CACHE = 'tts-engine-runtime';
const SHELL_CACHE = 'tts-engine-shell-v1'; // shared with sw.js
const abortError = () => new DOMException('The operation was aborted.', 'AbortError');

/** @param {HostOptions} [options] @returns {TtsHost & { probe(): Promise<any>, registry(): Promise<RegistryModel[]> }} */
export function createHost(options = {}) { return new Host(options); }

class Host {
  /** @param {HostOptions} o */
  constructor(o) {
    this.o = o;
    this.registryUrl = new URL(o.registryUrl ?? '../registry.json', typeof o.registryUrl === 'string' ? location.href : import.meta.url);
    this.idleUnloadMs = o.idleUnloadMs ?? 60000;
    /** @type {Set<(e: HostEvent) => void>} */ this.listeners = new Set();
    /** @type {Map<string, LoadedModel>} */ this.loaded = new Map();
    /** @type {Map<string, Promise<LoadedModel>>} */ this.loading = new Map();
    /** @type {Map<string, Promise<void>>} */ this.installing = new Map();
    /** @type {Promise<any>} */ this.queue = Promise.resolve();
    this.pending = 0;
    this.storeP = Store.open({ prefer: o.storage });
    /** @type {Promise<any> | null} */ this.probeP = null;
    /** @type {Promise<RegistryModel[]> | null} */ this.registryP = null;
    if (o.serviceWorker !== false && typeof navigator !== 'undefined' && navigator.serviceWorker) {
      navigator.serviceWorker.register(o.serviceWorker ?? new URL('sw.js', this.registryUrl).href).catch(() => {});
    }
  }

  get version() { return VERSION; }

  /** @param {HostEvent} e */
  emit(e) { for (const l of this.listeners) { try { l(e); } catch { /* a listener's bug is not ours */ } } }
  /** @param {(e: HostEvent) => void} listener */
  on(listener) { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; }
  /** @param {string} model @param {'installing' | 'installed' | 'loading' | 'ready' | 'speaking' | 'unloaded' | 'error'} state @param {string} [detail] */
  state(model, state, detail) { this.emit(detail === undefined ? { type: 'state', model, state } : { type: 'state', model, state, detail }); }

  registry() {
    this.registryP ??= (async () => {
      const r = await fetch(this.registryUrl, { cache: 'no-cache' });
      if (!r.ok) throw new Error('registry: HTTP ' + r.status);
      const j = await r.json();
      if (j.version !== 1 || !Array.isArray(j.models)) throw new Error('registry: unsupported format');
      return /** @type {RegistryModel[]} */ (j.models);
    })();
    this.registryP.catch(() => { this.registryP = null; });
    return this.registryP;
  }

  /** @param {string} id */
  async model(id) {
    const m = (await this.registry()).find((x) => x.id === id);
    if (!m) throw new Error('unknown model "' + id + '"; known: ' + (await this.registry()).map((x) => x.id).join(', '));
    return m;
  }

  /** What this browser can run. Creates (and destroys at once) a WebGPU device to prove device creation works. */
  probe() {
    this.probeP ??= (async () => {
      const isolated = !!globalThis.crossOriginIsolated;
      const threads = isolated ? Math.max(1, Math.min(this.o.threads ?? 4, navigator.hardwareConcurrency || 1)) : 1;
      let webgpu = false, adapter = null, features = /** @type {string[]} */ ([]), gpuError = null;
      const gpu = /** @type {any} */ (navigator).gpu;
      if (gpu) {
        try {
          const a = await gpu.requestAdapter({ powerPreference: 'high-performance' });
          if (!a) gpuError = 'no adapter';
          else if (a.info?.isFallbackAdapter) gpuError = 'software fallback adapter only';
          else {
            const d = await a.requestDevice();
            d.destroy();
            webgpu = true; features = [...a.features];
            adapter = [a.info?.vendor, a.info?.architecture, a.info?.description].filter(Boolean).join(' ') || 'unknown';
          }
        } catch (e) { gpuError = String(/** @type {any} */ (e)?.message ?? e); }
      } else gpuError = 'navigator.gpu missing';
      return { webgpu, adapter, features, gpuError, crossOriginIsolated: isolated, threads };
    })();
    return this.probeP;
  }

  /** @param {RegistryModel} m @returns {Promise<TierEntry & { runtimeBytes: number } | null>} */
  async activeTier(m) {
    const p = await this.probe();
    for (const t of m.tiers) {
      if (this.o.tiers && !this.o.tiers.includes(t.tier)) continue;
      const r = t.requires ?? {};
      if (r.webgpu && !p.webgpu) continue;
      if (r.webgpuFeatures && !r.webgpuFeatures.every((/** @type {string} */ f) => p.features.includes(f))) continue;
      if (r.crossOriginIsolated && !p.crossOriginIsolated) continue;
      return t;
    }
    return null;
  }

  /** @param {RegistryModel} m @param {TierEntry} t */
  async isInstalled(m, t) {
    const store = await this.storeP;
    const mk = await store.marker(m.id, t.tier);
    if (!mk) return false;
    const shards = t.files.flatMap((f) => f.shards);
    if (mk.shards.length !== shards.length || shards.some((s, i) => s.sha256 !== mk.shards[i])) return false; // registry changed since install
    for (const s of shards) if (!(await store.has(s))) return false;
    return true;
  }

  async listModels() {
    const out = /** @type {ModelInfo[]} */ ([]);
    for (const m of await this.registry()) {
      const t = await this.activeTier(m);
      out.push({
        id: m.id, name: m.name, description: m.description, languages: m.languages, voices: m.voices, sampleRate: m.sampleRate,
        license: m.license, tiers: m.tiers.map((x) => x.tier), activeTier: t ? t.tier : null,
        downloadBytes: t ? t.bytes + (t.runtimeBytes ?? 0) : 0,
        installed: t ? await this.isInstalled(m, t) : false, loaded: this.loaded.has(m.id),
      });
    }
    return out;
  }

  /** @param {string} modelId @param {(p: InstallProgress) => void} [onProgress] */
  install(modelId, onProgress) {
    let p = this.installing.get(modelId);
    if (!p) {
      p = this.doInstall(modelId, onProgress).finally(() => this.installing.delete(modelId));
      this.installing.set(modelId, p);
    } else if (onProgress) {
      const off = this.on((e) => { if (e.type === 'install-progress' && e.progress.modelId === modelId) onProgress(e.progress); });
      p.finally(off).catch(() => {});
    }
    return p;
  }

  /** @param {string} modelId @param {(p: InstallProgress) => void} [onProgress] */
  async doInstall(modelId, onProgress) {
    const m = await this.model(modelId), t = await this.activeTier(m);
    if (!t) throw new Error(modelId + ': no tier of this model runs in this browser');
    const store = await this.storeP;
    if (await this.isInstalled(m, t)) { await this.cacheRuntime(t); await this.cacheShell(); return; }
    this.state(modelId, 'installing', t.tier);
    try {
      const shards = t.files.flatMap((f) => f.shards);
      const totalBytes = t.bytes + (t.runtimeBytes ?? 0);
      let loadedBytes = 0, lastAt = 0;
      /** @param {'download' | 'verify' | 'done'} phase @param {boolean} [force] */
      const progress = (phase, force = false) => {
        const now = performance.now();
        if (!force && now - lastAt < 100) return;
        lastAt = now;
        /** @type {InstallProgress} */ const pr = { modelId, phase, loadedBytes: Math.min(loadedBytes, totalBytes), totalBytes };
        onProgress?.(pr);
        this.emit({ type: 'install-progress', progress: pr });
      };
      progress('download', true);
      const todo = [];
      for (const s of shards) { if (await store.has(s)) loadedBytes += s.bytes; else todo.push(s); } // resume: verified shards stay
      // Two shards in flight: enough to fill the pipe, bounded memory (two shard buffers).
      let next = 0;
      const base = new URL(t.base, this.registryUrl);
      const worker = async () => {
        while (next < todo.length) {
          const s = todo[next++];
          for (let attempt = 1; ; attempt++) {
            let got = 0;
            try {
              const r = await fetch(new URL(s.name, base), { cache: 'no-store' }); // no-store: never keep a second copy in the HTTP cache
              if (!r.ok || !r.body) throw new Error('HTTP ' + r.status);
              const buf = new Uint8Array(s.bytes), rd = r.body.getReader();
              for (;;) {
                const { value, done } = await rd.read();
                if (done) break;
                if (got + value.length > s.bytes) throw new Error('shard longer than the registry says');
                buf.set(value, got); got += value.length; loadedBytes += value.length; progress('download');
              }
              if (got !== s.bytes) throw new Error('shard shorter than the registry says');
              progress('verify', true);
              if ((await sha256Hex(buf)) !== s.sha256) throw new Error('sha256 mismatch');
              await store.put(s.sha256, buf);
              break;
            } catch (e) {
              loadedBytes -= got;
              if (attempt >= 3) throw new Error(modelId + ': shard ' + s.name + ': ' + /** @type {any} */ (e)?.message);
              await new Promise((r) => setTimeout(r, 500 * attempt));
            }
          }
        }
      };
      await Promise.all([worker(), worker()]);
      const rb = await this.cacheRuntime(t);
      loadedBytes += rb;
      await this.cacheShell();
      await store.mark({ model: modelId, tier: t.tier, bytes: t.bytes, shards: shards.map((s) => s.sha256), at: Date.now() });
      loadedBytes = totalBytes;
      progress('done', true);
      /** @type {any} */ (navigator.storage)?.persist?.().catch(() => {});
      this.state(modelId, 'installed', t.tier);
    } catch (e) {
      this.state(modelId, 'error', String(/** @type {any} */ (e)?.message ?? e));
      throw e;
    }
  }

  /** Puts the tier's code and runtime files (adapter module graph, ORT, phonemizer) in Cache Storage for offline use.
   *  @param {TierEntry} t @returns {Promise<number>} bytes fetched */
  async cacheRuntime(t) {
    if (typeof caches === 'undefined') return 0;
    const c = await caches.open(RUNTIME_CACHE);
    let bytes = 0;
    for (const p of t.runtime) {
      const url = new URL(p, this.registryUrl).href;
      if (await c.match(url)) continue;
      const r = await fetch(url, { cache: 'no-store' });
      if (!r.ok) throw new Error('runtime file ' + p + ': HTTP ' + r.status);
      const b = await r.blob(); bytes += b.size;
      await c.put(url, new Response(b, { headers: r.headers }));
    }
    return bytes;
  }

  /** Caches the page and the code it has loaded so far (same origin, never model shards) so a reload works offline,
   *  even when the service worker took control only after those files were first fetched. */
  async cacheShell() {
    if (typeof caches === 'undefined' || typeof document === 'undefined') return;
    const c = await caches.open(SHELL_CACHE), rt = await caches.open(RUNTIME_CACHE);
    const urls = new Set([location.href.split('#')[0], this.registryUrl.href, import.meta.url, new URL('./store.js', import.meta.url).href, new URL('sw.js', this.registryUrl).href]);
    for (const e of performance.getEntriesByType('resource')) urls.add(e.name.split('#')[0]);
    const modelsPath = new URL('models/', this.registryUrl).pathname;
    for (const u of urls) {
      const url = new URL(u);
      if (url.origin !== location.origin || url.pathname.startsWith(modelsPath) || url.pathname.startsWith('/__')) continue;
      if (await rt.match(u)) continue;
      try { const r = await fetch(u, { cache: 'no-cache' }); if (r.ok) await c.put(u, r); } catch { /* offline already: keep what is cached */ }
    }
  }

  /** @param {string} modelId */
  async uninstall(modelId) {
    const m = await this.model(modelId);
    await this.installing.get(modelId)?.catch(() => {});
    await this.unload(modelId);
    const store = await this.storeP;
    for (const t of m.tiers) await store.unmark(m.id, t.tier);
    // Garbage-collect blobs and runtime files nothing installed still needs.
    const keep = new Set(), keepRuntime = new Set();
    const reg = await this.registry();
    for (const mk of await store.markers()) {
      mk.shards.forEach((s) => keep.add(s));
      const t = reg.find((x) => x.id === mk.model)?.tiers.find((x) => x.tier === mk.tier);
      t?.runtime.forEach((p) => keepRuntime.add(new URL(p, this.registryUrl).href));
    }
    for (const [name] of await store.list()) if (!keep.has(name)) await store.remove(name);
    if (typeof caches !== 'undefined') {
      const c = await caches.open(RUNTIME_CACHE);
      for (const req of await c.keys()) if (!keepRuntime.has(req.url)) await c.delete(req);
    }
    this.state(modelId, 'unloaded', 'uninstalled');
  }

  /** @param {string} modelId */
  load(modelId) {
    const have = this.loaded.get(modelId);
    if (have) { have.touch(); return Promise.resolve(); }
    let p = this.loading.get(modelId);
    if (!p) {
      p = this.doLoad(modelId).finally(() => this.loading.delete(modelId));
      this.loading.set(modelId, p);
    }
    return p.then(() => {});
  }

  /** @param {string} modelId */
  async doLoad(modelId) {
    const m = await this.model(modelId), t = await this.activeTier(m);
    if (!t) throw new Error(modelId + ': no tier of this model runs in this browser');
    if (!(await this.isInstalled(m, t))) await this.install(modelId);
    const probe = await this.probe();
    this.state(modelId, 'loading', t.tier);
    const t0 = performance.now();
    const lm = new LoadedModel(this, m, t);
    try {
      const info = await lm.call({
        op: 'load', model: { id: m.id, voices: m.voices, sampleRate: m.sampleRate }, tier: t,
        adapterUrl: new URL(m.adapter, this.registryUrl).href, baseUrl: new URL('./', this.registryUrl).href,
        threads: probe.threads, storage: (await this.storeP).kind, verifyOnLoad: !!this.o.verifyOnLoad,
      });
      lm.info = info;
      lm.loadMs = performance.now() - t0;
    } catch (e) {
      lm.kill();
      this.state(modelId, 'error', String(/** @type {any} */ (e)?.message ?? e));
      throw e;
    }
    this.loaded.set(modelId, lm);
    lm.touch();
    this.state(modelId, 'ready', t.tier);
    return lm;
  }

  /** @param {string} [modelId] */
  async unload(modelId) {
    const ids = modelId ? [modelId] : [...new Set([...this.loaded.keys(), ...this.loading.keys()])];
    for (const id of ids) {
      await this.loading.get(id)?.catch(() => {});
      const lm = this.loaded.get(id);
      if (!lm) continue;
      this.loaded.delete(id);
      await lm.close();
      this.state(id, 'unloaded');
    }
  }

  /** @param {SpeakRequest} req @returns {Promise<SpeakResult>} */
  speak(req) {
    if (!req || typeof req.model !== 'string' || typeof req.text !== 'string') return Promise.reject(new TypeError('speak({ model, text }) needs a model id and text'));
    if (req.signal?.aborted) return Promise.reject(abortError());
    this.pending++;
    const run = this.queue.then(() => this.doSpeak(req));
    this.queue = run.catch(() => {}).finally(() => { this.pending--; });
    return run;
  }

  /** @param {SpeakRequest} req @returns {Promise<SpeakResult>} */
  async doSpeak(req) {
    const { signal } = req;
    if (signal?.aborted) throw abortError();
    const t0 = performance.now();
    const m = await this.model(req.model);
    const voice = req.voice ?? m.voices[0].id;
    if (!m.voices.some((v) => v.id === voice)) throw new Error(m.id + ': unknown voice "' + voice + '"; voices: ' + m.voices.map((v) => v.id).join(', '));
    const format = req.format ?? 'wav';
    if (!['wav', 'opus', 'pcm'].includes(format)) throw new Error('format must be wav, opus or pcm');
    if (!req.text.trim()) throw new Error('text is empty');
    const seed = req.seed ?? 0;
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new Error('seed must be an integer in [0, 2^32)');
    let loadMs = 0;
    if (!this.loaded.has(m.id)) {
      const tl = performance.now();
      await abortable(this.load(m.id), signal);
      loadMs = performance.now() - tl;
    }
    const lm = /** @type {LoadedModel} */ (this.loaded.get(m.id));
    lm.busy = true; lm.clearIdle();
    const tStart = performance.now();
    this.state(m.id, 'speaking');
    /** @type {any} */ let r;
    try {
      r = await lm.call({ op: 'speak', text: req.text, voice, seed, format }, signal);
    } catch (e) {
      lm.busy = false;
      if (/** @type {any} */ (e)?.name === 'AbortError' || lm.dead) {
        // An aborted or crashed generation leaves the worker mid-flight: drop it, which frees all its memory now.
        this.loaded.delete(m.id); lm.kill(); this.state(m.id, 'unloaded', /** @type {any} */ (e)?.name === 'AbortError' ? 'aborted' : 'worker crashed');
      } else { lm.touch(); this.state(m.id, 'ready'); }
      throw e;
    }
    lm.busy = false; lm.touch();
    this.state(m.id, 'ready');
    const blob = new Blob([r.bytes], { type: r.mimeType });
    return {
      blob, mimeType: r.mimeType, sampleRate: r.sampleRate, durationMs: r.durationMs, bytes: r.bytes.byteLength, sha256: r.sha256,
      model: m.id, voice, tier: lm.tier.tier,
      timings: { totalMs: performance.now() - t0, firstAudioMs: (tStart - t0) + r.firstAudioMs, loadMs },
    };
  }

  async resources() {
    const p = await this.probe();
    const loaded = [];
    let gpuBytes = 0, wasmHeapBytes = 0;
    for (const [id, lm] of this.loaded) {
      const mem = await lm.call({ op: 'memory' }).catch(() => ({ gpuBytes: 0, wasmHeapBytes: 0 }));
      gpuBytes += mem.gpuBytes; wasmHeapBytes += mem.wasmHeapBytes;
      loaded.push({ model: id, tier: lm.tier.tier, gpuBytes: mem.gpuBytes, wasmHeapBytes: mem.wasmHeapBytes, idleMs: lm.busy ? 0 : Math.round(performance.now() - lm.lastUsed) });
    }
    const pm = /** @type {any} */ (performance).memory;
    const jsHeapBytes = pm ? pm.usedJSHeapSize : null;
    let agentBytes = null;
    const timeout = this.o.agentMemoryTimeoutMs ?? 8000;
    const measure = /** @type {any} */ (performance).measureUserAgentSpecificMemory;
    if (timeout > 0 && measure && globalThis.crossOriginIsolated) {
      agentBytes = await Promise.race([measure.call(performance).then((/** @type {any} */ r) => r.bytes, () => null),
        new Promise((r) => setTimeout(() => r(null), timeout))]);
    }
    const est = await navigator.storage?.estimate?.().catch(() => null);
    return /** @type {Resources} */ ({
      backend: { webgpu: p.webgpu, adapter: p.adapter, crossOriginIsolated: p.crossOriginIsolated, threads: p.threads },
      memory: { gpuBytes, wasmHeapBytes, jsHeapBytes, agentBytes },
      storage: { usedBytes: est?.usage ?? 0, quotaBytes: est?.quota ?? 0, perModel: await this.perModelBytes() },
      loaded, busy: this.pending > 0 || this.installing.size > 0 || this.loading.size > 0,
    });
  }

  /** Bytes in local storage for each model (every tier's shards that are present, plus partial downloads of them). */
  async perModelBytes() {
    const store = await this.storeP, have = await store.list();
    /** @type {Record<string, number>} */ const out = {};
    for (const m of await this.registry()) {
      const seen = new Set();
      let n = 0;
      for (const t of m.tiers) for (const f of t.files) for (const s of f.shards) {
        if (seen.has(s.sha256)) continue;
        seen.add(s.sha256);
        n += have.get(s.sha256) ?? have.get(s.sha256 + '.part') ?? 0;
      }
      out[m.id] = n;
    }
    return out;
  }
}

/** @template T @param {Promise<T>} p @param {AbortSignal | undefined} signal @returns {Promise<T>} */
function abortable(p, signal) {
  if (!signal) return p;
  return new Promise((resolve, reject) => {
    const on = () => reject(abortError());
    signal.addEventListener('abort', on, { once: true });
    p.then(resolve, reject).finally(() => signal.removeEventListener('abort', on));
  });
}

/** One model in its own worker. */
class LoadedModel {
  /** @param {Host} host @param {RegistryModel} model @param {TierEntry} tier */
  constructor(host, model, tier) {
    this.host = host; this.model = model; this.tier = tier;
    this.worker = new Worker(new URL('../engine/host-worker.js', import.meta.url), { type: 'module', name: 'tts-' + model.id });
    /** @type {Map<number, { resolve: (v: any) => void, reject: (e: any) => void }>} */ this.waiting = new Map();
    this.seq = 0; this.dead = false; this.busy = false; this.lastUsed = performance.now(); this.loadMs = 0;
    /** @type {any} */ this.info = null;
    /** @type {ReturnType<typeof setTimeout> | null} */ this.idle = null;
    this.worker.onmessage = ({ data }) => {
      if (data.type === 'progress') { this.host.state(this.model.id, this.busy ? 'speaking' : 'loading', data.stage); return; }
      const w = this.waiting.get(data.id);
      if (!w) return;
      this.waiting.delete(data.id);
      if (data.error) w.reject(Object.assign(new Error(data.error), data.name ? { name: data.name } : {}));
      else w.resolve(data.value);
    };
    this.worker.onerror = (e) => { e.preventDefault?.(); this.fail(new Error('engine worker crashed: ' + (e.message || 'unknown error'))); };
    this.worker.onmessageerror = () => this.fail(new Error('engine worker sent an unreadable message'));
  }

  /** @param {Error} err */
  fail(err) {
    this.dead = true;
    for (const w of this.waiting.values()) w.reject(err);
    this.waiting.clear();
    if (this.host.loaded.get(this.model.id) === this) { this.host.loaded.delete(this.model.id); this.kill(); this.host.state(this.model.id, 'error', err.message); }
  }

  /** @param {Record<string, any>} msg @param {AbortSignal} [signal] */
  call(msg, signal) {
    if (this.dead) return Promise.reject(new Error('engine worker is gone'));
    return new Promise((resolve, reject) => {
      const id = ++this.seq;
      const onAbort = () => { this.waiting.delete(id); reject(abortError()); };
      if (signal) { if (signal.aborted) return onAbort(); signal.addEventListener('abort', onAbort, { once: true }); }
      this.waiting.set(id, {
        resolve: (v) => { signal?.removeEventListener('abort', onAbort); resolve(v); },
        reject: (e) => { signal?.removeEventListener('abort', onAbort); reject(e); },
      });
      this.worker.postMessage({ ...msg, id });
    });
  }

  touch() {
    this.lastUsed = performance.now();
    this.clearIdle();
    const ms = this.host.idleUnloadMs;
    if (ms > 0) this.idle = setTimeout(() => { if (!this.busy && this.host.loaded.get(this.model.id) === this) this.host.unload(this.model.id).catch(() => {}); }, ms);
  }
  clearIdle() { if (this.idle) clearTimeout(this.idle); this.idle = null; }

  /** Asks the adapter to free GPU buffers / sessions, then terminates the worker (which frees its WASM heaps for certain). */
  async close() {
    this.clearIdle();
    if (!this.dead) await Promise.race([this.call({ op: 'unload' }).catch(() => {}), new Promise((r) => setTimeout(r, 3000))]);
    this.kill();
  }
  kill() {
    this.clearIdle();
    this.dead = true;
    this.worker.terminate();
    for (const w of this.waiting.values()) w.reject(new Error('model unloaded'));
    this.waiting.clear();
  }
}
