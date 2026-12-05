// @ts-check
// Engine host: implements TtsHost (src/contract.d.ts). A model is a Hugging Face repo id. resolve() decides how it runs:
//   recipe  - public/recipes/<name>.json + adapter: original files from Hugging Face, optional accelerated packs (derived
//             files served by this app under the pack base URL) for the gpu and wasm tiers;
//   generic - no recipe; Transformers.js (engine/generic/) runs it on the stock tier from the original files;
//   unsupported - with a reason an agent can act on.
// Downloads stream from Hugging Face (and packs) straight into OPFS in a worker, verified against the Hub's sha256 / git
// blob ids. One worker per loaded model (engine/host-worker.js); generation requests run one at a time.
import { Store } from './store.js';
import { parseRef, repoInfo, licenseOf, hubFile, fileUrl, HUB } from './hf.js';
import { planGeneric } from '../engine/generic/plan.js';

/** @typedef {import('../../src/contract').TtsHost} TtsHost */
/** @typedef {import('../../src/contract').Tier} Tier */
/** @typedef {import('../../src/contract').ModelInfo} ModelInfo */
/** @typedef {import('../../src/contract').InstallProgress} InstallProgress */
/** @typedef {import('../../src/contract').SpeakRequest} SpeakRequest */
/** @typedef {import('../../src/contract').SpeakResult} SpeakResult */
/** @typedef {import('../../src/contract').Resources} Resources */
/** @typedef {import('../../src/contract').HostEvent} HostEvent */
/** @typedef {import('../../src/contract').InstallOptions} InstallOptions */
/** @typedef {{ p: Promise<void>, ctrl: AbortController, holders: number }} InstallJob */
/** @typedef {import('./store.js').TierEntry} TierEntry */
/** @typedef {import('./store.js').Marker} Marker */
/** @typedef {{ path: string, key: string, bytes: number, url: string, sha256?: string, gitOid?: string, source: 'hf' | 'pack', packId?: string }} Download */
/** @typedef {{ tier: Tier, requires: Record<string, any>, packId: string | null, downloads: Download[], entry: TierEntry, runtime: string[], bytes: number, note?: string }} Plan */
/** @typedef {{ info: ModelInfo, plans: Plan[], unavailable: string[] }} Resolved */

/**
 * @typedef {object} HostOptions
 * @property {string | URL} [recipesUrl]    recipe index (default: ../recipes/index.json from this module)
 * @property {string | URL} [packBaseUrl]   where accelerated packs live (default: the index's packBase, i.e. /packs/)
 * @property {number} [releaseAfterMs]      release a model this long after its last request (default 5000; 0 = keep it until
 *                                          unload()). Agents speak in bursts; between bursts the page should cost nothing:
 *                                          the worker (GPU device, WASM heaps) is terminated and the model is listed as
 *                                          state 'released'. The next request reloads it from local storage (gpu tier about
 *                                          0.15 s, wasm about 1 s) and reports timings.reload and timings.loadMs. Per model:
 *                                          SpeakRequest.releaseAfterMs / load(id, { releaseAfterMs }).
 * @property {number} [idleUnloadMs]        old name of releaseAfterMs
 * @property {number} [threads]             WASM threads per model when cross-origin isolated (default min(4, cores))
 * @property {Tier[]} [tiers]               tiers this host may use (default all), e.g. ['wasm', 'stock'] to keep off the GPU
 * @property {'opfs' | 'cache'} [storage]   preferred storage backend (default OPFS, falls back to Cache Storage)
 * @property {string | false} [serviceWorker]  offline service worker (default ../sw.js from this module; false = none)
 * @property {number} [agentMemoryTimeoutMs] how long resources() waits for measureUserAgentSpecificMemory (default 8000; 0 = skip)
 * @property {boolean} [verifyOnLoad]       re-hash every stored file while loading (default false: verified at install)
 * @property {number} [downloadConcurrency] files downloaded in parallel (default 3)
 */

export const VERSION = '0.2.0';
const RUNTIME_CACHE = 'tts-engine-runtime';
const SHELL_CACHE = 'tts-engine-shell-v1'; // shared with sw.js
const APP = new URL('../', import.meta.url); // public/ root: adapters, vendor files and recipes resolve against it
const HOST_MODULES = ['host/host.js', 'host/store.js', 'host/hf.js', 'host/sha256.js', 'host/install-worker.js', 'engine/generic/plan.js'];
const abortError = () => new DOMException('The operation was aborted.', 'AbortError');
const errMsg = (/** @type {any} */ e) => String(e?.message ?? e);

/** @param {HostOptions} [options] @returns {TtsHost & { probe(): Promise<any> }} */
export function createHost(options = {}) { return new Host(options); }

class Host {
  /** @param {HostOptions} o */
  constructor(o) {
    this.o = o;
    this.indexUrl = new URL(o.recipesUrl ?? 'recipes/index.json', typeof o.recipesUrl === 'string' ? location.href : APP);
    this.idleUnloadMs = o.releaseAfterMs ?? o.idleUnloadMs ?? 5000;
    /** @type {Map<string, number>} */ this.policy = new Map(); // model id -> releaseAfterMs set by a request
    /** @type {Map<string, { tier: Tier, lastUsed: number, loadMs: number, releaseAfterMs: number }>} */ this.released = new Map();
    /** @type {Map<string, { to: string, note: string }>} */ this.aliases = new Map(); // lower-case repo -> recipe repo
    /** @type {Set<(e: HostEvent) => void>} */ this.listeners = new Set();
    /** @type {Map<string, LoadedModel>} */ this.loaded = new Map();
    /** @type {Map<string, Promise<LoadedModel>>} */ this.loading = new Map();
    /** @type {Map<string, InstallJob>} */ this.installing = new Map(); // one download per model, shared by its callers
    /** @type {Map<string, Set<string>>} */ this.installKeys = new Map(); // blobs an install in progress is writing
    /** @type {Map<string, Promise<Resolved>>} */ this.resolved = new Map();
    /** @type {Map<string, string>} */ this.packDown = new Map(); // pack id -> why it is unusable this session
    /** @type {Map<string, string>} */ this.notes = new Map(); // model id -> last tier fallback note
    /** @type {Promise<any>} */ this.queue = Promise.resolve();
    this.pending = 0;
    this.storeP = Store.open({ prefer: o.storage });
    /** @type {Promise<any> | null} */ this.probeP = null;
    /** @type {Promise<any> | null} */ this.indexP = null;
    /** @type {Map<string, Promise<any>>} */ this.recipeP = new Map();
    /** @type {Set<LoadedModel>} */ this.live = new Set(); // every engine worker that exists, loading or loaded
    // Leaving the page (an agent's next URL-mode call, a navigation, tab close, the back/forward cache): free every model
    // now. pagehide must be handled synchronously, so workers are terminated outright, which frees their GPU devices and
    // WASM heaps; a page restored from the back/forward cache lists them as released and reloads on the next request.
    if (typeof document !== 'undefined') addEventListener('pagehide', () => this.releaseNow('page hidden'));
    if (o.serviceWorker !== false && typeof navigator !== 'undefined' && navigator.serviceWorker) {
      navigator.serviceWorker.register(o.serviceWorker ?? new URL('sw.js', APP).href).catch(() => {});
    }
  }

  get version() { return VERSION; }

  /** @param {HostEvent} e */
  emit(e) { for (const l of this.listeners) { try { l(e); } catch { /* a listener's bug is not ours */ } } }
  /** @param {(e: HostEvent) => void} listener */
  on(listener) { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; }
  /** @param {string} model @param {'installing' | 'installed' | 'loading' | 'ready' | 'speaking' | 'released' | 'unloaded' | 'error'} state @param {string} [detail] */
  state(model, state, detail) { this.emit(detail === undefined ? { type: 'state', model, state } : { type: 'state', model, state, detail }); }

  // ---------------------------------------------------------------- recipes

  index() {
    this.indexP ??= (async () => {
      const r = await fetch(this.indexUrl, { cache: 'no-cache' });
      if (!r.ok) throw new Error('recipe index: HTTP ' + r.status);
      const j = await r.json();
      if (j.index !== 1) throw new Error('recipe index: unsupported format');
      for (const a of j.aliases ?? []) this.aliases.set(a.from.toLowerCase(), { to: a.to, note: a.note });
      return j;
    })();
    this.indexP.catch(() => { this.indexP = null; });
    return this.indexP;
  }

  /** @param {string} name */
  recipe(name) {
    let p = this.recipeP.get(name);
    if (!p) {
      p = fetch(new URL(name + '.json', this.indexUrl), { cache: 'no-cache' }).then((r) => { if (!r.ok) throw new Error('recipe ' + name + ': HTTP ' + r.status); return r.json(); });
      p.catch(() => this.recipeP.delete(name));
      this.recipeP.set(name, p);
    }
    return p;
  }

  async packBase() { return new URL(this.o.packBaseUrl ?? (await this.index()).packBase, this.o.packBaseUrl ? location.href : this.indexUrl); }

  /** URLs of the code and runtime files a tier runs (adapter module graph + runtime groups), for offline caching.
   *  @param {string} adapter @param {string[]} groups */
  async runtimeFiles(adapter, groups) {
    const ix = await this.index();
    const rel = [...(ix.modules[adapter] ?? [adapter]), ...groups.flatMap((g) => ix.runtime[g] ?? [])];
    return [...new Set(rel)].map((p) => ({ url: new URL(p, APP).href, bytes: ix.sizes?.[p] ?? 0 }));
  }

  // ---------------------------------------------------------------- probing

  /** What this browser can run. Creates (and destroys at once) a WebGPU device to prove device creation works. */
  probe() {
    this.probeP ??= (async () => {
      const isolated = !!globalThis.crossOriginIsolated;
      const threads = isolated && typeof SharedArrayBuffer !== 'undefined' ? Math.max(1, Math.min(this.o.threads ?? 4, navigator.hardwareConcurrency || 1)) : 1;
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
        } catch (e) { gpuError = errMsg(e); }
      } else gpuError = 'navigator.gpu missing';
      return { webgpu, adapter, features, gpuError, crossOriginIsolated: isolated, threads };
    })();
    return this.probeP;
  }

  /** Why this browser cannot use a plan, or null if it can. @param {Plan} p */
  async blocked(p) {
    const pr = await this.probe(), r = p.requires ?? {};
    if (this.o.tiers && !this.o.tiers.includes(p.tier)) return 'disabled by host options';
    if (r.webgpu && !pr.webgpu) return 'no WebGPU (' + pr.gpuError + ')';
    if (r.webgpuFeatures) for (const f of r.webgpuFeatures) if (!pr.features.includes(f)) return 'WebGPU feature ' + f + ' missing';
    if (r.crossOriginIsolated && !pr.crossOriginIsolated) return 'page is not cross-origin isolated (no WASM threads)';
    if (p.packId && this.packDown.has(p.packId)) return 'pack ' + p.packId + ' unreachable: ' + this.packDown.get(p.packId);
    return null;
  }

  /** @param {Resolved} r @returns {Promise<Plan | null>} */
  async active(r) {
    for (const p of r.plans) if (!(await this.blocked(p))) return p;
    return null;
  }

  // ---------------------------------------------------------------- resolve

  /** @param {string} ref */
  resolve(ref) { return this.lookup(ref).then((r) => this.describe(r)); }

  /** Resolves a ref (cached for the session). An installed model stays at its pinned revision.
   *  @param {string} ref @returns {Promise<Resolved>} */
  lookup(ref) {
    const { repo, revision } = parseRef(ref);
    const id = revision ? repo + '@' + revision : repo;
    let p = this.resolved.get(id);
    if (!p) {
      // Canonical aliases (recipes/index.json): a repo this app cannot run as published (e.g. PyTorch weights only) that
      // has a recipe under another repo resolves to that recipe; info.resolvedFrom / aliasNote say so.
      p = this.index().catch(() => null).then(async () => {
        const a = this.aliases.get(repo.toLowerCase());
        if (a && !revision) { const r = await this.lookup(a.to); return { ...r, info: { ...r.info, resolvedFrom: id, aliasNote: a.note } }; }
        const r = await this.doResolve(id, repo, revision);
        if (a && r.info.support === 'unsupported') r.info.unsupportedReason += ' (without a revision, ' + repo + ' resolves to ' + a.to + ': ' + a.note + ')';
        return r;
      });
      this.resolved.set(id, p);
      p.then((r) => { if (r.info.support === 'unsupported' && /unreachable/.test(r.info.unsupportedReason ?? '')) this.resolved.delete(id); }, () => this.resolved.delete(id));
    }
    return p;
  }

  /** @param {string} id @param {string} repo @param {string | undefined} revision @returns {Promise<Resolved>} */
  async doResolve(id, repo, revision) {
    const store = await this.storeP;
    const marks = (await store.markers()).filter((m) => m.model === id);
    const ix = await this.index().catch(() => null);
    const entry = ix?.recipes.find((/** @type {any} */ x) => x.repo.toLowerCase() === repo.toLowerCase());
    const recipe = entry ? await this.recipe(entry.name).catch(() => null) : null;
    const rev = revision ?? marks[0]?.revision ?? recipe?.revision;
    try {
      if (recipe && recipe.lock && (rev === recipe.lock.revision || rev === undefined)) return await this.fromRecipe(id, recipe, null);
      const info = await repoInfo(repo, rev);
      if (info.private || info.disabled) return this.unsupported(id, repo, info.sha ?? rev ?? 'main', repo + ' is ' + (info.private ? 'private' : 'disabled') + '; this app reads public repos only.');
      if (info.gated) return this.unsupported(id, repo, info.sha, repo + ' is gated (' + info.gated + ' approval): downloading it needs a signed-in Hugging Face token, which this app does not handle. Use an ungated copy or export.');
      if (recipe) return await this.fromRecipe(id, recipe, info);
      return await this.fromGeneric(id, info);
    } catch (e) {
      if (marks.length) return this.fromMarkers(id, marks); // offline, or the Hub is down: installed models still work
      // The Hub answers 401/404 for a repo or revision that does not exist (and for private repos): not a model at all.
      const s = /** @type {any} */ (e)?.status;
      if (s === 401 || s === 403 || s === 404) throw Object.assign(new Error(errMsg(e)), { code: 'unknown_model', status: s });
      return this.unsupported(id, repo, rev ?? 'main', errMsg(e));
    }
  }

  /** @param {string} id @param {string} repo @param {string} revision @param {string} reason @returns {Resolved} */
  unsupported(id, repo, revision, reason) {
    return { info: { id, source: { repo, revision, url: HUB + '/' + repo }, support: 'unsupported', unsupportedReason: reason, name: repo.split('/')[1], description: '',
      languages: [], voices: [], sampleRate: 0, license: { name: 'unknown', url: HUB + '/' + repo, attribution: '' }, tiers: [], activeTier: null, downloadBytes: 0, installed: false, loaded: false }, plans: [], unavailable: [] };
  }

  /** @param {string} id @param {any} recipe @param {import('./hf.js').RepoInfo | null} info live repo info, or null to use the recipe's lock */
  async fromRecipe(id, recipe, info) {
    const sha = info ? info.sha : recipe.lock.revision;
    /** @param {string} p @returns {Download} */
    const hf = (p) => {
      if (info) return /** @type {Download} */ (hubFile(info, p));
      const l = recipe.lock.files[p];
      return /** @type {Download} */ ({ path: p, key: l.sha256 ?? 'git-' + l.gitOid, bytes: l.bytes, ...(l.sha256 ? { sha256: l.sha256 } : { gitOid: l.gitOid }), url: fileUrl(recipe.repo, sha, p), source: 'hf' });
    };
    const base = await this.packBase();
    /** @type {Plan[]} */ const plans = [];
    const unavailable = [];
    for (const t of recipe.tiers) {
      try {
        const downloads = t.hf.map(hf);
        /** @type {TierEntry} */ const entry = { tier: t.tier, adapter: recipe.adapter, options: { ...(t.options ?? {}) }, files: downloads.map((d) => ({ path: d.path, bytes: d.bytes, parts: [{ key: d.key, bytes: d.bytes }] })) };
        let packId = null;
        if (t.pack) {
          const pk = recipe.packs[t.pack];
          if (pk.basedOn !== recipe.repo + '@' + sha) { unavailable.push(t.tier + ': pack ' + pk.id + ' was built from ' + pk.basedOn + ', not revision ' + sha); continue; }
          packId = pk.id;
          for (const f of pk.files) {
            entry.files.push({ path: f.path, bytes: f.bytes, parts: f.shards.map((/** @type {any} */ s) => ({ key: s.sha256, bytes: s.bytes })) });
            for (const s of f.shards) downloads.push({ path: f.path, key: s.sha256, bytes: s.bytes, sha256: s.sha256, url: new URL(pk.id + '/' + s.sha256, base).href, source: 'pack', packId: pk.id });
          }
        }
        const runtime = (await this.runtimeFiles(recipe.adapter, t.runtime ?? [])).map((x) => x.url);
        plans.push({ tier: t.tier, requires: t.requires ?? {}, packId, downloads, entry, runtime, bytes: downloads.reduce((a, d) => a + d.bytes, 0) });
      } catch (e) { unavailable.push(t.tier + ': ' + errMsg(e)); }
    }
    const lic = info ? licenseOf(info, recipe.attribution ?? '') : recipe.lock.license;
    /** @type {ModelInfo} */ const mi = {
      id, source: { repo: recipe.repo, revision: sha, url: HUB + '/' + recipe.repo + '/tree/' + sha }, support: plans.length ? 'recipe' : 'unsupported',
      ...(plans.length ? {} : { unsupportedReason: 'no tier of recipe ' + recipe.name + ' can use this revision: ' + unavailable.join('; ') }),
      name: recipe.title, description: recipe.description, languages: recipe.languages, voices: recipe.voices, sampleRate: recipe.sampleRate,
      license: lic, tiers: plans.map((p) => p.tier), activeTier: null, downloadBytes: 0, installed: false, loaded: false,
    };
    return { info: mi, plans, unavailable };
  }

  /** @param {string} id @param {import('./hf.js').RepoInfo} info @returns {Promise<Resolved>} */
  async fromGeneric(id, info) {
    const g = await planGeneric(info);
    if (!g.ok) return this.unsupported(id, info.id, info.sha, g.reason);
    const downloads = /** @type {Download[]} */ (g.files);
    const adapter = 'engine/generic/transformers.js';
    /** @type {TierEntry} */ const entry = { tier: 'stock', adapter, options: g.options, files: downloads.map((d) => ({ path: d.path, bytes: d.bytes, parts: [{ key: d.key, bytes: d.bytes }] })) };
    const runtime = (await this.runtimeFiles(adapter, ['transformers'])).map((x) => x.url);
    const card = info.cardData ?? {};
    /** @type {ModelInfo} */ const mi = {
      id, source: { repo: info.id, revision: info.sha, url: HUB + '/' + info.id + '/tree/' + info.sha }, support: 'generic',
      name: info.id.split('/')[1], description: 'Run by the generic loader (Transformers.js ' + g.arch + ', ' + g.dtype + ' weights)' + (card.pipeline_tag || info.pipeline_tag ? '; Hub task: ' + (card.pipeline_tag ?? info.pipeline_tag) : '') + '.',
      languages: g.languages, voices: g.voices, sampleRate: g.sampleRate, license: licenseOf(info), tiers: ['stock'], activeTier: null, downloadBytes: 0, installed: false, loaded: false,
    };
    return { info: mi, plans: [{ tier: 'stock', requires: {}, packId: null, downloads, entry, runtime, bytes: downloads.reduce((a, d) => a + d.bytes, 0) }], unavailable: [] };
  }

  /** Offline: what the install markers recorded. @param {string} id @param {Marker[]} marks @returns {Resolved} */
  fromMarkers(id, marks) {
    const order = ['gpu', 'wasm', 'stock'];
    const ms = [...marks].sort((a, b) => order.indexOf(a.tier) - order.indexOf(b.tier));
    const { __plan, ...base } = ms[0].info;
    const info = { ...base, tiers: ms.map((m) => m.tier) };
    return { info, plans: ms.map((m) => /** @type {Plan} */ (m.info.__plan)), unavailable: ['Hugging Face unreachable: only installed tiers are listed'] };
  }

  /** Fills the dynamic fields of a ModelInfo. @param {Resolved} r @returns {Promise<ModelInfo>} */
  async describe(r) {
    const p = await this.active(r);
    const info = { ...r.info, activeTier: p ? p.tier : null, loaded: this.loaded.has(r.info.id) };
    if (r.info.support === 'unsupported') return info;
    if (!p) return { ...info, downloadBytes: 0, installed: false, tierNote: 'no tier runs in this browser: ' + (await Promise.all(r.plans.map(async (x) => x.tier + ' (' + (await this.blocked(x)) + ')'))).join(', ') };
    const installed = await this.isInstalled(r.info.id, p);
    let need = 0;
    if (!installed) { // what install() would fetch: files not already stored (shared with another tier or model) + code
      const have = await (await this.storeP).list();
      for (const d of new Map(p.downloads.map((x) => [x.key, x])).values()) if (have.get(d.key) !== d.bytes) need += d.bytes - (have.get(d.key + '.part') ?? 0);
      for (const x of await this.runtimeSizes(p.runtime)) if (!x.cached) need += x.bytes;
    }
    const note = this.notes.get(r.info.id);
    return /** @type {ModelInfo} */ ({ ...info, installed, downloadBytes: need, ...(note ? { tierNote: note } : {}) });
  }

  /** @param {string} id @param {Plan} p */
  async isInstalled(id, p) {
    const store = await this.storeP;
    const mk = await store.marker(id, p.tier);
    if (!mk) return false;
    const keys = new Set(p.downloads.map((d) => d.key));
    if (mk.keys.length < keys.size || [...keys].some((k) => !mk.keys.includes(k))) return false; // plan changed since install
    for (const d of p.downloads) if (!(await store.has(d))) return false;
    return true;
  }

  async listModels() {
    const ids = new Set();
    const ix = await this.index().catch(() => null);
    for (const r of ix?.recipes ?? []) if (r.featured) ids.add(r.repo);
    for (const m of await (await this.storeP).markers()) ids.add(m.model);
    const out = [];
    for (const id of ids) { try { out.push(await this.resolve(id)); } catch { /* a broken entry must not hide the others */ } }
    return out;
  }

  // ---------------------------------------------------------------- install

  /** One download per model, shared by every caller. A caller's signal withdraws only its own wait; the download stops
   *  when no caller is left waiting (callers without a signal always wait). Stored and partial files stay for a resume.
   *  @param {string} ref @param {InstallOptions | ((p: InstallProgress) => void)} [o] */
  async install(ref, o) {
    const { signal, onProgress } = typeof o === 'function' ? { signal: undefined, onProgress: o } : (o ?? {});
    if (signal?.aborted) throw abortError();
    await this.index().catch(() => null);
    const modelId = this.canon(ref);
    let job = this.installing.get(modelId);
    if (job?.ctrl.signal.aborted) { await job.p.catch(() => {}); job = this.installing.get(modelId); } // being cancelled: start anew
    if (!job || job.ctrl.signal.aborted) {
      const ctrl = new AbortController();
      /** @type {InstallJob} */ const j = { ctrl, holders: 0, p: Promise.resolve() };
      j.p = this.doInstall(modelId, ctrl.signal).finally(() => { if (this.installing.get(modelId) === j) { this.installing.delete(modelId); this.installKeys.delete(modelId); } });
      this.installing.set(modelId, j);
      job = j;
    }
    const j = job;
    j.holders++;
    const off = onProgress ? this.on((e) => { if (e.type === 'install-progress' && e.progress.modelId === modelId) onProgress(e.progress); }) : null;
    let left = false;
    const leave = () => { if (left) return; left = true; if (--j.holders <= 0) j.ctrl.abort(); };
    signal?.addEventListener('abort', leave, { once: true });
    try { await abortable(j.p, signal); }
    finally { off?.(); if (signal) { signal.removeEventListener('abort', leave); leave(); } }
  }

  /** @param {string} modelId @param {AbortSignal} signal */
  async doInstall(modelId, signal) {
    const r = await this.lookup(modelId);
    if (r.info.support === 'unsupported') throw new Error(modelId + ': ' + r.info.unsupportedReason);
    for (;;) {
      if (signal.aborted) throw abortError();
      const p = await this.active(r);
      if (!p) throw new Error(modelId + ': no tier of this model runs in this browser');
      if (await this.isInstalled(modelId, p)) { await this.cacheRuntime(p.runtime, signal); await this.cacheShell(); return; }
      try { await this.installPlan(modelId, r, p, signal); return; }
      catch (e) {
        const err = /** @type {any} */ (e);
        if (signal.aborted || err?.name === 'AbortError') {
          this.state(modelId, 'error', 'cancelled; downloaded and partial files are kept, and the next install resumes');
          throw abortError();
        }
        if (err.packId && !this.packDown.has(err.packId)) {
          this.packDown.set(err.packId, err.message);
          const next = await this.active(r);
          const note = 'pack ' + err.packId + ' is unreachable (' + err.message + '); ' + (next ? 'falling back from ' + p.tier + ' to ' + next.tier : 'no other tier runs here');
          this.notes.set(modelId, note);
          this.state(modelId, 'installing', note);
          if (next) continue;
        }
        this.state(modelId, 'error', errMsg(e));
        throw e;
      }
    }
  }

  /** @param {string} modelId @param {Resolved} r @param {Plan} p @param {AbortSignal} signal */
  async installPlan(modelId, r, p, signal) {
    const store = await this.storeP;
    this.state(modelId, 'installing', p.tier);
    this.installKeys.set(modelId, new Set(p.downloads.map((d) => d.key)));
    const byKey = new Map(p.downloads.map((d) => [d.key, d]));
    const files = [...byKey.values()];
    // The total is what describe() reports as downloadBytes for an empty store: the model files plus the runtime code the
    // tier runs (ONNX Runtime, eSpeak NG, engine modules), which install() caches for offline use as well.
    const runtime = await this.runtimeSizes(p.runtime);
    const totalBytes = files.reduce((a, d) => a + d.bytes, 0) + runtime.reduce((a, x) => a + x.bytes, 0);
    /** @type {Map<string, number>} */ const got = new Map();
    for (const x of runtime) got.set('runtime:' + x.url, x.cached ? x.bytes : 0);
    let lastAt = 0;
    /** @param {'download' | 'verify' | 'done'} phase @param {boolean} [force] */
    const progress = (phase, force = false) => {
      const now = performance.now();
      if (!force && now - lastAt < 100) return;
      lastAt = now;
      let loadedBytes = 0; for (const v of got.values()) loadedBytes += v;
      /** @type {InstallProgress} */ const pr = { modelId, phase, loadedBytes: Math.min(loadedBytes, totalBytes), totalBytes };
      this.emit({ type: 'install-progress', progress: pr });
    };
    for (const d of files) got.set(d.key, Math.max(0, await store.size(d.key)) === d.bytes ? d.bytes : Math.min(d.bytes, d.sha256 ? await store.partSize(d.key) : 0));
    progress('download', true);
    if (signal.aborted) throw abortError();
    const w = new Worker(new URL('./install-worker.js', import.meta.url), { type: 'module', name: 'tts-install' });
    /** @type {{ fetched: number, resumed: number }} */ const stats = { fetched: 0, resumed: 0 };
    /** @type {() => void} */ let onAbort = () => {};
    try {
      await new Promise((resolve, reject) => {
        // Cancel: the worker aborts its fetches and closes its files (partial files stay on disk for a resume), then
        // reports; if it does not within 3 s, it is terminated anyway (what it wrote is still on disk).
        onAbort = () => { w.postMessage({ op: 'abort' }); setTimeout(() => reject(abortError()), 3000); };
        signal.addEventListener('abort', onAbort, { once: true });
        w.onmessage = ({ data }) => {
          if (data.type === 'progress') { got.set(data.key, data.loaded); progress('download'); }
          else if (data.type === 'file') { got.set(data.key, byKey.get(data.key)?.bytes ?? 0); stats.fetched += data.fetched; if (data.fetched && data.resumedFrom) stats.resumed += data.resumedFrom; progress('verify'); }
          else if (data.type === 'done') resolve(undefined);
          else if (data.type === 'error') {
            if (signal.aborted || data.name === 'AbortError') { reject(abortError()); return; }
            const d = byKey.get(data.key);
            reject(Object.assign(new Error((d ? (d.source === 'pack' ? 'pack file ' : 'Hugging Face file ') + d.path + ': ' : '') + data.message),
              d?.source === 'pack' && (data.network || data.status) ? { packId: d.packId } : {}));
          }
        };
        w.onerror = (e) => { e.preventDefault?.(); reject(new Error('install worker crashed: ' + (e.message || 'unknown'))); };
        w.postMessage({ op: 'install', storage: store.kind, concurrency: this.o.downloadConcurrency ?? 3,
          files: files.map((d) => ({ key: d.key, bytes: d.bytes, url: d.url, sha256: d.sha256, gitOid: d.gitOid })) });
      });
    } finally { signal.removeEventListener('abort', onAbort); w.terminate(); }
    const rb = await this.cacheRuntime(p.runtime, signal, (url, bytes) => { got.set('runtime:' + url, bytes); progress('download'); });
    await this.cacheShell();
    const info = { ...r.info, __plan: p };
    await store.mark({ model: modelId, tier: p.tier, revision: r.info.source.revision, bytes: p.bytes, keys: files.map((d) => d.key), info, entry: p.entry, at: Date.now() });
    progress('done', true);
    /** @type {any} */ (navigator.storage)?.persist?.().catch(() => {});
    this.lastInstall = { model: modelId, tier: p.tier, fetchedBytes: stats.fetched, resumedBytes: stats.resumed, runtimeBytes: rb };
    this.state(modelId, 'installed', p.tier);
  }

  /** Runtime files of a tier with their sizes (recipe index) and whether Cache Storage already holds a current copy.
   *  @param {string[]} urls @returns {Promise<{ url: string, bytes: number, cached: boolean }[]>} */
  async runtimeSizes(urls) {
    const c = typeof caches !== 'undefined' ? await caches.open(RUNTIME_CACHE) : null;
    const sizes = (await this.index().catch(() => null))?.sizes ?? {};
    const out = [];
    for (const url of urls) {
      const want = sizes[new URL(url).pathname.slice(APP.pathname.length)];
      out.push({ url, bytes: want ?? 0, cached: !!c && runtimeCurrent(await c.match(url), want) });
    }
    return out;
  }

  /** Puts a tier's code and runtime files in Cache Storage for offline use.
   *  @param {string[]} urls @param {AbortSignal} [signal] @param {(url: string, bytes: number) => void} [onFile] @returns {Promise<number>} bytes fetched */
  async cacheRuntime(urls, signal, onFile) {
    if (typeof caches === 'undefined') return 0;
    const c = await caches.open(RUNTIME_CACHE);
    const sizes = (await this.index().catch(() => null))?.sizes ?? {};
    let bytes = 0;
    for (const url of urls) {
      if (signal?.aborted) throw abortError();
      const want = sizes[new URL(url).pathname.slice(APP.pathname.length)];
      if (runtimeCurrent(await c.match(url), want)) continue;
      const r = await fetch(url, { cache: 'no-store', signal });
      if (!r.ok) throw new Error('runtime file ' + url + ': HTTP ' + r.status);
      const b = await r.blob(); bytes += b.size;
      await c.put(url, new Response(b, { headers: r.headers }));
      onFile?.(url, b.size);
    }
    return bytes;
  }

  /** Caches the page and same-origin code it has loaded (never packs or model files) so a reload works offline. */
  async cacheShell() {
    if (typeof caches === 'undefined' || typeof document === 'undefined') return;
    const c = await caches.open(SHELL_CACHE), rt = await caches.open(RUNTIME_CACHE);
    const urls = new Set([location.href.split('#')[0], this.indexUrl.href, new URL('sw.js', APP).href, ...HOST_MODULES.map((m) => new URL(m, APP).href)]);
    for (const e of performance.getEntriesByType('resource')) urls.add(e.name.split('#')[0]);
    const packPath = (await this.packBase()).pathname;
    for (const u of urls) {
      const url = new URL(u);
      if (url.origin !== location.origin || url.pathname.startsWith(packPath) || url.pathname.startsWith('/__')) continue;
      if (await rt.match(u)) continue;
      try { const r = await fetch(u, { cache: 'no-cache' }); if (r.ok) await c.put(u, r); } catch { /* offline already: keep what is cached */ }
    }
  }

  /** @param {string} modelId */
  async uninstall(modelId) {
    await this.index().catch(() => null);
    const id = this.canon(modelId);
    await this.installing.get(id)?.p.catch(() => {});
    await this.unload(id);
    const store = await this.storeP;
    for (const t of ['gpu', 'wasm', 'stock']) await store.unmark(id, t);
    // Garbage-collect blobs (and partial downloads) and runtime files nothing installed still needs.
    const keep = new Set(), keepRuntime = new Set();
    for (const mk of await store.markers()) { mk.keys.forEach((k) => keep.add(k)); (mk.info?.__plan?.runtime ?? []).forEach((/** @type {string} */ u) => keepRuntime.add(u)); }
    for (const ks of this.installKeys.values()) ks.forEach((k) => keep.add(k));
    for (const [name] of await store.list()) { const k = name.replace(/\.part$/, ''); if (!keep.has(k)) await store.remove(k); }
    if (typeof caches !== 'undefined') {
      const c = await caches.open(RUNTIME_CACHE);
      for (const req of await c.keys()) if (!keepRuntime.has(req.url)) await c.delete(req);
    }
    this.resolved.delete(id);
    this.notes.delete(id);
    this.state(id, 'unloaded', 'uninstalled');
  }

  // ---------------------------------------------------------------- load / speak

  /** Canonical model id: repo[@revision], with aliases applied (known once the recipe index has loaded). @param {string} modelId */
  canon(modelId) {
    const { repo, revision } = parseRef(modelId);
    const a = revision ? null : this.aliases.get(repo.toLowerCase());
    return a ? a.to : revision ? repo + '@' + revision : repo;
  }

  /** How long a model stays loaded after its last request. @param {string} id */
  releaseFor(id) { return this.policy.get(id) ?? this.idleUnloadMs; }

  /** @param {string} id @param {unknown} ms */
  setPolicy(id, ms) {
    if (ms === undefined) return;
    if (typeof ms !== 'number' || !Number.isInteger(ms) || ms < 0) throw new Error('releaseAfterMs must be an integer >= 0 (0 = keep loaded)');
    this.policy.set(id, ms);
    this.loaded.get(id)?.touch(); // re-arm with the new value
  }

  /** @param {string} modelId @param {import('../../src/contract').LoadOptions} [o] */
  async load(modelId, o = {}) {
    await this.index().catch(() => null);
    const id = this.canon(modelId);
    this.setPolicy(id, o.releaseAfterMs);
    const have = this.loaded.get(id);
    if (have) { have.touch(); return; }
    if (o.signal?.aborted) throw abortError();
    if (!this.loading.has(id)) {
      // Download first, as this caller (its signal can cancel the download); the load itself is shared below.
      const r = await this.lookup(id);
      const plan = r.info.support === 'unsupported' ? null : await this.active(r);
      if (plan && !(await this.isInstalled(id, plan))) await this.install(id, { signal: o.signal });
      if (this.loaded.has(id)) { this.loaded.get(id)?.touch(); return; }
    }
    let p = this.loading.get(id);
    if (!p) {
      p = this.doLoad(id).finally(() => this.loading.delete(id));
      this.loading.set(id, p);
    }
    await p;
  }

  /** @param {string} id */
  async doLoad(id) {
    const r = await this.lookup(id);
    if (r.info.support === 'unsupported') throw new Error(id + ': ' + r.info.unsupportedReason);
    let p = await this.active(r);
    if (!p) throw new Error(id + ': no tier of this model runs in this browser');
    if (!(await this.isInstalled(id, p))) { await this.install(id); p = /** @type {Plan} */ (await this.active(r)); }
    const probe = await this.probe();
    this.state(id, 'loading', p.tier);
    const t0 = performance.now();
    const lm = new LoadedModel(this, id, r, p);
    try {
      const info = await lm.call({
        op: 'load', model: { id, voices: r.info.voices, sampleRate: r.info.sampleRate }, tier: p.entry,
        adapterUrl: new URL(p.entry.adapter, APP).href, baseUrl: APP.href,
        threads: probe.threads, storage: (await this.storeP).kind, verifyOnLoad: !!this.o.verifyOnLoad,
      });
      lm.info = info;
      lm.loadMs = performance.now() - t0;
    } catch (e) {
      lm.kill();
      this.state(id, 'error', errMsg(e));
      throw e;
    }
    lm.reload = this.released.has(id);
    this.released.delete(id);
    this.loaded.set(id, lm);
    lm.touch();
    this.state(id, 'ready', p.tier);
    return lm;
  }

  /** @param {string} [modelId] */
  async unload(modelId) {
    const ids = modelId ? [this.canon(modelId)] : [...new Set([...this.loaded.keys(), ...this.loading.keys(), ...this.released.keys()])];
    for (const id of ids) {
      await this.loading.get(id)?.catch(() => {});
      const wasReleased = this.released.delete(id); // unload() forgets a released model too
      const lm = this.loaded.get(id);
      if (!lm) { if (wasReleased) this.state(id, 'unloaded'); continue; }
      this.loaded.delete(id);
      await lm.close();
      this.state(id, 'unloaded');
    }
  }

  /** Synchronous release of everything (pagehide). @param {string} why */
  releaseNow(why) {
    for (const [id, lm] of this.loaded) this.released.set(id, { tier: lm.plan.tier, lastUsed: lm.lastUsed, loadMs: lm.loadMs, releaseAfterMs: this.releaseFor(id) });
    const ids = [...this.loaded.keys()];
    this.loaded.clear();
    for (const lm of [...this.live]) lm.kill();
    for (const id of ids) this.state(id, 'released', why);
  }

  /** The idle timer fired: free everything (worker terminated: GPU device, buffers and WASM heaps go with it) but keep the
   *  model listed as released, so resources() shows it and the next request reports the reload. @param {string} id */
  async release(id) {
    const lm = this.loaded.get(id);
    if (!lm || lm.busy || this.loading.has(id)) return;
    this.loaded.delete(id);
    this.released.set(id, { tier: lm.plan.tier, lastUsed: lm.lastUsed, loadMs: lm.loadMs, releaseAfterMs: this.releaseFor(id) });
    await lm.close();
    this.state(id, 'released', 'no request for ' + this.releaseFor(id) + ' ms; the next request reloads it from local storage');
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
    const r = await this.lookup(req.model);
    const id = r.info.id;
    if (r.info.support === 'unsupported') throw new Error(id + ': ' + r.info.unsupportedReason);
    let language = req.language;
    if (language !== undefined) {
      const m = typeof language === 'string' ? (r.info.languages.length ? matchLanguage(language, r.info.languages) : language) : undefined;
      if (!m) throw Object.assign(new Error(id + ': unknown language "' + language + '"; languages: ' + r.info.languages.join(', ')), { code: 'invalid_input', valid: r.info.languages });
      language = m;
    }
    this.setPolicy(id, req.releaseAfterMs);
    const voice = req.voice ?? r.info.voices[0]?.id;
    if (!r.info.voices.some((v) => v.id === voice)) throw new Error(id + ': unknown voice "' + voice + '"; voices: ' + r.info.voices.map((v) => v.id).join(', '));
    const format = req.format ?? 'wav';
    if (!['wav', 'opus', 'pcm'].includes(format)) throw new Error('format must be wav, opus or pcm');
    if (!req.text.trim()) throw new Error('text is empty');
    const seed = req.seed ?? 0;
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new Error('seed must be an integer in [0, 2^32)');
    let loadMs = 0, reload = false;
    if (!this.loaded.has(id)) {
      const tl = performance.now();
      await abortable(this.load(id, { signal }), signal);
      loadMs = performance.now() - tl;
      reload = !!this.loaded.get(id)?.reload;
    }
    const lm = /** @type {LoadedModel} */ (this.loaded.get(id));
    lm.busy = true; lm.clearIdle();
    const tStart = performance.now();
    this.state(id, 'speaking');
    /** @type {any} */ let out;
    try {
      out = await lm.call({ op: 'speak', text: req.text, voice, seed, format, ...(language ? { language } : {}) }, signal);
    } catch (e) {
      lm.busy = false;
      if (/** @type {any} */ (e)?.name === 'AbortError' || lm.dead) {
        // An aborted or crashed generation leaves the worker mid-flight: drop it, which frees all its memory now.
        this.loaded.delete(id); lm.kill(); this.state(id, 'unloaded', /** @type {any} */ (e)?.name === 'AbortError' ? 'aborted' : 'worker crashed');
      } else { lm.touch(); this.state(id, 'ready'); }
      throw e;
    }
    lm.busy = false; lm.touch();
    this.state(id, 'ready');
    const blob = new Blob([out.bytes], { type: out.mimeType });
    return {
      blob, mimeType: out.mimeType, sampleRate: out.sampleRate, durationMs: out.durationMs, bytes: out.bytes.byteLength, sha256: out.sha256,
      model: id, voice, tier: lm.plan.tier,
      timings: { totalMs: performance.now() - t0, firstAudioMs: (tStart - t0) + out.firstAudioMs, loadMs, reload },
    };
  }

  // ---------------------------------------------------------------- resources

  /** @param {import('../../src/contract').ResourcesOptions} [o] detail 'fast' (default) answers in milliseconds with
   *  agentBytes null; 'full' also waits for measureUserAgentSpecificMemory (seconds) */
  async resources(o = {}) {
    const p = await this.probe();
    const loaded = [];
    let gpuBytes = 0, wasmHeapBytes = 0;
    for (const [id, lm] of this.loaded) {
      const mem = await lm.call({ op: 'memory' }).catch(() => ({ gpuBytes: 0, wasmHeapBytes: 0 }));
      gpuBytes += mem.gpuBytes; wasmHeapBytes += mem.wasmHeapBytes;
      loaded.push({ model: id, tier: lm.plan.tier, state: 'loaded', gpuBytes: mem.gpuBytes, wasmHeapBytes: mem.wasmHeapBytes, idleMs: lm.busy ? 0 : Math.round(performance.now() - lm.lastUsed),
        releaseAfterMs: this.releaseFor(id), loadMs: Math.round(lm.loadMs) });
    }
    // Released after idle: nothing in memory, no worker (none is started to answer this); reloads in about loadMs.
    for (const [id, x] of this.released) {
      if (this.loaded.has(id)) continue;
      loaded.push({ model: id, tier: x.tier, state: 'released', gpuBytes: 0, wasmHeapBytes: 0, idleMs: Math.round(performance.now() - x.lastUsed), releaseAfterMs: x.releaseAfterMs, loadMs: Math.round(x.loadMs) });
    }
    const pm = /** @type {any} */ (performance).memory;
    const jsHeapBytes = pm ? pm.usedJSHeapSize : null;
    let agentBytes = null;
    const timeout = this.o.agentMemoryTimeoutMs ?? 8000;
    const measure = /** @type {any} */ (performance).measureUserAgentSpecificMemory;
    const full = o.detail === 'full' || o.agentMemory === true;
    if (full && timeout > 0 && measure && globalThis.crossOriginIsolated) {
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

  /** Bytes in local storage for each model: its installed tiers' files (a file shared by two models counts for both)
   *  plus partial downloads of an install in progress. */
  async perModelBytes() {
    const store = await this.storeP, have = await store.list();
    /** @type {Record<string, Set<string>>} */ const keys = {};
    for (const m of await store.markers()) for (const k of m.keys) (keys[m.model] ??= new Set()).add(k);
    for (const [id, ks] of this.installKeys) for (const k of ks) (keys[id] ??= new Set()).add(k);
    /** @type {Record<string, number>} */ const out = {};
    for (const [id, ks] of Object.entries(keys)) { let n = 0; for (const k of ks) n += have.get(k) ?? have.get(k + '.part') ?? 0; out[id] = n; }
    return out;
  }
}

/** A cached runtime file is kept unless the recipe index says the file now has another size (new code after a deploy).
 *  Compared by the stored Content-Length: reading the body would pull e.g. the 15 MB ONNX Runtime wasm into memory.
 *  @param {Response | undefined} hit @param {number | undefined} want */
function runtimeCurrent(hit, want) {
  const have = hit?.headers.get('content-length');
  return !!hit && (want === undefined || have == null || Number(have) === want);
}

/** "en" -> "en-US" when the model lists "en-US": the model's language for a requested BCP 47 tag (case-insensitive; a tag
 *  matches when equal, or when one is a prefix of the other at a subtag boundary), or undefined.
 *  @param {string} want @param {string[]} langs */
export function matchLanguage(want, langs) {
  const w = want.toLowerCase();
  return langs.find((l) => l.toLowerCase() === w) ?? langs.find((l) => { const x = l.toLowerCase(); return x.startsWith(w + '-') || w.startsWith(x + '-'); });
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
  /** @param {Host} host @param {string} id @param {Resolved} resolved @param {Plan} plan */
  constructor(host, id, resolved, plan) {
    this.host = host; this.id = id; this.resolved = resolved; this.plan = plan;
    this.worker = new Worker(new URL('../engine/host-worker.js', import.meta.url), { type: 'module', name: 'tts-' + id });
    /** @type {Map<number, { resolve: (v: any) => void, reject: (e: any) => void }>} */ this.waiting = new Map();
    this.seq = 0; this.dead = false; this.busy = false; this.lastUsed = performance.now(); this.loadMs = 0; this.reload = false;
    host.live.add(this);
    /** @type {any} */ this.info = null;
    /** @type {ReturnType<typeof setTimeout> | null} */ this.idle = null;
    this.worker.onmessage = ({ data }) => {
      if (data.type === 'progress') { this.host.state(this.id, this.busy ? 'speaking' : 'loading', data.stage); return; }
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
    if (this.host.loaded.get(this.id) === this) { this.host.loaded.delete(this.id); this.kill(); this.host.state(this.id, 'error', err.message); }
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
    const ms = this.host.releaseFor(this.id); // the only timer the host keeps: no polling while idle
    if (ms > 0) this.idle = setTimeout(() => { if (!this.busy && this.host.loaded.get(this.id) === this) this.host.release(this.id).catch(() => {}); }, ms);
  }
  clearIdle() { if (this.idle) clearTimeout(this.idle); this.idle = null; }

  /** Asks the adapter to free GPU buffers / sessions, then terminates the worker (which frees its WASM heaps for certain). */
  async close() {
    this.clearIdle();
    // gpu tier: the adapter's dispose() destroys the device and its buffers at once. Other tiers hold only WASM heaps and
    // workers, which die with this worker: terminate straight away, so the memory starts coming back now (it takes the
    // browser about a second to return a terminated worker's heaps to the OS).
    if (!this.dead && this.plan.tier === 'gpu') await Promise.race([this.call({ op: 'unload' }).catch(() => {}), new Promise((r) => setTimeout(r, 3000))]);
    this.kill();
  }
  kill() {
    this.clearIdle();
    this.dead = true;
    this.host.live.delete(this);
    this.worker.terminate();
    for (const w of this.waiting.values()) w.reject(new Error('model unloaded'));
    this.waiting.clear();
  }
}
