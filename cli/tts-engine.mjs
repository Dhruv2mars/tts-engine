#!/usr/bin/env node
// tts-engine bridge: text-to-speech for agents that have a shell or an MCP client but no browser of their own.
// It drives a local headless Chromium-family browser (Helium, Chrome, Chromium, Edge, Brave) pointed at the tts-engine
// site over the DevTools protocol, so the model still runs in a browser on this machine (WebGPU, else WASM), and it
// writes the audio to a file. One file, no dependencies; runs on Bun or Node 22+.
//
//   tts-engine speak --model <hf repo> --text "..." [--voice v] [--seed n] [--format wav|opus|pcm] [--accept-license] [-o out.wav]
//   echo "text" | tts-engine speak --model <hf repo> -o out.wav
//   tts-engine list | resolve <repo> | install <repo> | resources | tools | call <tool> ['<json args>']
//   tts-engine mcp       stdio MCP server exposing the site's tools (from window.ttsEngineTools.list())
//   tts-engine status    browser, cache dir and background browser state
//   tts-engine stop      stop the background browser now
//
// Options: --url <site>  --browser <path>  --home <cache dir>  --no-gpu  --no-daemon  --idle <minutes>  --timeout <s>
// Env: TTS_ENGINE_URL, TTS_ENGINE_BROWSER, TTS_ENGINE_HOME, TTS_ENGINE_GPU=0, TTS_ENGINE_DAEMON=0,
//      TTS_ENGINE_IDLE_MINUTES, TTS_ENGINE_BROWSER_ARGS (extra browser switches), TTS_ENGINE_MCP_INLINE_BYTES.
// Tool flags: any tool argument as --<name> (--accept-license for accept_license). Ctrl-C, --timeout and MCP
// notifications/cancelled cancel the call in the page too (a download stops; what it fetched is kept for a resume).
//
// The browser profile (OPFS model cache) lives in <home>/profile (<home>/profile-nogpu with --no-gpu); <home> defaults
// to $XDG_CACHE_HOME/tts-engine or ~/.cache/tts-engine (%LOCALAPPDATA%\tts-engine on Windows). Unless --no-daemon,
// the browser keeps running in the background and exits after --idle minutes (default 5) without calls, so the next
// call skips the browser start and finds the page and model warm. The MCP server holds it for its whole session.
import { spawn } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath, pathToFileURL } from 'node:url';

const VERSION = '0.1.0';
const DEFAULT_URL = 'https://tts-engine.d2m.workers.dev';
const SELF = fileURLToPath(import.meta.url);
const CHUNK = 4_000_000; // base64 characters per DevTools message when pulling audio out of the page
const WARM_RELEASE_MS = 60_000; // daemon/MCP: keep a model in memory for a minute after a call (site default: 5 s)
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const now = () => performance.now();
const say = (s) => process.stderr.write(s + '\n');

class BridgeError extends Error {
  constructor(code, message, hint) { super(message); this.code = code; this.hint = hint; }
}

// ---------------------------------------------------------------- arguments and settings
const CLI_OPTS = new Set(['url', 'browser', 'home', 'gpu', 'daemon', 'idle', 'timeout', 'output', 'help', 'version', 'quiet']);
const camel = (s) => s.replace(/-([a-z])/g, (_, c) => c.toUpperCase());

export function parseArgs(argv) {
  const pos = [], opt = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--') { pos.push(...argv.slice(i + 1)); break; }
    if (a === '-o') { opt.output = argv[++i]; continue; }
    if (a === '-h') { opt.help = true; continue; }
    if (a === '-v') { opt.version = true; continue; }
    if (!a.startsWith('--') || a === '-') { pos.push(a); continue; }
    const eq = a.indexOf('=');
    let k = eq > 0 ? a.slice(2, eq) : a.slice(2);
    let v = eq > 0 ? a.slice(eq + 1) : undefined;
    if (v === undefined && k.startsWith('no-')) { opt[camel(k.slice(3))] = false; continue; }
    k = camel(k);
    if (v === undefined) v = ['help', 'version', 'quiet', 'gpu', 'daemon', 'acceptLicense'].includes(k) || i + 1 >= argv.length || /^--[a-z]/i.test(argv[i + 1]) ? true : argv[++i];
    opt[k] = v;
  }
  return { pos, opt };
}

function defaultHome() {
  if (process.platform === 'win32') return path.join(process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local'), 'tts-engine');
  return path.join(process.env.XDG_CACHE_HOME || path.join(os.homedir(), '.cache'), 'tts-engine');
}
const off = (v) => /^(0|false|off|no)$/i.test(String(v ?? ''));

function settings(opt) {
  const home = path.resolve(opt.home ?? process.env.TTS_ENGINE_HOME ?? defaultHome());
  const gpu = opt.gpu !== false && !off(process.env.TTS_ENGINE_GPU);
  const explicit = opt.browser ?? process.env.TTS_ENGINE_BROWSER;
  const cfg = {
    url: String(opt.url ?? process.env.TTS_ENGINE_URL ?? DEFAULT_URL).replace(/\/+$/, ''),
    home, gpu, profile: path.join(home, gpu ? 'profile' : 'profile-nogpu'),
    idleMs: Number(opt.idle ?? process.env.TTS_ENGINE_IDLE_MINUTES ?? 5) * 60_000,
    timeoutMs: Number(opt.timeout ?? 1800) * 1000,
    daemon: opt.daemon !== false && !off(process.env.TTS_ENGINE_DAEMON),
    quiet: !!opt.quiet,
    browserExplicit: !!explicit,
    extraArgs: (process.env.TTS_ENGINE_BROWSER_ARGS ?? '').split(/\s+/).filter(Boolean),
  };
  let browser;
  Object.defineProperty(cfg, 'browser', { enumerable: true, get: () => (browser ??= findBrowser(explicit)) });
  return cfg;
}
const files = (cfg) => ({ state: cfg.profile + '.daemon.json', used: cfg.profile + '.used', lock: cfg.profile + '.lock', log: cfg.profile + '.log' });

// ---------------------------------------------------------------- browser discovery
export function browserCandidates(platform = process.platform, env = process.env, home = os.homedir()) {
  if (platform === 'darwin') {
    const apps = ['Helium', 'Google Chrome', 'Chromium', 'Microsoft Edge', 'Brave Browser', 'Google Chrome Beta', 'Google Chrome Dev', 'Google Chrome Canary'];
    return apps.flatMap((a) => ['/Applications', path.join(home, 'Applications')].map((d) => d + '/' + a + '.app/Contents/MacOS/' + a));
  }
  if (platform === 'win32') {
    const roots = [env.LOCALAPPDATA, env.PROGRAMFILES || 'C:\\Program Files', env['PROGRAMFILES(X86)'] || 'C:\\Program Files (x86)'].filter(Boolean);
    const rels = ['imput\\Helium\\Application\\chrome.exe', 'Helium\\Application\\chrome.exe', 'Helium\\Application\\helium.exe',
      'Google\\Chrome\\Application\\chrome.exe', 'Chromium\\Application\\chrome.exe', 'Microsoft\\Edge\\Application\\msedge.exe',
      'BraveSoftware\\Brave-Browser\\Application\\brave.exe'];
    return rels.flatMap((r) => roots.map((root) => root + '\\' + r));
  }
  const names = ['helium', 'helium-browser', 'google-chrome-stable', 'google-chrome', 'chromium', 'chromium-browser',
    'microsoft-edge-stable', 'microsoft-edge', 'brave-browser', 'brave'];
  const dirs = [...(env.PATH ?? '').split(':').filter(Boolean), '/usr/bin', '/usr/local/bin', '/snap/bin', '/opt/google/chrome', '/opt/helium'];
  return [...names.flatMap((n) => dirs.map((d) => d + '/' + n)), '/opt/google/chrome/chrome', '/opt/microsoft/msedge/msedge', '/opt/brave.com/brave/brave'];
}

export function findBrowser(explicit) {
  if (explicit) {
    if (!fs.existsSync(explicit)) throw new BridgeError('no_browser', 'No browser at ' + explicit + '.', 'Pass --browser or TTS_ENGINE_BROWSER the path of a Chromium-family browser executable.');
    return explicit;
  }
  for (const p of browserCandidates()) { try { if (fs.statSync(p).isFile()) return p; } catch {} }
  throw new BridgeError('no_browser', 'No Chromium-family browser found (looked for Helium, Chrome, Chromium, Edge and Brave in the standard places).',
    'Install one, or pass --browser <path> or set TTS_ENGINE_BROWSER to its executable.');
}

// ---------------------------------------------------------------- DevTools protocol client
class CDP {
  static connect(url) {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(url);
      ws.onopen = () => resolve(new CDP(ws));
      ws.onerror = () => reject(new BridgeError('browser_unreachable', 'Cannot connect to the browser at ' + url + '.', 'Run "tts-engine stop", then retry.'));
    });
  }
  constructor(ws) {
    this.ws = ws; this.seq = 0; this.pending = new Map(); this.listeners = new Set(); this.closed = false;
    ws.onmessage = (ev) => this.#message(typeof ev.data === 'string' ? ev.data : Buffer.from(ev.data).toString());
    ws.onclose = () => { this.closed = true; for (const p of this.pending.values()) p.fail(new BridgeError('browser_closed', 'The browser connection closed.', 'Retry; run "tts-engine stop" if it repeats.')); this.pending.clear(); };
  }
  #message(data) {
    const m = JSON.parse(data);
    if (m.id !== undefined) {
      const p = this.pending.get(m.id);
      if (!p) return;
      this.pending.delete(m.id);
      if (m.error) p.fail(new Error(p.method + ': ' + m.error.message)); else p.done(m.result);
      return;
    }
    if (m.method === 'Target.detachedFromTarget' || m.method === 'Inspector.targetCrashed') {
      const sid = m.params?.sessionId ?? m.sessionId;
      for (const [id, p] of this.pending) if (p.sessionId === sid) { this.pending.delete(id); p.fail(new BridgeError('page_closed', 'The tts-engine page closed or crashed during ' + p.method + '.', 'Retry the call.')); }
    }
    for (const f of this.listeners) f(m);
  }
  send(method, params = {}, sessionId, timeoutMs = 60_000) {
    if (this.closed) return Promise.reject(new BridgeError('browser_closed', 'The browser connection is closed.'));
    const id = ++this.seq;
    return new Promise((resolve, reject) => {
      const timer = timeoutMs ? setTimeout(() => { this.pending.delete(id); reject(new BridgeError('timeout', method + ' took over ' + Math.round(timeoutMs / 1000) + ' s.', 'Raise --timeout (seconds).')); }, timeoutMs) : null;
      const settle = (f) => (v) => { if (timer) clearTimeout(timer); f(v); };
      this.pending.set(id, { method, sessionId, done: settle(resolve), fail: settle(reject) });
      this.ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
    });
  }
  on(f) { this.listeners.add(f); return () => this.listeners.delete(f); }
  close() { try { this.ws.close(); } catch {} }
}

// ---------------------------------------------------------------- launching and keeping a browser
function browserArgs(cfg) {
  return ['--headless', '--remote-debugging-port=0', '--user-data-dir=' + cfg.profile,
    '--no-first-run', '--no-default-browser-check', '--disable-extensions', '--disable-sync', '--mute-audio',
    '--autoplay-policy=no-user-gesture-required', '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
    ...(cfg.gpu ? ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'] : ['--disable-webgpu', '--disable-gpu']),
    ...cfg.extraArgs, 'about:blank'];
}

async function launchBrowser(cfg) {
  fs.mkdirSync(cfg.profile, { recursive: true });
  const portFile = path.join(cfg.profile, 'DevToolsActivePort');
  fs.rmSync(portFile, { force: true });
  const logFd = fs.openSync(files(cfg).log, 'w');
  const proc = spawn(cfg.browser, browserArgs(cfg), { stdio: ['ignore', logFd, logFd], windowsHide: true });
  fs.closeSync(logFd);
  let exited = null;
  proc.on('exit', (code, signal) => { exited = { code, signal }; });
  proc.on('error', (e) => { exited = { error: e.message }; });
  for (const t0 = Date.now(); ; await sleep(50)) {
    if (exited) {
      throw new BridgeError('browser_failed', 'The browser exited while starting (' + JSON.stringify(exited) + '); log: ' + files(cfg).log,
        'If another browser process uses ' + cfg.profile + ', run "tts-engine stop" or pass --home <other dir>.');
    }
    const lines = fs.existsSync(portFile) ? fs.readFileSync(portFile, 'utf8').split('\n') : [];
    if (lines.length >= 2 && lines[1].startsWith('/devtools/')) return { proc, port: Number(lines[0]), ws: 'ws://127.0.0.1:' + Number(lines[0]) + lines[1].trim() };
    if (Date.now() - t0 > 30_000) { proc.kill(); throw new BridgeError('browser_failed', 'The browser did not open its DevTools port within 30 s; log: ' + files(cfg).log); }
  }
}

async function closeBrowser(ws, proc) {
  try { const c = await CDP.connect(ws); await c.send('Browser.close', {}, undefined, 5000).catch(() => {}); c.close(); } catch {}
  if (!proc) return;
  for (let i = 0; i < 100 && proc.exitCode === null && proc.signalCode === null; i++) await sleep(50);
  if (proc.exitCode === null && proc.signalCode === null) proc.kill('SIGKILL');
}

const alive = (pid) => { try { process.kill(pid, 0); return true; } catch (e) { return e.code === 'EPERM'; } };
const touch = (cfg) => { try { fs.writeFileSync(files(cfg).used, String(Date.now())); } catch {} };
const readJson = (p) => { try { return JSON.parse(fs.readFileSync(p, 'utf8')); } catch { return null; } };

/** The background browser for cfg.profile if it is up: { keeperPid, browserPid, port, ws, browser }, else null. */
async function liveDaemon(cfg) {
  const f = files(cfg), s = readJson(f.state);
  if (!s) return null;
  if (!alive(s.keeperPid)) { fs.rmSync(f.state, { force: true }); return null; }
  if (s.error) { fs.rmSync(f.state, { force: true }); throw new BridgeError('browser_failed', s.error, s.hint); }
  if (!s.port) return null; // starting
  try {
    const r = await fetch('http://127.0.0.1:' + s.port + '/json/version', { signal: AbortSignal.timeout(3000) });
    return { ...s, ws: (await r.json()).webSocketDebuggerUrl };
  } catch { return null; }
}

/** A browser to talk to: the background one (started if needed), or with --no-daemon a private one closed afterwards. */
async function ensureBrowser(cfg) {
  const f = files(cfg);
  fs.mkdirSync(cfg.home, { recursive: true });
  const t0 = Date.now();
  let started = false;
  for (;;) {
    const s = await liveDaemon(cfg);
    if (s && cfg.browserExplicit && s.browser !== cfg.browser) { await stopDaemon(cfg); continue; }
    if (s) { touch(cfg); return { ws: s.ws, mode: 'daemon', started, browser: s.browser, close: async () => {} }; }
    if (!cfg.daemon) {
      const b = await launchBrowser(cfg);
      return { ws: b.ws, mode: 'oneshot', started: true, browser: cfg.browser, close: () => closeBrowser(b.ws, b.proc) };
    }
    let locked = false;
    try { fs.mkdirSync(f.lock); locked = true; } catch {
      try { if (Date.now() - fs.statSync(f.lock).mtimeMs > 60_000) fs.rmSync(f.lock, { recursive: true, force: true }); } catch {}
    }
    if (locked) {
      try {
        if (!(await liveDaemon(cfg))) {
          const conf = { browser: cfg.browser, home: cfg.home, profile: cfg.profile, gpu: cfg.gpu, idleMs: cfg.idleMs, extraArgs: cfg.extraArgs };
          fs.rmSync(f.state, { force: true });
          touch(cfg);
          spawn(process.execPath, [SELF, '__keeper', JSON.stringify(conf)], { detached: true, stdio: 'ignore', windowsHide: true }).unref();
          started = true;
          for (const t1 = Date.now(); Date.now() - t1 < 45_000 && !(await liveDaemon(cfg)); ) await sleep(100);
        }
      } finally { fs.rmSync(f.lock, { recursive: true, force: true }); }
    } else await sleep(200);
    if (Date.now() - t0 > 90_000) throw new BridgeError('browser_failed', 'The background browser did not start within 90 s; log: ' + f.log, 'Run with --no-daemon to see the error directly.');
  }
}

async function stopDaemon(cfg) {
  const f = files(cfg), s = readJson(f.state);
  if (!s?.keeperPid || !alive(s.keeperPid)) { fs.rmSync(f.state, { force: true }); return false; }
  if (s.port) await closeBrowser('ws://127.0.0.1:' + s.port + (s.wsPath ?? ''), null).catch(() => {});
  for (let i = 0; i < 100 && alive(s.keeperPid); i++) await sleep(50);
  if (alive(s.keeperPid)) { try { process.kill(s.keeperPid); } catch {} }
  if (s.browserPid && alive(s.browserPid)) { try { process.kill(s.browserPid, 'SIGKILL'); } catch {} }
  fs.rmSync(f.state, { force: true });
  return true;
}

/** Detached process that owns the background browser and closes it after idleMs without calls. */
async function keeper(conf) {
  const cfg = { ...conf, url: '' };
  Object.defineProperty(cfg, 'browser', { value: conf.browser });
  const f = files(cfg);
  let b;
  try { b = await launchBrowser(cfg); } catch (e) {
    fs.writeFileSync(f.state, JSON.stringify({ keeperPid: process.pid, error: e.message, hint: e.hint }));
    setTimeout(() => process.exit(1), 5000); // let a waiting client read the error
    return;
  }
  const wsPath = new URL(b.ws).pathname;
  fs.writeFileSync(f.state, JSON.stringify({ keeperPid: process.pid, browserPid: b.proc.pid, port: b.port, wsPath, browser: cfg.browser, gpu: cfg.gpu, startedAt: new Date().toISOString(), idleMs: cfg.idleMs }));
  const mine = () => readJson(f.state)?.keeperPid === process.pid;
  b.proc.on('exit', () => { if (mine()) fs.rmSync(f.state, { force: true }); process.exit(0); });
  let closing = false;
  const shutdown = async () => {
    if (closing) return;
    closing = true;
    await closeBrowser(b.ws, b.proc);
    if (mine()) fs.rmSync(f.state, { force: true });
    process.exit(0);
  };
  process.on('SIGTERM', shutdown);
  process.on('SIGINT', shutdown);
  setInterval(() => {
    const used = Number(fs.existsSync(f.used) ? fs.readFileSync(f.used, 'utf8') : 0) || 0;
    if (Date.now() - used > cfg.idleMs) shutdown();
  }, 5000);
}

// ---------------------------------------------------------------- the site page
class Site {
  static async open(cdp, url) {
    const target = url + '/?ui=0';
    const { targetInfos } = await cdp.send('Target.getTargets');
    let t = targetInfos.find((x) => x.type === 'page' && x.url.startsWith(target));
    const created = !t;
    if (!t) t = await cdp.send('Target.createTarget', { url: target });
    const { sessionId } = await cdp.send('Target.attachToTarget', { targetId: t.targetId, flatten: true });
    const site = new Site(cdp, sessionId, target, created);
    await cdp.send('Runtime.enable', {}, sessionId).catch(() => {});
    return site;
  }
  constructor(cdp, sessionId, target, created) { this.cdp = cdp; this.sessionId = sessionId; this.target = target; this.created = created; /** @type {Set<string>} */ this.calls = new Set(); }

  async eval(expression, timeoutMs = 60_000) {
    const r = await this.cdp.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, this.sessionId, timeoutMs);
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
    return r.result?.value;
  }

  /** Waits until window.ttsEngineTools is ready (navigating to the site if the tab is elsewhere). */
  async ready(timeoutMs = 120_000) {
    const t0 = Date.now();
    let navigated = false;
    for (;;) {
      const r = await this.eval('(() => { const d = document.documentElement.dataset; if (!location.href.startsWith(' + JSON.stringify(this.target) + ')) return { away: location.href };'
        + ' if (d.engineState === "error") return { error: d.engineError || "engine failed to start" };'
        + ' if (!window.ttsEngineTools) return null;'
        + ' return window.ttsEngineTools.ready.then(() => ({ ok: true, isolated: self.crossOriginIsolated }), (e) => ({ error: String(e && e.message || e) })); })()', 30_000).catch(() => null);
      if (r?.ok) return r;
      if (r?.error) throw new BridgeError('engine_error', 'The tts-engine page failed to start: ' + r.error, 'Check --url, then retry.');
      if (r?.away && !navigated && !r.away.startsWith('about:blank') || (r?.away && Date.now() - t0 > 5000 && !navigated)) {
        navigated = true;
        await this.cdp.send('Page.navigate', { url: this.target }, this.sessionId).catch(() => {});
      }
      if (Date.now() - t0 > timeoutMs) throw new BridgeError('site_unreachable', 'The tts-engine page at ' + this.target + ' did not become ready in ' + Math.round(timeoutMs / 1000) + ' s.', 'Check --url and the network; the page needs to load once from the site.');
      await sleep(150);
    }
  }

  /** Runs fn; if the page navigated or reloaded underneath (context destroyed), waits for it and retries once. */
  async retry(fn) {
    try { return await fn(); } catch (e) {
      if (!/context|Cannot find|Target closed|navigat/i.test(String(e.message))) throw e;
      await this.ready();
      return fn();
    }
  }

  tools() { return this.retry(() => this.eval('window.ttsEngineTools.list()')); }

  /** One tool call in the page, under an AbortController kept as window.__ttsAbort[id] so that abort(id) cancels it there
   *  (Ctrl-C, --timeout, MCP notifications/cancelled): the page stops the generation and the download it started. after
   *  is JavaScript run on the result r before it is returned. */
  call(name, args, timeoutMs, id = randomUUID(), after = '') {
    const I = JSON.stringify(id);
    this.calls.add(id);
    const expr = '(async () => { const c = new AbortController(); (window.__ttsAbort ||= new Map()).set(' + I + ', c);'
      + ' try { const r = await window.ttsEngineTools.call(' + JSON.stringify(name) + ', ' + JSON.stringify(args ?? {}) + ', { signal: c.signal });' + after + ' return r; }'
      + ' finally { window.__ttsAbort.delete(' + I + '); } })()';
    return this.retry(() => this.eval(expr, timeoutMs)).catch(async (e) => {
      if (e?.code === 'timeout') { await this.abort(id); e.message += ' The call was cancelled in the page; what it downloaded is kept and the next call resumes.'; }
      throw e;
    }).finally(() => this.calls.delete(id));
  }

  /** Cancels a call started by call() (no-op when it has finished). */
  abort(id) { return this.eval('void window.__ttsAbort?.get(' + JSON.stringify(id) + ')?.abort()', 5000).catch(() => {}); }
  abortAll() { return Promise.all([...this.calls].map((id) => this.abort(id))); }

  /** speak, with the audio bytes pulled out of the page in chunks: { res, bytes }. */
  async speak(args, timeoutMs, callId) {
    const id = randomUUID();
    const res = await this.call('speak', { ...args, delivery: 'inline' }, timeoutMs, callId,
      ' if (r && r.ok && typeof r.base64 === "string") { (window.__ttsBridge ||= new Map()).set(' + JSON.stringify(id) + ', r.base64); r.base64Length = r.base64.length; delete r.base64; }');
    if (!res?.ok) return { res };
    const t0 = now();
    let b64 = '';
    try {
      for (let i = 0; i < res.base64Length; i += CHUNK) b64 += await this.eval('window.__ttsBridge.get(' + JSON.stringify(id) + ').slice(' + i + ', ' + (i + CHUNK) + ')');
    } finally { await this.eval('window.__ttsBridge.delete(' + JSON.stringify(id) + ')').catch(() => {}); }
    delete res.base64Length;
    return { res, bytes: Buffer.from(b64, 'base64'), transferMs: Math.round(now() - t0) };
  }

  /** Prints install progress to stderr while fn runs. */
  async withProgress(quiet, fn) {
    if (quiet) return fn();
    const name = '__ttsBridgeProgress';
    let last = 0;
    const offEv = this.cdp.on((m) => {
      if (m.method !== 'Runtime.bindingCalled' || m.sessionId !== this.sessionId || m.params?.name !== name) return;
      const p = JSON.parse(m.params.payload);
      if (Date.now() - last < 2000 && p.phase === 'download') return;
      last = Date.now();
      const pct = p.totalBytes ? ' ' + Math.round((100 * p.loadedBytes) / p.totalBytes) + '%' : '';
      say('tts-engine: ' + p.modelId + ' ' + p.phase + pct + ' (' + (p.loadedBytes / 1e6).toFixed(1) + ' / ' + (p.totalBytes / 1e6).toFixed(1) + ' MB)');
    });
    await this.cdp.send('Runtime.addBinding', { name }, this.sessionId).catch(() => {});
    await this.eval('(() => { if (window.__ttsBridgeHooked) return; window.__ttsBridgeHooked = true; window.ttsEngineTools.ready.then(() => window.ttsEngine.on((e) => { if (e.type === "install-progress") try { window.' + name + '(JSON.stringify(e.progress)); } catch {} })); })()').catch(() => {});
    try { return await fn(); } finally { offEv(); }
  }
}

/** Opens the browser and page, runs fn(site, info), and lets go of them. */
async function withSite(cfg, fn) {
  const t0 = now();
  const b = await ensureBrowser(cfg);
  const t1 = now();
  const cdp = await CDP.connect(b.ws);
  const lease = b.mode === 'daemon' ? setInterval(() => touch(cfg), 15_000) : null;
  // Ctrl-C: cancel the call in the page (else a download would go on in the background browser); the call then returns
  // { ok: false, error: { code: "aborted" } } as usual. A second Ctrl-C, or 5 s without an answer, exits at once.
  let site = null, interrupted = false;
  const onInt = () => {
    if (interrupted || !site) process.exit(130);
    interrupted = true;
    say('tts-engine: cancelling (Ctrl-C again to quit now)');
    site.abortAll();
    setTimeout(() => process.exit(130), 5000).unref();
  };
  process.on('SIGINT', onInt);
  try {
    site = await Site.open(cdp, cfg.url);
    await site.ready();
    const info = { mode: b.mode, browser: b.browser, gpu: cfg.gpu, warm: !b.started && !site.created, browserMs: Math.round(t1 - t0), pageMs: Math.round(now() - t1) };
    return await fn(site, info);
  } finally {
    process.off('SIGINT', onInt);
    if (lease) clearInterval(lease);
    if (b.mode === 'daemon') touch(cfg);
    cdp.close();
    await b.close();
  }
}

// ---------------------------------------------------------------- speak to a file (CLI and MCP)
function coerce(opt, tool) {
  const props = tool?.inputSchema?.properties ?? {};
  const args = {};
  for (const [key, v] of Object.entries(opt)) {
    if (CLI_OPTS.has(key) || v === undefined) continue;
    // --accept-license -> acceptLicense -> the schema's accept_license; camelCase names (releaseAfterMs) stay
    const k = key in props ? key : key.replace(/[A-Z]/g, (c) => '_' + c.toLowerCase()) in props ? key.replace(/[A-Z]/g, (c) => '_' + c.toLowerCase()) : key;
    const type = [].concat(props[k]?.type ?? 'string')[0];
    if ((type === 'integer' || type === 'number') && String(v).trim() !== '' && Number.isFinite(Number(v))) args[k] = Number(v);
    else if (type === 'boolean') args[k] = v === true || v === 'true';
    else args[k] = v === true ? '' : String(v);
  }
  return args;
}

function outPath(out, filename, dir) {
  if (!out) return path.resolve(dir, filename);
  const p = path.resolve(out);
  if (/[\\/]$/.test(out) || (fs.existsSync(p) && fs.statSync(p).isDirectory())) return path.join(p, filename);
  return p;
}

async function speakToFile(site, cfg, info, args, out, dir, callId) {
  const t0 = now();
  const a = { ...args };
  delete a.delivery;
  if (a.releaseAfterMs === undefined && info.mode === 'daemon') a.releaseAfterMs = WARM_RELEASE_MS;
  const { res, bytes, transferMs } = await site.withProgress(cfg.quiet, () => site.speak(a, cfg.timeoutMs, callId));
  if (!res?.ok) return { res };
  const sha = createHash('sha256').update(bytes).digest('hex');
  if (sha !== res.sha256 || bytes.length !== res.bytes) throw new BridgeError('transfer_error', 'The audio read from the page does not match its sha256 (' + sha + ' vs ' + res.sha256 + ').', 'Retry the call.');
  let file = null;
  if (out !== '-') {
    file = outPath(out, res.filename, dir);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, bytes);
  }
  const { ok, delivery: _d, ...rest } = res;
  const result = {
    ok, path: file, ...rest,
    bridge: { url: cfg.url, browser: info.browser, mode: info.mode, warm: info.warm, gpuAllowed: info.gpu,
      timings: { browserMs: info.browserMs, pageMs: info.pageMs, speakMs: Math.round(now() - t0 - (transferMs ?? 0)), transferMs, totalMs: Math.round(now()) } },
  };
  return { res: result, bytes };
}

// ---------------------------------------------------------------- CLI
const HELP = 'tts-engine ' + VERSION + ': text-to-speech in a local headless browser (model runs on this machine).\n\n'
  + 'Usage:\n'
  + '  tts-engine speak --model <hf repo> --text "..." [--voice v] [--seed n] [--format wav|opus|pcm] [--language l] [-o out.wav|dir/|-]\n'
  + '                  [--accept-license]   (models whose licence restricts use, e.g. Supertonic 3: needed for the first download)\n'
  + '  echo "text" | tts-engine speak --model <hf repo> -o out.wav\n'
  + '  tts-engine list                 featured and installed models\n'
  + '  tts-engine resolve <repo>       can this Hugging Face repo run here? (metadata only)\n'
  + '  tts-engine install <repo>       download a model into the browser cache [--accept-license]\n'
  + '  tts-engine resources            memory, storage, loaded models [--detail full: also the page\'s own memory, slow]\n'
  + '  tts-engine tools                tool definitions with JSON Schemas\n'
  + '  tts-engine call <tool> [json]   any tool by name\n'
  + '  tts-engine mcp                  stdio MCP server with the same tools\n'
  + '  tts-engine status | stop        background browser state / stop it now\n\n'
  + 'Options: --url <site> (default ' + DEFAULT_URL + ')  --browser <path>  --home <dir>  --no-gpu  --no-daemon\n'
  + '         --idle <minutes, default 5>  --timeout <seconds, default 1800>  --quiet\n'
  + 'Prints JSON on stdout (speak: path, bytes, sha256, durationMs, tier, timings); exit 0 when ok, 1 when the tool failed, 2 on a bridge error.\n'
  + 'Ctrl-C or --timeout cancels the call in the page too; a download keeps what it fetched and the next call resumes it.\n';

async function readStdin() {
  const chunks = [];
  for await (const c of process.stdin) chunks.push(c);
  return Buffer.concat(chunks).toString('utf8');
}

function print(obj, code) {
  return new Promise(() => process.stdout.write(JSON.stringify(obj, null, 2) + '\n', () => process.exit(code ?? (obj?.ok === false ? 1 : 0))));
}

const ALIAS = { list: 'list_models', resolve: 'resolve_model', install: 'install_model', load: 'load_model', resources: 'get_resources', unload: 'unload_model', uninstall: 'uninstall_model' };

async function main(argv) {
  const [cmd = 'help', ...rest] = argv;
  if (cmd === '__keeper') return keeper(JSON.parse(rest[0]));
  const { pos, opt } = parseArgs(rest);
  if (opt.version || cmd === '--version' || cmd === '-v') { process.stdout.write(VERSION + '\n'); return; }
  if (opt.help || ['help', '--help', '-h'].includes(cmd)) { process.stdout.write(HELP); return; }
  const cfg = settings(opt);
  if (cmd === 'mcp') return mcp(cfg);
  if (cmd === 'stop') {
    const stopped = [];
    for (const gpu of [true, false]) { const c = { ...cfg, gpu, profile: path.join(cfg.home, gpu ? 'profile' : 'profile-nogpu') }; if (await stopDaemon(c)) stopped.push(c.profile); }
    return print({ ok: true, stopped });
  }
  if (cmd === 'status') {
    const daemons = {};
    for (const gpu of [true, false]) {
      const c = { ...cfg, gpu, profile: path.join(cfg.home, gpu ? 'profile' : 'profile-nogpu') };
      const s = await liveDaemon(c).catch((e) => ({ error: e.message }));
      daemons[gpu ? 'gpu' : 'nogpu'] = s ? { running: !s.error, ...s, ws: undefined, lastUsedAgoS: Math.round((Date.now() - Number(readJson(files(c).used) ?? 0)) / 1000) } : { running: false };
    }
    let browser = null, browserError;
    try { browser = cfg.browser; } catch (e) { browserError = e.message; }
    return print({ ok: true, version: VERSION, url: cfg.url, browser, browserError, home: cfg.home, daemons });
  }
  const tool = cmd === 'speak' ? 'speak' : cmd === 'tools' ? null : cmd === 'call' ? pos.shift() : ALIAS[cmd];
  if (tool === undefined) { process.stderr.write('Unknown command "' + cmd + '".\n\n' + HELP); process.exit(2); }

  let text;
  if (cmd === 'speak') {
    text = opt.text ?? (pos.length ? pos.join(' ') : undefined);
    if (text === undefined || text === '-') {
      if (process.stdin.isTTY) return print({ ok: false, error: { code: 'invalid_input', message: 'No text: pass --text "..." or pipe it on stdin.' } }, 2);
      text = (await readStdin()).replace(/\r?\n$/, '');
    }
  }
  // withSite must return before anything exits the process: it closes a --no-daemon browser on the way out.
  const done = await withSite(cfg, async (site, info) => {
    if (cmd === 'tools') return { json: await site.tools(), code: 0 };
    if (cmd === 'speak') {
      const defs = await site.tools();
      const args = coerce({ ...opt, text: undefined }, defs.find((t) => t.name === 'speak'));
      args.text = text;
      const { res, bytes } = await speakToFile(site, cfg, info, args, opt.output, process.cwd());
      return { json: res, bytes: res.ok && opt.output === '-' ? bytes : null };
    }
    let args;
    if (cmd === 'call') args = pos[0] ? JSON.parse(pos[0]) : coerce(opt, (await site.tools()).find((t) => t.name === tool));
    else if (['resolve', 'install', 'load', 'uninstall', 'unload'].includes(cmd)) {
      args = coerce(opt, (await site.tools()).find((t) => t.name === tool));
      if (pos[0]) args.model = pos[0];
    } else args = {};
    return { json: await site.withProgress(cfg.quiet, () => site.call(tool, args, cfg.timeoutMs)) };
  });
  if (done.bytes) {
    process.stderr.write(JSON.stringify(done.json, null, 2) + '\n');
    return new Promise(() => process.stdout.write(done.bytes, () => process.exit(0)));
  }
  return print(done.json, done.code);
}

// ---------------------------------------------------------------- MCP server (stdio, JSON-RPC 2.0, one message per line)
const PROTOCOLS = ['2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05'];

async function mcp(cfg) {
  const inlineMax = Number(process.env.TTS_ENGINE_MCP_INLINE_BYTES ?? 1_000_000);
  const audioDir = path.join(cfg.home, 'audio');
  let proto = '2025-06-18';
  let session = null; // Promise<{ b, cdp, site, info, defs }>
  const open = () => {
    session ??= (async () => {
      const t0 = now();
      const b = await ensureBrowser(cfg);
      const t1 = now();
      const cdp = await CDP.connect(b.ws);
      const site = await Site.open(cdp, cfg.url);
      await site.ready();
      const defs = await site.tools();
      const info = { mode: b.mode, browser: b.browser, gpu: cfg.gpu, warm: !b.started && !site.created, browserMs: Math.round(t1 - t0), pageMs: Math.round(now() - t1) };
      cdp.on(() => {});
      const s = { b, cdp, site, info, defs };
      cdp.ws.addEventListener('close', () => { if (session && s === current) session = null; });
      current = s;
      return s;
    })().catch((e) => { session = null; throw e; });
    return session;
  };
  let current = null;
  const lease = setInterval(() => { if (cfg.daemon) touch(cfg); }, 15_000);
  open().catch((e) => say('tts-engine mcp: ' + e.message));

  const send = (m) => process.stdout.write(JSON.stringify(m) + '\n');
  const toolList = (defs) => defs.map((t) => {
    const tool = { name: t.name, title: t.title, description: t.description, inputSchema: t.inputSchema, annotations: t.annotations };
    if (t.name === 'speak') {
      const props = { ...t.inputSchema.properties };
      delete props.delivery;
      props.output = { type: 'string', description: 'Where to write the audio file on this machine: a file path, or a directory (keeps the default name). Default: ' + audioDir + path.sep + '<filename>.' };
      tool.inputSchema = { ...t.inputSchema, properties: props };
      tool.description = t.description.replace(/ delivery: .*?(?=Always returns)/s, ' ')
        + ' Over MCP the audio is always written to a file on this machine: the result has its absolute path, and the audio also comes back as an audio content block when it is at most ' + inlineMax + ' bytes.';
    }
    return tool;
  });

  const calls = new Map(); // JSON-RPC id -> in-page call id, for notifications/cancelled
  const cancelled = new Set();
  async function callTool(name, args, rpcId) {
    const s = await open();
    if (cfg.daemon) touch(cfg);
    const callId = randomUUID();
    calls.set(rpcId, { site: s.site, callId });
    try { return await runTool(s, name, args, callId); } finally { calls.delete(rpcId); }
  }

  async function runTool(s, name, args, callId) {
    if (name === 'speak') {
      const { output, ...rest } = args ?? {};
      const { res, bytes } = await speakToFile(s.site, { ...cfg, quiet: true }, s.info, rest, output, audioDir, callId);
      const content = [{ type: 'text', text: JSON.stringify(res) }];
      if (res.ok) {
        const mime = String(res.mimeType ?? '').split(';')[0] || 'application/octet-stream';
        if (bytes.length <= inlineMax && res.format !== 'pcm' && proto >= '2025-03-26') content.push({ type: 'audio', data: bytes.toString('base64'), mimeType: mime });
        if (proto >= '2025-06-18') content.push({ type: 'resource_link', uri: pathToFileURL(res.path).href, name: path.basename(res.path), mimeType: mime, size: bytes.length });
      }
      s.info = { ...s.info, warm: true, browserMs: 0, pageMs: 0 };
      return { content, structuredContent: res, isError: !res.ok };
    }
    const res = await s.site.call(name, args ?? {}, cfg.timeoutMs, callId);
    return { content: [{ type: 'text', text: JSON.stringify(res) }], structuredContent: res, isError: !res?.ok };
  }

  async function handle(m) {
    const { id, method, params } = m;
    try {
      if (method === 'initialize') {
        proto = PROTOCOLS.includes(params?.protocolVersion) ? params.protocolVersion : PROTOCOLS[1];
        return send({ jsonrpc: '2.0', id, result: {
          protocolVersion: proto, capabilities: { tools: { listChanged: false } },
          serverInfo: { name: 'tts-engine', title: 'tts-engine (browser TTS bridge)', version: VERSION },
          instructions: 'Text-to-speech that runs in a headless browser on this machine (' + cfg.url + '). Call speak with a Hugging Face model id and text; it returns the path of the audio file. First use of a model downloads it (tens to hundreds of MB); later calls use the cache. list_models gives featured ids.',
        } });
      }
      if (method === 'ping') return send({ jsonrpc: '2.0', id, result: {} });
      if (method === 'tools/list') return send({ jsonrpc: '2.0', id, result: { tools: toolList((await open()).defs) } });
      if (method === 'tools/call') {
        const result = await callTool(params?.name, params?.arguments, id);
        if (cancelled.delete(id)) return; // the client cancelled it: no response (MCP cancellation)
        return send({ jsonrpc: '2.0', id, result });
      }
      if (method === 'notifications/cancelled') {
        // Cancel the call in the page: a generation stops, and so does a download it started (what it fetched is kept).
        const c = calls.get(params?.requestId);
        if (c) { cancelled.add(params.requestId); await c.site.abort(c.callId); }
        return;
      }
      if (id !== undefined) send({ jsonrpc: '2.0', id, error: { code: -32601, message: 'Method not found: ' + method } });
    } catch (e) {
      if (id === undefined) return;
      if (method === 'tools/call') {
        const res = { ok: false, error: { code: e.code ?? 'bridge_error', message: e.message, ...(e.hint ? { hint: e.hint } : {}) } };
        return send({ jsonrpc: '2.0', id, result: { content: [{ type: 'text', text: JSON.stringify(res) }], structuredContent: res, isError: true } });
      }
      send({ jsonrpc: '2.0', id, error: { code: -32603, message: e.message } });
    }
  }

  const rl = createInterface({ input: process.stdin });
  const inflight = new Set();
  rl.on('line', (line) => {
    if (!line.trim()) return;
    let m;
    try { m = JSON.parse(line); } catch { return send({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } }); }
    for (const msg of [].concat(m)) { const p = handle(msg); inflight.add(p); p.finally(() => inflight.delete(p)); }
  });
  rl.on('close', async () => {
    await Promise.allSettled([...inflight]);
    clearInterval(lease);
    const s = await session?.catch(() => null);
    if (s) { if (cfg.daemon) touch(cfg); s.cdp.close(); await s.b.close(); }
    process.exit(0);
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === SELF || process.argv[1] && fs.realpathSync(process.argv[1]) === fs.realpathSync(SELF)) {
  main(process.argv.slice(2)).catch((e) => print({ ok: false, error: { code: e.code ?? 'bridge_error', message: e.message, ...(e.hint ? { hint: e.hint } : {}) } }, 2));
}
