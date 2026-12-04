// Agent end-to-end test: drives the page in headless Helium the way an agent would, through
//   (a) WebMCP (browser-native document.modelContext; tools invoked over the CDP WebMCP domain, as an agent harness does),
//   (b) window.ttsEngineTools.call,
//   (c) URL mode with delivery=download,
// with WebGPU on and off, each path on a fresh browser profile so its first call is a cold speak.
//
// Usage: bun bench/agent-e2e/run.mjs [baseUrl] [--mock] [--gpu=on,off] [--paths=webmcp,js,url] [--model=id] [--json=out.json]
// No baseUrl: starts the local dev server (server.mjs) on a free port.
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { launch } from './lib.mjs';
import { renderDocs } from '../../public/agent/docs.js';

const argv = process.argv.slice(2);
const opt = (/** @type {string} */ k, /** @type {string} */ d) => argv.find((a) => a.startsWith('--' + k + '='))?.split('=')[1] ?? d;
const mock = argv.includes('--mock');
const gpus = opt('gpu', 'on,off').split(',');
const paths = opt('paths', 'webmcp,js,url').split(',');
const jsonOut = opt('json', '');
const CALL_MS = 10 * 60_000;
const TEXT = 'The quick brown fox jumps over the lazy dog. Agents can fetch speech from this page.';
const LONG = Array.from({ length: 6 }, (_, i) => 'Paragraph ' + (i + 1) + ' of a longer request, to make sure the engine splits long input into chunks and still returns one clean file.').join(' ');

let base = argv.find((a) => !a.startsWith('--'));
/** @type {import('node:child_process').ChildProcess | null} */
let server = null;
if (!base) {
  server = spawn('bun', ['server.mjs'], { cwd: new URL('../../', import.meta.url).pathname, env: { ...process.env, PORT: '0' }, stdio: ['ignore', 'pipe', 'inherit'] });
  const line = await createInterface({ input: /** @type {any} */ (server.stdout) })[Symbol.asyncIterator]().next();
  base = String(line.value).match(/http:\/\/127\.0\.0\.1:\d+/)?.[0];
  if (!base) throw new Error('dev server did not print its URL: ' + line.value);
}
base = base.replace(/\/$/, '');
const q = mock ? 'mock=1' : '';
const sha = (/** @type {Uint8Array} */ b) => createHash('sha256').update(b).digest('hex');

/** Expected model list: registry.json (real host) or the mock's list. */
async function registryIds() {
  if (mock) return ['mock-tone'];
  const r = await fetch(base + '/registry.json');
  if (!r.ok) throw new Error('GET /registry.json ' + r.status);
  const j = await r.json();
  const arr = Array.isArray(j) ? j : j.models ?? Object.values(j);
  return arr.map((/** @type {any} */ m) => m.id).sort();
}

/** Parse the sample rate the container declares. @param {Uint8Array} b @param {string} format */
function declaredRate(b, format) {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (format === 'wav') return String.fromCharCode(...b.subarray(0, 4)) === 'RIFF' ? dv.getUint32(24, true) : null;
  if (format === 'opus') {
    const i = Buffer.from(b).indexOf('OpusHead');
    return i >= 0 ? dv.getUint32(i + 12, true) : null; // input_sample_rate field
  }
  return null;
}

/**
 * Check one speak result plus its bytes. Returns a list of failures (empty = pass).
 * @param {any} res @param {Uint8Array} bytes @param {{ text: string, format: string, model: any }} want @param {import('playwright').Page} page
 */
async function checkAudio(res, bytes, want, page) {
  const f = [];
  if (!res?.ok) return ['speak failed: ' + JSON.stringify(res?.error ?? res).slice(0, 300)];
  if (sha(bytes) !== res.sha256) f.push('sha256 mismatch');
  if (bytes.length !== res.bytes) f.push('bytes ' + bytes.length + ' != ' + res.bytes);
  if (res.sampleRate !== want.model.sampleRate) f.push('sampleRate ' + res.sampleRate + ' != registry ' + want.model.sampleRate);
  const rate = declaredRate(bytes, want.format);
  if (rate !== null && rate !== want.model.sampleRate) f.push('container rate ' + rate + ' != ' + want.model.sampleRate);
  if (!res.filename?.match(new RegExp('^' + res.model + '-' + res.voice + '-' + res.sha256.slice(0, 12) + '\\.'))) f.push('filename ' + res.filename);
  const dec = await page.evaluate(async (b64) => {
    const buf = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer;
    try {
      const a = await new OfflineAudioContext(1, 1, 48000).decodeAudioData(buf);
      const d = a.getChannelData(0);
      let s = 0, peak = 0;
      for (let i = 0; i < d.length; i++) { s += d[i] * d[i]; peak = Math.max(peak, Math.abs(d[i])); }
      return { ms: a.duration * 1000, rms: Math.sqrt(s / d.length), peak };
    } catch (e) { return { error: String(e) }; }
  }, Buffer.from(bytes).toString('base64'));
  if ('error' in dec) f.push('decode: ' + dec.error);
  else {
    if (Math.abs(dec.ms - res.durationMs) > Math.max(80, res.durationMs * 0.03)) f.push('decoded ' + Math.round(dec.ms) + ' ms vs reported ' + Math.round(res.durationMs));
    const words = want.text.trim().split(/\s+/).length;
    const perWord = dec.ms / words;
    if (perWord < 120 || perWord > 1500) f.push('implausible duration ' + Math.round(dec.ms) + ' ms for ' + words + ' words');
    if (dec.rms < 0.003 || dec.peak < 0.02) f.push('near-silent audio (rms ' + dec.rms.toFixed(4) + ')');
  }
  for (const k of ['tier', 'timings']) if (res[k] == null) f.push('missing ' + k);
  return f;
}

/** @param {any} r */
const memSum = (r) => (r?.memory?.gpuBytes ?? 0) + (r?.memory?.wasmHeapBytes ?? 0);
const numbersOk = (/** @type {any} */ r) => r && typeof r.memory?.gpuBytes === 'number' && typeof r.memory?.wasmHeapBytes === 'number' &&
  typeof r.storage?.usedBytes === 'number' && typeof r.storage?.quotaBytes === 'number' && Array.isArray(r.loaded) && typeof r.backend?.webgpu === 'boolean';

/**
 * One path x GPU setting on a fresh profile.
 * @param {string} path @param {boolean} gpu
 */
async function runPath(path, gpu) {
  const row = { path, gpu: gpu ? 'on' : 'off', checks: /** @type {Record<string, string>} */ ({}), notes: /** @type {string[]} */ ([]), consoleErrors: /** @type {string[]} */ ([]) };
  const downloads = await mkdtemp(tmpdir() + '/tts-e2e-dl-');
  const b = await launch({ gpu, downloads, args: path === 'webmcp' ? ['--enable-features=WebMCP'] : [] });
  const pass = (/** @type {string} */ k, /** @type {string[]} */ fails) => { row.checks[k] = fails.length ? 'FAIL: ' + fails.join('; ') : 'ok'; };
  try {
    const page = await b.context.newPage();
    page.on('console', (m) => { if (m.type() === 'error') row.consoleErrors.push(m.text().slice(0, 300)); });
    page.on('pageerror', (e) => row.consoleErrors.push('pageerror: ' + String(e.message).slice(0, 300)));
    const ids = await registryIds();

    /** @type {(name: string, args: Record<string, unknown>) => Promise<{ res: any, bytes?: Uint8Array }>} */
    let call;
    if (path === 'url') {
      await page.goto(base + '/?' + q); // only used to decode audio
      call = async (name, args) => {
        // Each URL-mode call is a fresh page load in the same profile, as an agent opening a link would do.
        const page = await b.context.newPage();
        page.on('console', (m) => { if (m.type() === 'error') row.consoleErrors.push(m.text().slice(0, 300)); });
        page.on('pageerror', (e) => row.consoleErrors.push('pageerror: ' + String(e.message).slice(0, 300)));
        const params = new URLSearchParams({ tool: name, ...Object.fromEntries(Object.entries(args).map(([k, v]) => [k, String(v)])) });
        if (mock) params.set('mock', '1');
        const dl = name === 'speak' && args.delivery === 'download' ? page.waitForEvent('download', { timeout: CALL_MS }) : null;
        for (let attempt = 1; ; attempt++) {
          try { await page.goto(base + '/?' + params); break; }
          catch (e) {
            // Headless Helium aborts (and redirects to about:blank) the first navigation of a tab opened right after a
            // download completes; the page and the tool are not involved. Wait, retry, and record it.
            const msg = String(/** @type {Error} */ (e).message);
            if (attempt >= 3 || !/ERR_ABORTED|interrupted by another navigation/.test(msg)) throw e;
            row.notes.push('retried navigation (' + name + '): ' + msg.split('\n')[0].slice(0, 80));
            await new Promise((r) => setTimeout(r, 1000));
          }
        }
        await page.waitForFunction(() => ['done', 'error'].includes(document.documentElement.dataset.toolState ?? ''), null, { timeout: CALL_MS });
        const res = JSON.parse(await page.locator('#tool-result').textContent() ?? 'null');
        if (!dl) { await page.close(); return { res }; }
        const d = await dl;
        const file = downloads + '/' + d.suggestedFilename();
        await d.saveAs(file);
        if (d.suggestedFilename() !== res.filename) row.notes.push('download name ' + d.suggestedFilename() + ' != ' + res.filename);
        await page.close();
        return { res, bytes: new Uint8Array(await readFile(file)) };
      };
    } else {
      await page.goto(base + '/?' + q);
      await page.waitForFunction(() => /** @type {any} */ (window).ttsEngineTools, null, { timeout: 60_000 });
      if (path === 'js') {
        call = async (name, args) => ({ res: await page.evaluate(([n, a]) => /** @type {any} */ (window).ttsEngineTools.call(n, a), /** @type {const} */ ([name, args])) });
      } else {
        const api = await page.waitForFunction(() => /** @type {any} */ (window).ttsEngineWebMcp, null, { timeout: 30_000 }).then((h) => h.jsonValue());
        if (api.api !== 'document') throw new Error('page did not register with document.modelContext: ' + JSON.stringify(api));
        const cdp = await b.context.newCDPSession(page);
        /** @type {Map<string, any>} */
        const tools = new Map();
        /** @type {Map<string, (e: any) => void>} */
        const waiting = new Map();
        /** @type {Map<string, any>} */
        const early = new Map();
        cdp.on('WebMCP.toolsAdded', (e) => { for (const t of e.tools) tools.set(t.name, t); });
        cdp.on('WebMCP.toolResponded', (e) => { const w = waiting.get(e.invocationId); if (w) w(e); else early.set(e.invocationId, e); });
        await cdp.send('WebMCP.enable');
        const t0 = Date.now();
        while (tools.size < 6 && Date.now() - t0 < 10_000) await new Promise((r) => setTimeout(r, 100));
        row.notes.push('webmcp tools: ' + [...tools.keys()].sort().join(','));
        const frameId = /** @type {any} */ (await cdp.send('Page.getFrameTree')).frameTree.frame.id;
        call = async (name, args) => {
          const t = tools.get(name);
          if (!t) throw new Error('tool ' + name + ' not registered over WebMCP');
          const { invocationId } = /** @type {any} */ (await cdp.send('WebMCP.invokeTool', { frameId, ...(t.toolId ? { toolId: t.toolId } : { toolName: name }), input: args }));
          const e = early.get(invocationId) ?? await new Promise((resolve, reject) => {
            const timer = setTimeout(() => reject(new Error(name + ' timed out')), CALL_MS);
            waiting.set(invocationId, (ev) => { clearTimeout(timer); resolve(ev); });
          });
          if (e.status !== 'Completed') return { res: { ok: false, error: { code: 'webmcp_' + e.status, message: e.errorText } } };
          return { res: typeof e.output === 'string' ? JSON.parse(e.output) : e.output };
        };
      }
    }

    // 1. Cold speak on a fresh profile, as the very first call.
    const format = path === 'url' ? (mock ? 'wav' : 'opus') : 'wav';
    const delivery = path === 'url' ? 'download' : 'inline';
    const model0 = ids[0];
    let models = /** @type {any[]} */ ([]);
    const t0 = Date.now();
    const s1 = await call('speak', { model: model0, text: TEXT, seed: 42, format, delivery });
    row.notes.push('cold speak ' + ((Date.now() - t0) / 1000).toFixed(1) + ' s, tier ' + s1.res?.tier);
    // 2. list_models returns the registry.
    const lm = await call('list_models', {});
    models = lm.res?.models ?? [];
    const got = models.map((m) => m.id).sort();
    pass('list_models', lm.res?.ok && JSON.stringify(got) === JSON.stringify(ids) ? [] : ['got ' + JSON.stringify(got) + ' want ' + JSON.stringify(ids)]);
    const m0 = models.find((m) => m.id === model0) ?? { sampleRate: NaN };
    const bytes1 = s1.bytes ?? (s1.res?.base64 ? new Uint8Array(Buffer.from(s1.res.base64, 'base64')) : new Uint8Array());
    const audioPage = path === 'url' ? page : page; // decoding happens in the page either way
    pass('speak (cold)', await checkAudio(s1.res, bytes1, { text: TEXT, format, model: m0 }, audioPage));
    if (path !== 'url' && !m0.loaded && s1.res?.ok) row.notes.push('list_models says ' + model0 + ' not loaded right after speak');
    // 3. Same seed, same bytes.
    const s2 = await call('speak', { model: model0, text: TEXT, seed: 42, format, delivery });
    pass('same seed = same sha256', s2.res?.ok && s2.res.sha256 === s1.res?.sha256 ? [] : ['second sha ' + s2.res?.sha256 + ' vs ' + s1.res?.sha256]);
    // 3b. Long text (JS path only: it is the same handler on every path).
    if (path === 'js') {
      const sl = await call('speak', { model: model0, text: LONG, seed: 1, format: 'wav', delivery: 'inline' });
      pass('long text', await checkAudio(sl.res, new Uint8Array(Buffer.from(sl.res?.base64 ?? '', 'base64')), { text: LONG, format: 'wav', model: m0 }, page));
      const bad = await call('speak', { model: 'no-such-model', text: 'x' });
      pass('error is actionable', bad.res?.ok === false && bad.res.error?.code === 'unknown_model' && JSON.stringify(bad.res.error.valid?.sort()) === JSON.stringify(ids) ? [] : [JSON.stringify(bad.res)]);
      const docs = await (await fetch(base + '/llms.txt')).text();
      pass('/llms.txt = generated', docs === renderDocs({ title: 'tts-engine' }) ? [] : ['served /llms.txt differs from renderDocs(); run bun bench/agent-e2e/gen-docs.mjs']);
    }
    // 4. Resources are numbers.
    const gr = await call('get_resources', {});
    const r1 = gr.res?.resources;
    pass('get_resources', gr.res?.ok && numbersOk(r1) ? [] : [JSON.stringify(gr.res).slice(0, 300)]);
    row.notes.push('loaded mem ' + (memSum(r1) / 1e6).toFixed(1) + ' MB (gpu ' + ((r1?.memory?.gpuBytes ?? 0) / 1e6).toFixed(1) + ', wasm ' + ((r1?.memory?.wasmHeapBytes ?? 0) / 1e6).toFixed(1) + '), webgpu=' + r1?.backend?.webgpu);
    // 5. unload_model frees memory.
    const ul = await call('unload_model', { model: model0 });
    const r2 = ul.res?.resources;
    if (path === 'url') {
      // Each URL-mode call is its own page load, so nothing a previous call loaded is still in memory:
      // the check is that a fresh page holds no model and unload_model still answers.
      pass('unload_model frees', ul.res?.ok && memSum(r2) === 0 && r2.loaded.length === 0 ? [] : [JSON.stringify(ul.res).slice(0, 300)]);
    } else pass('unload_model frees', ul.res?.ok && memSum(r1) > 0 && memSum(r2) < memSum(r1) && !r2.loaded.some((/** @type {any} */ l) => l.model === model0)
      ? [] : ['before ' + memSum(r1) + ' after ' + memSum(r2) + ' loaded ' + JSON.stringify(r2?.loaded)]);
    if (gpu === false && r1?.backend?.webgpu) row.notes.push('WebGPU still reported with GPU off');
    if (gpu === false && s1.res?.tier === 'gpu') pass('cpu tier when GPU off', ['tier gpu']);
  } catch (e) {
    row.checks.run = 'FAIL: ' + String(/** @type {Error} */ (e).message).split('\n')[0].slice(0, 300);
  } finally {
    await b.close().catch(() => {});
    await rm(downloads, { recursive: true, force: true });
  }
  return row;
}

const rows = [];
try {
  for (const g of gpus) for (const p of paths) {
    const row = await runPath(p, g === 'on');
    rows.push(row);
    console.error('[' + p + ' gpu ' + g + '] ' + JSON.stringify(row));
  }
} finally { server?.kill(); }

const label = { webmcp: '(a) WebMCP', js: '(b) ttsEngineTools.call', url: '(c) URL mode + download' };
const keys = [...new Set(rows.flatMap((r) => Object.keys(r.checks)))];
console.log('\nbase ' + base + (mock ? ' (mock host)' : '') + '\n');
console.log('| path | GPU | ' + keys.join(' | ') + ' | console errors | result |');
console.log('|' + ' --- |'.repeat(keys.length + 4));
let failed = 0;
for (const r of rows) {
  const bad = Object.values(r.checks).some((v) => v.startsWith('FAIL')) || r.consoleErrors.length > 0;
  failed += bad ? 1 : 0;
  console.log('| ' + label[/** @type {'js'} */ (r.path)] + ' | ' + r.gpu + ' | ' + keys.map((k) => (r.checks[k] ?? '-').startsWith('FAIL') ? 'FAIL' : r.checks[k] ?? '-').join(' | ') + ' | ' + r.consoleErrors.length + ' | ' + (bad ? 'FAIL' : 'PASS') + ' |');
}
for (const r of rows) {
  const fails = Object.entries(r.checks).filter(([, v]) => v.startsWith('FAIL'));
  if (fails.length || r.consoleErrors.length || r.notes.length) console.log('\n' + label[/** @type {'js'} */ (r.path)] + ' gpu ' + r.gpu + ':\n' + [...fails.map(([k, v]) => '  ' + k + ': ' + v), ...r.consoleErrors.map((c) => '  console: ' + c), ...r.notes.map((n) => '  note: ' + n)].join('\n'));
}
if (jsonOut) await Bun.write(jsonOut, JSON.stringify({ base, mock, rows }, null, 2));
process.exit(failed ? 1 : 0);
