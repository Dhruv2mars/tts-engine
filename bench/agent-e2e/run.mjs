// Agent end-to-end test: drives the page in headless Helium the way an agent would, on a fresh profile per
// interface and GPU setting, and checks every interface returns working audio and the same JSON shapes.
//   bridge  UI SDK agent bridge (window.uiAgent): add a model by repo id, install, speak, read the result, save the file
//   webmcp  explicit WebMCP tools invoked over the CDP WebMCP domain (Helium needs --enable-features=WebMCP),
//           plus UI SDK's own snapshot/act tools over WebMCP
//   js      window.ttsEngineTools.call on /?ui=0
//   url     URL mode (/?tool=...) with delivery=download; also proves the UI bundle is never fetched
//
// Usage: bun bench/agent-e2e/run.mjs [baseUrl] [--dev] [--mock] [--gpu=on,off] [--paths=bridge,webmcp,js,url]
//        [--model=<repo>] [--unsupported=<repo>] [--json=out.json]
// Without baseUrl it runs `bun run build` and serves dist/ statically with the isolation headers (vite preview);
// --dev uses the Vite dev server instead (its first visit can reload the page while it optimizes dependencies).
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { launch, open, startServer } from './lib.mjs';
import { siteDocs } from '../../vite.config.ts'; // renderDocs() plus the shell/MCP bridge section, as the build writes them

const argv = process.argv.slice(2);
const opt = (k, d) => argv.find((a) => a.startsWith('--' + k + '='))?.slice(k.length + 3) ?? d;
const mock = argv.includes('--mock');
const gpus = opt('gpu', 'on,off').split(',');
const paths = opt('paths', 'bridge,webmcp,js,url').split(',');
const UNSUPPORTED = opt('unsupported', mock ? 'someone/pytorch-only' : 'suno/bark-small');
const ALIAS = mock ? null : { from: 'hexgrad/Kokoro-82M', to: 'onnx-community/Kokoro-82M-v1.0-ONNX' };
const KOKORO = 'onnx-community/Kokoro-82M-v1.0-ONNX';
const RAIL = 'Supertone/supertonic-3'; // OpenRAIL-M: first download needs accept_license
const RELEASE_WAIT_MS = 20_000; // default releaseAfterMs is 5000; the release takes under a second, and the UI's Resources readout can lag up to 8 s (resources() waits for measureUserAgentSpecificMemory)
const CALL_MS = 15 * 60_000;
const TEXT = 'The quick brown fox jumps over the lazy dog. Agents can fetch speech from this page.';
const UI_CHUNK = /\/src\/ui\/|\/assets\/main-[^/]*\.js|node_modules\/\.vite\/deps\/react|\/react-dom/;

let base = argv.find((a) => !a.startsWith('--'));
let server = null;
if (!base) {
  const port = String(20000 + Math.floor(Math.random() * 20000));
  if (!argv.includes('--dev')) {
    const build = Bun.spawnSync(['bun', 'run', 'build'], { cwd: new URL('../../', import.meta.url).pathname, stdout: 'ignore', stderr: 'pipe' });
    if (build.exitCode) throw new Error('bun run build failed: ' + build.stderr.toString().slice(-500));
  }
  server = await startServer('bunx', argv.includes('--dev') ? ['vite', '--port', port, '--strictPort', '--host', '127.0.0.1']
    : ['vite', 'preview', '--port', port, '--strictPort', '--host', '127.0.0.1']);
  base = server.url;
}
base = base.replace(/\/$/, '');
const q = (extra = '') => '/?' + [mock ? 'mock=1' : '', extra].filter(Boolean).join('&');
const sha = (b) => createHash('sha256').update(b).digest('hex');

function declaredRate(b, format) {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (format === 'wav') return String.fromCharCode(...b.subarray(0, 4)) === 'RIFF' ? dv.getUint32(24, true) : null;
  if (format === 'opus') { const i = Buffer.from(b).indexOf('OpusHead'); return i >= 0 ? dv.getUint32(i + 12, true) : null; }
  return null;
}

/** Decode in the browser and check the result against the bytes. Returns failures (empty = pass). */
async function checkAudio(res, bytes, { text, format, sampleRate }, page) {
  const f = [];
  if (!res?.ok && res?.status !== 'done') return ['speak failed: ' + JSON.stringify(res?.error ?? res).slice(0, 300)];
  if (sha(bytes) !== res.sha256) f.push('sha256 of bytes != result.sha256');
  if (bytes.length !== res.bytes) f.push('bytes ' + bytes.length + ' != ' + res.bytes);
  if (res.sampleRate !== sampleRate) f.push('sampleRate ' + res.sampleRate + ' != model ' + sampleRate);
  const rate = declaredRate(bytes, format);
  if (rate !== null && rate !== sampleRate && !(format === 'opus' && rate === 48000)) f.push('container rate ' + rate);
  for (const k of ['sha256', 'bytes', 'durationMs', 'sampleRate', 'tier', 'timings', 'filename']) if (res[k] == null) f.push('missing ' + k);
  const dec = await page.evaluate(async (b64) => {
    const buf = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer;
    try {
      const a = await new OfflineAudioContext(1, 1, 48000).decodeAudioData(buf);
      const d = a.getChannelData(0);
      let s = 0;
      for (let i = 0; i < d.length; i++) s += d[i] * d[i];
      return { ms: a.duration * 1000, rms: Math.sqrt(s / d.length) };
    } catch (e) { return { error: String(e) }; }
  }, Buffer.from(bytes).toString('base64'));
  if (dec.error) { if (format !== 'pcm') f.push('decode: ' + dec.error); return f; }
  if (Math.abs(dec.ms - res.durationMs) > Math.max(100, res.durationMs * 0.05)) f.push('decoded ' + Math.round(dec.ms) + ' ms vs reported ' + Math.round(res.durationMs));
  const perWord = dec.ms / text.trim().split(/\s+/).length;
  if (perWord < 100 || perWord > 1500) f.push('implausible duration ' + Math.round(dec.ms) + ' ms for ' + text.split(/\s+/).length + ' words');
  if (!(dec.rms > 0.003)) f.push('near-silent audio, rms ' + dec.rms);
  return f;
}

const memSum = (r) => (r?.memory?.gpuBytes ?? 0) + (r?.memory?.wasmHeapBytes ?? 0);
const numbersOk = (r) => r && ['gpuBytes', 'wasmHeapBytes'].every((k) => typeof r.memory?.[k] === 'number') && typeof r.storage?.usedBytes === 'number'
  && typeof r.storage?.quotaBytes === 'number' && Array.isArray(r.loaded) && typeof r.backend?.webgpu === 'boolean' && typeof r.busy === 'boolean';
const T = (ms) => new Promise((r) => setTimeout(r, ms));

function watch(page, row) {
  if (process.env.E2E_DEBUG) {
    page.on('framenavigated', (f) => { if (f === page.mainFrame()) console.error('[nav]', f.url()); });
    page.on('console', (m) => console.error('[console]', m.type(), m.text().slice(0, 300)));
  }
  page.on('console', (m) => {
    if (m.type() !== 'error') return;
    // Looking up a repo that does not exist makes Hugging Face answer 401/404, which the browser logs; that call is deliberate.
    if (row.expectMissing && /Failed to load resource: .* (401|404)/.test(m.text())) row.notes.push('expected: ' + m.text().slice(0, 120));
    else row.consoleErrors.push(m.text().slice(0, 300));
  });
  page.on('pageerror', (e) => row.consoleErrors.push('pageerror: ' + String(e.message).slice(0, 300)));
  return page;
}

/** WebMCP client over the DevTools protocol, the way an agent harness calls page tools. */
async function webmcpClient(context, page) {
  const cdp = await context.newCDPSession(page);
  const tools = new Map(), waiting = new Map(), early = new Map();
  cdp.on('WebMCP.toolsAdded', (e) => { for (const t of e.tools) tools.set(t.name, t); });
  cdp.on('WebMCP.toolsRemoved', (e) => { for (const t of e.tools ?? []) tools.delete(t.name); });
  cdp.on('WebMCP.toolResponded', (e) => { const w = waiting.get(e.invocationId); if (w) w(e); else early.set(e.invocationId, e); });
  await cdp.send('WebMCP.enable');
  const frameId = (await cdp.send('Page.getFrameTree')).frameTree.frame.id;
  return {
    tools,
    async ready(n) { const t0 = Date.now(); while (tools.size < n && Date.now() - t0 < 15_000) await T(100); return [...tools.keys()].sort(); },
    async call(name, input) {
      const t = tools.get(name);
      if (!t) throw new Error('tool ' + name + ' not registered over WebMCP');
      const { invocationId } = await cdp.send('WebMCP.invokeTool', { frameId, ...(t.toolId ? { toolId: t.toolId } : { toolName: name }), input });
      const e = early.get(invocationId) ?? await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error(name + ' timed out')), CALL_MS);
        waiting.set(invocationId, (ev) => { clearTimeout(timer); resolve(ev); });
      });
      if (e.status !== 'Completed') return { ok: false, error: { code: 'webmcp_' + e.status, message: e.errorText } };
      return typeof e.output === 'string' ? JSON.parse(e.output) : e.output;
    },
  };
}

async function runPath(path, gpu) {
  const row = { path, gpu: gpu ? 'on' : 'off', checks: {}, notes: [], consoleErrors: [] };
  const pass = (k, fails) => { row.checks[k] = fails.length ? 'FAIL: ' + fails.join('; ') : 'ok'; };
  const downloads = await mkdtemp(tmpdir() + '/tts-e2e-dl-');
  const b = await launch({ gpu, downloads, args: path === 'webmcp' ? ['--enable-features=WebMCP'] : [] });
  try {
    const page = watch(await b.page(), row);
    let call;
    if (path === 'url') {
      await open(page, base + q('ui=0'));
      call = async (name, args, { network } = {}) => {
        const p = watch(await b.context.newPage(), row);
        const urls = [];
        p.on('request', (r) => urls.push(r.url()));
        const params = new URLSearchParams({ tool: name, ...Object.fromEntries(Object.entries(args).map(([k, v]) => [k, String(v)])) });
        if (mock) params.set('mock', '1');
        const dl = name === 'speak' && args.delivery === 'download' ? p.waitForEvent('download', { timeout: CALL_MS }) : null;
        await p.goto(base + '/?' + params);
        await p.waitForFunction(() => ['done', 'error'].includes(document.documentElement.dataset.toolState ?? ''), null, { timeout: CALL_MS });
        const res = JSON.parse((await p.locator('#tool-result').textContent()) ?? 'null');
        const ms = Number(await p.evaluate(() => document.documentElement.dataset.toolMs ?? NaN)); // the call, without the page load
        const after = name === 'speak' ? await p.evaluate(() => window.ttsEngine?.resources?.().then((r) => ({ loaded: r.loaded, mem: r.memory.gpuBytes + r.memory.wasmHeapBytes }))).catch(() => null) : null;
        const freed = after ? after.loaded.length === 0 && after.mem === 0 : undefined;
        if (network) network.push(...urls);
        if (!dl || !res?.ok) { await p.close(); return { res, after, freed, ms }; }
        const d = await dl;
        const file = downloads + '/' + d.suggestedFilename();
        await d.saveAs(file);
        if (d.suggestedFilename() !== res.filename) row.notes.push('download name ' + d.suggestedFilename() + ' != ' + res.filename);
        await p.close();
        return { res, after, freed, ms, bytes: new Uint8Array(await readFile(file)) };
      };
    } else if (path === 'js') {
      await open(page, base + q('ui=0'));
      await page.waitForFunction(() => window.ttsEngineTools, null, { timeout: 60_000 });
      call = async (name, args) => page.evaluate(async ([n, a]) => { const t0 = performance.now(); const res = await window.ttsEngineTools.call(n, a); return { res, ms: performance.now() - t0 }; }, [name, args]);
    } else if (path === 'webmcp') {
      await open(page, base + q());
      const reg = await page.waitForFunction(() => window.ttsEngineWebMcp, null, { timeout: 30_000 }).then((h) => h.jsonValue());
      if (reg.api !== 'document') throw new Error('no document.modelContext in this browser: ' + JSON.stringify(reg));
      await page.waitForFunction(() => window.uiAgent, null, { timeout: 30_000 });
      const client = await webmcpClient(b.context, page);
      row.notes.push('webmcp tools: ' + (await client.ready(10)).join(','));
      call = async (name, args) => { const t0 = Date.now(); const res = await client.call(name, args); return { res, ms: Date.now() - t0 }; };
      row.webmcp = client;
    } else if (path === 'bridge') {
      return await runBridge(b, page, row, downloads);
    }

    const lm = await call('list_models', {});
    const models = lm.res?.models ?? [];
    const featured = models.find((m) => m.id === opt('model', '')) ?? models.find((m) => m.runnable && m.support === 'recipe') ?? models.find((m) => m.runnable);
    pass('list_models', lm.res?.ok && featured ? [] : ['no runnable model in ' + JSON.stringify(lm.res).slice(0, 300)]);
    if (!featured) return row;
    row.notes.push('model ' + featured.id + ', activeTier ' + featured.activeTier);
    await fixChecks(path, call, page, row, pass, featured);
    const format = path === 'url' && !mock ? 'opus' : 'wav';
    const delivery = path === 'url' ? 'download' : 'inline';
    const t0 = Date.now();
    const s1 = await call('speak', { model: featured.id, text: TEXT, seed: 42, format, delivery });
    row.notes.push('cold speak ' + ((Date.now() - t0) / 1000).toFixed(1) + ' s, tier ' + s1.res?.tier + ', ' + s1.res?.bytes + ' bytes');
    const bytes1 = s1.bytes ?? new Uint8Array(Buffer.from(s1.res?.base64 ?? '', 'base64'));
    pass('speak', await checkAudio(s1.res, bytes1, { text: TEXT, format, sampleRate: featured.sampleRate }, page));
    if (!gpu && s1.res?.tier === 'gpu') pass('cpu tier with GPU off', ['tier gpu']);
    const network = [];
    const s2 = await call('speak', { model: featured.id, text: TEXT, seed: 42, format, delivery }, { network });
    pass('same seed = same sha256', s2.res?.ok && s2.res.sha256 === s1.res?.sha256 ? [] : ['second ' + s2.res?.sha256 + ' vs ' + s1.res?.sha256]);
    // Idle release (default 5 s): the model is freed and listed as released; the next request reloads it and says so.
    // URL mode: each call is its own page, so the check runs inside one URL-mode page that is kept open.
    {
      let probe = call, keep = null;
      if (path === 'url') {
        keep = watch(await b.context.newPage(), row);
        // releaseAfterMs given: URL mode otherwise frees the model before it reports done (checked below as well)
        const params = new URLSearchParams({ tool: 'speak', model: featured.id, text: TEXT, seed: '42', format, delivery: 'url', releaseAfterMs: '1500', ...(mock ? { mock: '1' } : {}) });
        await keep.goto(base + '/?' + params);
        await keep.waitForFunction(() => ['done', 'error'].includes(document.documentElement.dataset.toolState ?? ''), null, { timeout: CALL_MS });
        probe = async (n, a) => ({ res: await keep.evaluate(([n, a]) => window.ttsEngineTools.call(n, a), [n, a]) });
      }
      const rowOf = (r) => r?.res?.resources?.loaded?.find((l) => l.model === featured.id);
      let rel = null;
      for (const t0 = Date.now(); Date.now() - t0 < RELEASE_WAIT_MS; await T(500)) { rel = await probe('get_resources', {}); if (rowOf(rel)?.state === 'released') break; }
      const rr = rowOf(rel);
      const s3 = await probe('speak', { model: featured.id, text: TEXT, seed: 42, format, delivery: path === 'url' ? 'url' : delivery, releaseAfterMs: 60_000 });
      const after = rowOf(await probe('get_resources', {}));
      const t = s3.res?.timings;
      pass('idle release: released -> reload -> loaded', rr?.state === 'released' && rr.gpuBytes === 0 && rr.wasmHeapBytes === 0 && memSum(rel.res.resources) === 0
        && s3.res?.ok && t?.reload === true && t.loadMs > 0 && s3.res.sha256 === s1.res?.sha256 && after?.state === 'loaded' && after.releaseAfterMs === 60_000
        ? [] : [JSON.stringify({ released: rr, mem: rel?.res?.resources?.memory, speak: s3.res?.ok ? { reload: t?.reload, loadMs: t?.loadMs, same: s3.res.sha256 === s1.res?.sha256 } : s3.res?.error, after }).slice(0, 400)]);
      if (rr) row.notes.push('released after idle; reload ' + Math.round(t?.loadMs ?? -1) + ' ms (last load ' + rr.loadMs + ' ms)');
      await keep?.close();
    }
    if (ALIAS) {
      const al = await call('resolve_model', { model: ALIAS.from });
      pass('canonical alias resolves', al.res?.ok && al.res.model?.id === ALIAS.to && al.res.model.resolvedFrom === ALIAS.from && al.res.model.runnable && String(al.res.model.aliasNote ?? '').length > 15
        ? [] : [JSON.stringify(al.res).slice(0, 300)]);
    }
    if (path === 'url') {
      const ui = network.filter((u) => UI_CHUNK.test(u));
      pass('URL mode loads no UI bundle (warm)', ui.length ? ui.slice(0, 3) : []);
      pass('URL mode speak frees the model before done', s2.res?.ok && s2.freed === true ? [] : ['resources after done: ' + JSON.stringify(s2.after).slice(0, 200)]);
      row.notes.push('warm URL-mode requests: ' + network.filter((u) => u.startsWith(base)).map((u) => u.slice(base.length).split('?')[0]).join(' '));
    }
    const rs = await call('resolve_model', { model: UNSUPPORTED });
    const reason = rs.res?.ok ? rs.res.model?.unsupportedReason : rs.res?.error?.message;
    pass('resolve_model unsupported has reason', (rs.res?.ok ? rs.res.model?.runnable === false : ['unsupported_model', 'unknown_model'].includes(rs.res?.error?.code)) && String(reason ?? '').length > 15
      ? [] : [JSON.stringify(rs.res).slice(0, 300)]);
    row.notes.push(UNSUPPORTED + ': ' + String(reason).slice(0, 140));
    row.expectMissing = true;
    const bad = await call('speak', { model: 'missing/no-such-model-' + Date.now(), text: 'x' });
    await T(300);
    row.expectMissing = false;
    pass('unknown model error lists featured', bad.res?.ok === false && Array.isArray(bad.res.error?.valid) && bad.res.error.valid.includes(featured.id) ? [] : [JSON.stringify(bad.res).slice(0, 200)]);
    if (path === 'js') {
      const [llms, agents] = await Promise.all(['/llms.txt', '/agents.md'].map((p) => fetch(base + p).then((r) => r.text())));
      pass('/llms.txt + /agents.md = generated from tools', llms === siteDocs('llms') && agents === siteDocs('agents') ? [] : ['served docs differ from siteDocs(); run bun run build']);
    }
    const gr = await call('get_resources', {});
    const r1 = gr.res?.resources;
    pass('get_resources numbers', gr.res?.ok && numbersOk(r1) ? [] : [JSON.stringify(gr.res).slice(0, 300)]);
    if (r1) row.notes.push('loaded mem ' + (memSum(r1) / 1e6).toFixed(1) + ' MB (gpu ' + (r1.memory.gpuBytes / 1e6).toFixed(1) + ', wasm ' + (r1.memory.wasmHeapBytes / 1e6).toFixed(1) + '), webgpu ' + r1.backend.webgpu);
    if (!gpu && r1?.backend?.webgpu) pass('WebGPU off', ['host reports webgpu true']);
    const ul = await call('unload_model', { model: featured.id });
    const r2 = ul.res?.resources;
    if (path === 'url') pass('unload_model (own page: nothing loaded)', ul.res?.ok && r2 && r2.loaded.length === 0 ? [] : [JSON.stringify(ul.res).slice(0, 300)]);
    else pass('unload_model frees', ul.res?.ok && memSum(r1) > 0 && memSum(r2) < memSum(r1) && !r2.loaded.some((l) => l.model === featured.id)
      ? [] : ['before ' + memSum(r1) + ' after ' + memSum(r2) + ' ' + JSON.stringify(r2?.loaded)]);
    if (path === 'webmcp') {
      const snap = await call('snapshot', {});
      const arr = Array.isArray(snap.res) ? snap.res : [];
      const a = await call('act', { steps: [{ ref: 'Text', action: 'setValue', args: ['Set over WebMCP.'] }] });
      const after = await page.evaluate(() => window.uiAgent.snapshot().find((c) => c.label === 'Text')?.value);
      pass('UI SDK snapshot/act over WebMCP', arr.some((c) => c.label === 'Speech result') && a.res?.ok && after === 'Set over WebMCP.' ? [] : [JSON.stringify(a.res).slice(0, 200)]);
    }
  } catch (e) {
    row.checks.run = 'FAIL: ' + String(e.message).split('\n')[0].slice(0, 300);
  } finally {
    await b.close().catch(() => {});
    await rm(downloads, { recursive: true, force: true });
  }
  return row;
}

/** Checks for the abortable install, fast get_resources, unknown_model, licence acceptance and Kokoro language fixes. */
async function fixChecks(path, call, page, row, pass, featured) {
  const g = await call('get_resources', {});
  pass('get_resources fast (< 500 ms)', g.res?.ok && Number.isFinite(g.ms) && g.ms < 500 && g.res.resources?.memory?.agentBytes === null ? [] : ['ms ' + g.ms + ' ' + JSON.stringify(g.res).slice(0, 200)]);
  row.notes.push('get_resources ' + Math.round(g.ms) + ' ms' + (path === 'webmcp' ? ' (round trip over CDP)' : path === 'url' ? ' (in the page, without the page load)' : ''));
  row.expectMissing = true;
  const miss = await call('resolve_model', { model: 'missing/no-such-model-' + Date.now() });
  await T(300);
  row.expectMissing = false;
  pass('resolve_model missing repo -> unknown_model', miss.res?.ok === false && miss.res.error?.code === 'unknown_model' && miss.res.error.valid?.includes(featured.id) ? [] : [JSON.stringify(miss.res).slice(0, 300)]);
  if (mock) return;
  const rr = await call('resolve_model', { model: RAIL });
  const lr = await call('install_model', { model: RAIL });
  const e = lr.res?.error;
  pass('license_required without accept_license', rr.res?.model?.licenseAcceptance === 'required' && lr.res?.ok === false && e?.code === 'license_required'
    && /Attachment A/.test(e.message) && /https:\/\//.test(e.message) && /accept_license: true/.test(e.hint ?? '') ? [] : [JSON.stringify({ acceptance: rr.res?.model?.licenseAcceptance, res: lr.res }).slice(0, 400)]);
  const kl = await call('speak', { model: KOKORO, text: 'Bonjour.', language: 'fr' });
  const sl = await call('speak', { model: RAIL, text: 'Hello.', language: 'zz' });
  pass('unsupported language -> invalid_input + valid (Kokoro, Supertonic)', kl.res?.error?.code === 'invalid_input' && JSON.stringify([...(kl.res.error.valid ?? [])].sort()) === '["en-US","hi"]'
    && sl.res?.error?.code === 'invalid_input' && sl.res.error.valid?.length === 31 ? [] : [JSON.stringify({ kokoro: kl.res, supertonic: sl.res }).slice(0, 400)]);
  if (path === 'js') await jsHeavyChecks(page, row, pass);
}

/** JS API (needs AbortSignals and page access): install totals = downloadBytes for the three recipes; accept_license is
 *  remembered; a download cancelled through speak's signal stops, keeps its partial files and resumes; Kokoro language. */
async function jsHeavyChecks(page, row, pass) {
  const r = await page.evaluate(async ({ KOKORO, RAIL }) => {
    const call = (n, a, o) => window.ttsEngineTools.call(n, a, o);
    const host = window.ttsEngine;
    const out = { totals: [], remembered: null, cancel: null, lang: null };
    const recipes = (await call('list_models', {})).models.filter((m) => m.support === 'recipe').map((m) => m.id);
    for (const id of recipes) { // aborted at the first progress event, before anything is fetched
      const m = (await call('resolve_model', { model: id })).model;
      const ctrl = new AbortController();
      let total = null;
      const off = host.on((e) => { if (e.type === 'install-progress' && e.progress.modelId === m.id && total === null) { total = e.progress.totalBytes; ctrl.abort(); } });
      const res = await call('install_model', { model: id, accept_license: true }, { signal: ctrl.signal });
      off();
      out.totals.push({ id, downloadBytes: m.downloadBytes, total, code: res.ok ? 'ok' : res.error.code });
    }
    { // accepted once (above): a call without accept_license now gets past the licence check
      const ctrl = new AbortController();
      const off = host.on((e) => { if (e.type === 'install-progress' && e.progress.modelId === RAIL) ctrl.abort(); });
      const again = await call('install_model', { model: RAIL }, { signal: ctrl.signal });
      off();
      out.remembered = { code: again.ok ? 'ok' : again.error.code, acceptance: (await call('resolve_model', { model: RAIL })).model.licenseAcceptance,
        stored: JSON.parse(localStorage.getItem('tts-engine:licence-accepted') ?? '{}')[RAIL] ?? null };
    }
    { // speak starts the download; its signal cancels it at 16 MB; install resumes it
      const ctrl = new AbortController();
      let at = 0, abortedAt = 0, tAbort = 0;
      const off = host.on((e) => { if (e.type === 'install-progress' && e.progress.modelId === KOKORO) { at = e.progress.loadedBytes; if (at >= 16e6 && !abortedAt) { abortedAt = at; tAbort = performance.now(); ctrl.abort(); } } });
      const sp = await call('speak', { model: KOKORO, text: 'Hello.' }, { signal: ctrl.signal });
      const returnMs = performance.now() - tAbort; // from the abort to the call's return
      await new Promise((res) => setTimeout(res, 2000));
      off();
      const res = (await call('get_resources', {})).resources;
      const inst = await call('install_model', { model: KOKORO });
      out.cancel = { code: sp.ok ? 'ok' : sp.error.code, message: sp.error?.message, returnMs, abortedAt, lastSeen: at, busy: res.busy, installed: inst.ok, last: host.lastInstall };
    }
    { // explicit language overrides detection
      const s = async (text, language) => { const x = await call('speak', { model: KOKORO, text, seed: 3, ...(language ? { language } : {}) }); return x.ok ? x.sha256 : 'error ' + x.error.code; };
      const EN = 'The weather is lovely today.', MIX = 'Main kal office jaaunga. मैं कल ऑफिस जाऊँगा।';
      out.lang = { en: await s(EN), enUS: await s(EN, 'en-US'), enShort: await s(EN, 'en'), enAsHi: await s(EN, 'hi'), mix: await s(MIX), mixAsEn: await s(MIX, 'en-US'), mixAsHi: await s(MIX, 'hi') };
    }
    return out;
  }, { KOKORO, RAIL });
  pass('install total = downloadBytes (all recipes)', r.totals.length >= 3 && r.totals.every((t) => t.total === t.downloadBytes && t.code === 'aborted') ? [] : [JSON.stringify(r.totals)]);
  row.notes.push('install totals: ' + r.totals.map((t) => t.id.split('/')[1] + ' ' + (t.total / 1e6).toFixed(1) + ' MB').join(', '));
  pass('accept_license remembered', r.remembered.code === 'aborted' && r.remembered.acceptance === 'accepted' && r.remembered.stored?.by === 'agent' ? [] : [JSON.stringify(r.remembered)]);
  const c = r.cancel;
  pass('cancel (speak signal) stops the download, keeps it; install resumes', c.code === 'aborted' && c.returnMs < 1000 && !c.busy && c.lastSeen - c.abortedAt < 5e6
    && c.installed && c.last?.model === KOKORO && c.last.resumedBytes > 4e6 && c.last.fetchedBytes < 95.5e6 - c.last.resumedBytes + 1e6 ? [] : [JSON.stringify(c).slice(0, 500)]);
  row.notes.push('cancelled at ' + (c.abortedAt / 1e6).toFixed(1) + ' MB, returned in ' + Math.round(c.returnMs) + ' ms; resumed from ' + ((c.last?.resumedBytes ?? 0) / 1e6).toFixed(1) + ' MB, fetched ' + ((c.last?.fetchedBytes ?? 0) / 1e6).toFixed(1) + ' MB more');
  const l = r.lang;
  pass('Kokoro language: en-US = default on English, hi differs; overrides detection on Hinglish', /^[0-9a-f]{64}$/.test(l.en) && l.enUS === l.en && l.enShort === l.en && l.enAsHi !== l.en && !l.enAsHi.startsWith('error')
    && l.mixAsEn !== l.mix && l.mixAsHi !== l.mix && l.mixAsEn !== l.mixAsHi && ![l.mix, l.mixAsEn, l.mixAsHi].some((x) => x.startsWith('error')) ? [] : [JSON.stringify(l)]);
}

/** The UI SDK bridge path: what an agent does through snapshot/act, as a person would through the page. */
async function runBridge(b, page, row, downloads) {
  const pass = (k, fails) => { row.checks[k] = fails.length ? 'FAIL: ' + fails.join('; ') : 'ok'; };
  await open(page, base + q());
  await page.waitForFunction(() => window.uiAgent && document.documentElement.dataset.engineState === 'ready', null, { timeout: 60_000 });
  const act = (steps) => page.evaluate((s) => window.uiAgent.act({ steps: s }), steps);
  const read = (label) => page.evaluate((l) => window.uiAgent.snapshot().find((c) => c.label === l), label);
  const until = async (label, pred, ms = CALL_MS) => { const t0 = Date.now(); for (;;) { const c = await read(label); if ((c && pred(c.value)) || Date.now() - t0 > ms) return c; await T(250); } };
  const models = await page.evaluate(() => window.ttsEngineTools.call('list_models', {}));
  const featured = models.models?.find((m) => m.id === opt('model', '')) ?? models.models?.find((m) => m.runnable && m.support === 'recipe');
  if (!featured) { pass('featured model', ['none']); return row; }
  const gr = await page.evaluate(async () => { const t0 = performance.now(); const r = await window.ttsEngineTools.call('get_resources', {}); return { ok: r.ok, ms: performance.now() - t0 }; });
  pass('get_resources fast (< 500 ms)', gr.ok && gr.ms < 500 ? [] : [JSON.stringify(gr)]);
  if (!mock) {
    // Cancel through the interface: the download stops without a page reload, keeps what it fetched, and Install resumes.
    await page.evaluate((id) => { window.__noReload = true; window.__dl = 0; window.ttsEngine.on((e) => { if (e.type === 'install-progress' && e.progress.modelId === id) window.__dl = e.progress.loadedBytes; }); }, KOKORO);
    await act([{ ref: 'Repo id', action: 'setValue', args: [KOKORO] }, { ref: 'Look up', action: 'press' }]);
    await until('Repo details', (v) => v?.status === 'done' && v.model?.id === KOKORO, 60_000);
    const pressed = await act([{ ref: 'Install', action: 'press' }]);
    for (const t0 = Date.now(); Date.now() - t0 < 180_000 && (await page.evaluate(() => window.__dl)) < 16e6;) await T(100);
    const at = await page.evaluate(() => window.__dl);
    const c = await act([{ ref: 'Cancel', action: 'press' }]);
    const d0 = await until('Repo details', (v) => v?.status === 'error', 20_000);
    await T(2000);
    const st = await page.evaluate(async (id) => { const r = await window.ttsEngine.resources(); return { noReload: window.__noReload === true, dl: window.__dl, notice: document.body.innerText.includes('cancelled at'), busy: r.busy }; }, KOKORO);
    pass('UI Cancel stops the download without a reload, keeps it', pressed.ok && c.ok && d0?.value?.error?.code === 'aborted' && st.noReload && st.notice && !st.busy && st.dl - at < 5e6
      ? [] : [JSON.stringify({ pressed: pressed.error, cancel: c.error, details: d0?.value?.error, at, ...st }).slice(0, 400)]);
    const again = await act([{ ref: 'Install', action: 'press' }]);
    const d1 = await until('Repo details', (v) => v?.model?.installed || (v?.status === 'error' && v.error?.code !== 'aborted'));
    const last = await page.evaluate(() => window.ttsEngine.lastInstall);
    pass('UI Install after Cancel resumes', again.ok && d1?.value?.model?.installed && last?.model === KOKORO && last.resumedBytes > 4e6 ? [] : [JSON.stringify({ again: again.error, d: d1?.value?.error, last }).slice(0, 300)]);
    row.notes.push('UI cancel at ' + (at / 1e6).toFixed(1) + ' MB, resumed from ' + ((last?.resumedBytes ?? 0) / 1e6).toFixed(1) + ' MB');
  }
  row.expectMissing = true;
  await act([{ ref: 'Repo id', action: 'setValue', args: ['missing/no-such-model-' + Date.now()] }, { ref: 'Look up', action: 'press' }]);
  const dm = await until('Repo details', (v) => v?.status === 'error', 60_000);
  await T(300);
  row.expectMissing = false;
  pass('UI look up of a missing repo -> unknown_model', dm?.value?.error?.code === 'unknown_model' && !dm.value.model ? [] : [JSON.stringify(dm?.value).slice(0, 300)]);
  const a1 = await act([{ ref: 'Repo id', action: 'setValue', args: ['https://huggingface.co/' + featured.id] }, { ref: 'Look up', action: 'press' }]);
  const d = await until('Repo details', (v) => v?.status === 'done' || v?.status === 'error', 60_000);
  pass('add by repo id + look up', a1.ok && d?.value?.model?.id === featured.id && d.value.model.runnable ? [] : [JSON.stringify(a1.error ?? d?.value).slice(0, 300)]);
  const t0 = Date.now();
  const a2 = d?.value?.model?.installed ? { ok: true } : await act([{ ref: 'Install', action: 'press' }]);
  const d2 = await until('Repo details', (v) => v?.model?.installed || v?.status === 'error');
  pass('install', a2.ok && d2?.value?.model?.installed ? [] : [JSON.stringify(a2.error ?? d2?.value?.error).slice(0, 300)]);
  row.notes.push('install ' + ((Date.now() - t0) / 1000).toFixed(1) + ' s');
  const a3 = await act([
    { ref: 'Speech model', action: 'setValue', args: [featured.id] },
    { ref: 'Audio format', action: 'setValue', args: ['wav'] },
    { ref: 'Seed', action: 'setValue', args: ['42'] },
    { ref: 'Text', action: 'setValue', args: [TEXT] },
    { ref: 'Speak', action: 'press' },
  ]);
  const r = (await until('Speech result', (v) => v?.status === 'done' || v?.status === 'error'))?.value;
  row.notes.push('speak via bridge: tier ' + r?.tier + ', ' + r?.bytes + ' bytes, ' + Math.round(r?.timings?.callMs ?? 0) + ' ms');
  const dl = page.waitForEvent('download', { timeout: 60_000 });
  const a4 = await act([{ ref: 'Save audio', action: 'press' }]);
  const file = downloads + '/' + (await dl).suggestedFilename();
  await (await dl).saveAs(file);
  const bytes = new Uint8Array(await readFile(file));
  pass('speak + read result + save', a3.ok && a4.ok && r?.status === 'done' ? await checkAudio({ ...r, ok: true }, bytes, { text: TEXT, format: 'wav', sampleRate: featured.sampleRate }, page)
    : [JSON.stringify(a3.error ?? a4.error ?? r).slice(0, 300)]);
  pass('saved filename', file.endsWith(r?.filename) ? [] : [file.split('/').pop() + ' != ' + r?.filename]);
  const unloadRef = 'Unload ' + featured.name;
  const before = (await read('Resources'))?.value;
  for (let i = 0; i < 40 && !(await read(unloadRef)); i++) await T(250);
  const a5 = await act([{ ref: unloadRef, action: 'press' }]);
  const after = (await until('Resources', (v) => !v?.loaded?.some((l) => l.model === featured.id), 20_000))?.value;
  pass('unload via bridge frees', a5.ok && memSum(before) > memSum(after) ? [] : [JSON.stringify(a5.error ?? after?.loaded).slice(0, 200)]);
  // Idle release through the interface: speak, wait for the Resources readout to list the model as released, speak again.
  {
    const speakOnce = async () => {
      await act([{ ref: 'Text', action: 'setValue', args: [TEXT + ' '] }]); // a change, so the result readout restarts
      await act([{ ref: 'Text', action: 'setValue', args: [TEXT] }, { ref: 'Speak', action: 'press' }]);
      await until('Speech result', (v) => v?.status === 'running', 5_000);
      return (await until('Speech result', (v) => v?.status === 'done' || v?.status === 'error'))?.value;
    };
    await speakOnce();
    const rel = (await until('Resources', (v) => v?.loaded?.some((l) => l.model === featured.id && l.state === 'released'), RELEASE_WAIT_MS))?.value;
    const r2 = await speakOnce();
    const now = (await until('Resources', (v) => v?.loaded?.some((l) => l.model === featured.id && l.state === 'loaded'), 5_000))?.value;
    pass('idle release via bridge: released -> reload -> loaded', rel?.loaded?.some((l) => l.model === featured.id && l.state === 'released') && r2?.status === 'done' && r2.timings?.reload === true
      && now?.loaded?.some((l) => l.model === featured.id && l.state === 'loaded') ? [] : [JSON.stringify({ now: now?.loaded, rel: rel?.loaded, r2: r2?.timings ?? r2?.error }).slice(0, 400)]);
  }
  await b.close().catch(() => {});
  await rm(downloads, { recursive: true, force: true });
  return row;
}

const rows = [];
try {
  for (const g of gpus) for (const p of paths) {
    const row = await runPath(p, g === 'on');
    delete row.webmcp;
    rows.push(row);
    console.error('[' + p + ' gpu ' + g + '] ' + JSON.stringify(row));
  }
} finally { await server?.stop(); }

const label = { bridge: 'UI SDK bridge', webmcp: 'WebMCP', js: 'JS API', url: 'URL mode + download' };
const keys = [...new Set(rows.flatMap((r) => Object.keys(r.checks)))];
console.log('\nbase ' + base + (mock ? ' (mock host)' : '') + '\n');
console.log('| interface | GPU | result | checks passed | console errors |');
console.log('| --- | --- | --- | --- | --- |');
let failed = 0;
for (const r of rows) {
  const vals = Object.values(r.checks);
  const bad = vals.some((v) => v.startsWith('FAIL')) || r.consoleErrors.length > 0 || !vals.length;
  failed += bad ? 1 : 0;
  console.log('| ' + label[r.path] + ' | ' + r.gpu + ' | ' + (bad ? 'FAIL' : 'PASS') + ' | ' + vals.filter((v) => v === 'ok').length + '/' + vals.length + ' | ' + r.consoleErrors.length + ' |');
}
for (const r of rows) {
  console.log('\n' + label[r.path] + ', GPU ' + r.gpu + ':');
  for (const k of keys) if (r.checks[k]) console.log('  ' + (r.checks[k] === 'ok' ? 'ok   ' : 'FAIL ') + k + (r.checks[k] === 'ok' ? '' : ': ' + r.checks[k].slice(6)));
  for (const c of r.consoleErrors) console.log('  console: ' + c);
  for (const n of r.notes) console.log('  note: ' + n);
}
const jsonOut = opt('json', '');
if (jsonOut) await Bun.write(jsonOut, JSON.stringify({ base, mock, rows }, null, 2));
process.exit(failed ? 1 : 0);
