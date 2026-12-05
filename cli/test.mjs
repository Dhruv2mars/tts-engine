#!/usr/bin/env bun
// End-to-end test of the agent bridge (cli/tts-engine.mjs) against a running site, in headless Helium only.
//   bun cli/test.mjs [baseUrl] [--home=<dir>] [--keep-home] [--models=a,b] [--browser=<path>]
// Without baseUrl it builds the current tree into .tmp/cli-dist and serves it with vite preview (isolation headers).
//
// Reference: the same calls made the way bench/agent-e2e/run.mjs makes them (Playwright driving Helium on a fresh
// profile: window.ttsEngineTools.call for speak, URL mode for resolve_model). Then:
//   CLI   tools = the site's tool names; resolve (alias + unsupported) = the site's JSON; speak per model (cold, with the
//         download) writes a valid WAV whose sha256 = the reference; warm call and stdin text give the same bytes;
//         a cold call with the model cached; --no-gpu falls back to the CPU tier with the CPU reference's sha256;
//         --no-daemon leaves no browser behind; --accept-license: a RAIL-licensed model is refused without it
//         (license_required), starts downloading with it (cut short by --timeout, which cancels the call in the page),
//         and the acceptance and the partial download are kept.
//   MCP   scripted stdio session: initialize, tools/list (same tools, speak takes output), tools/call speak twice
//         (path + audio block + resource_link, same sha256), an error call.
// Prints a check list and a timings table; exit 1 on any failure. Stops every browser it started and deletes the
// test cache dir (unless --keep-home).
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { launch, open, startServer, helium } from '../bench/agent-e2e/lib.mjs';
import { TOOLS } from '../src/agent/tools.ts';

const ROOT = new URL('../', import.meta.url).pathname;
const CLI = join(ROOT, 'cli/tts-engine.mjs');
const argv = process.argv.slice(2);
const opt = (k, d) => argv.find((a) => a.startsWith('--' + k + '='))?.slice(k.length + 3) ?? d;
const TEXT = 'The quick brown fox jumps over the lazy dog. Agents can fetch speech from this page.';
const MODELS = opt('models', 'sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8,onnx-community/Kokoro-82M-v1.0-ONNX').split(',');
const CPU_MODEL = MODELS[0]; // has a gpu and a wasm tier
const UNSUPPORTED = 'suno/bark-small';
const RAIL = 'Supertone/supertonic-3'; // OpenRAIL-M: the first download needs --accept-license
const BROWSER = opt('browser', helium);
const home = opt('home', '') || await mkdtemp(join(tmpdir(), 'tts-engine-cli-test-'));
const outDir = await mkdtemp(join(tmpdir(), 'tts-engine-cli-out-'));
const sha = (b) => createHash('sha256').update(b).digest('hex');
const names = TOOLS.map((t) => t.name);

let base = argv.find((a) => !a.startsWith('--'));
let server = null;
if (!base) {
  const b = Bun.spawnSync(['bunx', 'vite', 'build', '--outDir', '.tmp/cli-dist', '--emptyOutDir'], { cwd: ROOT, stdout: 'ignore', stderr: 'pipe' });
  if (b.exitCode) throw new Error('vite build failed: ' + b.stderr.toString().slice(-400));
  const port = String(20000 + Math.floor(Math.random() * 20000));
  server = await startServer('bunx', ['vite', 'preview', '--outDir', '.tmp/cli-dist', '--port', port, '--strictPort', '--host', '127.0.0.1', '--bypass-lock']);
  base = server.url;
}
base = base.replace(/\/$/, '');

const checks = [], timings = [];
const check = (name, fails, detail) => { checks.push({ name, ok: !fails.length, fails, detail }); console.error((fails.length ? 'FAIL ' : 'ok   ') + name + (fails.length ? ': ' + fails.join('; ') : '')); };
const time = (what, ms, note = '') => timings.push({ what, ms: Math.round(ms), note });

/** Runs the CLI; resolves { code, json, stdout, stderr, ms }. */
function cli(args, { stdin, env = {} } = {}) {
  const t0 = performance.now();
  return new Promise((resolve) => {
    const p = spawn('bun', [CLI, ...args, '--url', base, '--home', home, '--browser', BROWSER], { env: { ...process.env, ...env }, stdio: ['pipe', 'pipe', 'pipe'] });
    let out = '', err = '';
    p.stdout.on('data', (d) => { out += d; });
    p.stderr.on('data', (d) => { err += d; });
    p.stdin.end(stdin ?? '');
    p.on('exit', (code) => {
      let json = null;
      try { json = JSON.parse(out); } catch {}
      resolve({ code, json, stdout: out, stderr: err, ms: performance.now() - t0 });
    });
  });
}

/** Checks a WAV file: RIFF/WAVE, 16-bit PCM, sample rate, data length vs duration. Returns failures. */
function wavFails(buf, res) {
  const f = [];
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const tag = (o) => String.fromCharCode(...buf.subarray(o, o + 4));
  if (tag(0) !== 'RIFF' || tag(8) !== 'WAVE') return ['not a RIFF/WAVE file'];
  let o = 12, fmt = null, data = null;
  while (o + 8 <= buf.length) {
    const id = tag(o), size = dv.getUint32(o + 4, true);
    if (id === 'fmt ') fmt = { format: dv.getUint16(o + 8, true), channels: dv.getUint16(o + 10, true), rate: dv.getUint32(o + 12, true), bits: dv.getUint16(o + 22, true) };
    if (id === 'data') { data = { size }; break; }
    o += 8 + size + (size & 1);
  }
  if (!fmt || !data) return ['missing fmt or data chunk'];
  if (fmt.format !== 1 || fmt.bits !== 16) f.push('not 16-bit PCM: ' + JSON.stringify(fmt));
  if (fmt.rate !== res.sampleRate) f.push('rate ' + fmt.rate + ' != ' + res.sampleRate);
  const ms = (1000 * data.size) / (fmt.rate * fmt.channels * 2);
  if (Math.abs(ms - res.durationMs) > 50) f.push('data ' + Math.round(ms) + ' ms != durationMs ' + res.durationMs);
  if (ms < 2000) f.push('implausibly short: ' + Math.round(ms) + ' ms');
  let peak = 0;
  for (let i = o + 8; i + 1 < Math.min(buf.length, o + 8 + data.size); i += 2) peak = Math.max(peak, Math.abs(dv.getInt16(i, true)));
  if (peak < 500) f.push('near-silent, peak ' + peak);
  return f;
}

async function speakChecks(label, r, refSha, { expectTier, notTier } = {}) {
  const res = r.json;
  if (!res?.ok) { check(label, ['exit ' + r.code + ' ' + (r.stdout || r.stderr).slice(0, 400)]); return null; }
  const buf = new Uint8Array(await readFile(res.path));
  const f = wavFails(buf, res);
  if (sha(buf) !== res.sha256) f.push('file sha256 != result.sha256');
  if (buf.length !== res.bytes) f.push('file bytes != result.bytes');
  if (refSha && res.sha256 !== refSha) f.push('sha256 ' + res.sha256.slice(0, 16) + ' != reference ' + refSha.slice(0, 16));
  if (expectTier && res.tier !== expectTier) f.push('tier ' + res.tier + ' != ' + expectTier);
  if (notTier && res.tier === notTier) f.push('tier is ' + notTier);
  check(label + ' (tier ' + res.tier + ', ' + res.sha256.slice(0, 12) + ')', f);
  return res;
}

/** Browser processes still using the test cache dir (pids); POSIX only. */
async function browserProcs() {
  if (process.platform === 'win32') return [];
  const r = Bun.spawnSync(['pgrep', '-f', '--', '--user-data-dir=' + home]);
  return r.stdout.toString().split('\n').filter(Boolean);
}

const cleanup = async () => {
  await cli(['stop']);
  await Bun.sleep(1000);
  const left = await browserProcs();
  check('no browser left running after stop', left.length ? ['pids ' + left.join(' ')] : []);
  if (!argv.includes('--keep-home') && !opt('home', '')) await rm(home, { recursive: true, force: true });
  await rm(outDir, { recursive: true, force: true });
  await server?.stop();
};

try {
  // ---- reference: the site itself, the e2e harness's way (fresh Helium profiles)
  const ref = { gpu: {}, cpu: {}, resolve: {} };
  for (const gpu of [true, false]) {
    const b = await launch({ gpu });
    try {
      const page = await b.page();
      await open(page, base + '/?ui=0');
      await page.waitForFunction(() => window.ttsEngineTools, null, { timeout: 60_000 });
      await page.evaluate(() => window.ttsEngineTools.ready);
      // resolve first: speak installs and loads models, which resolve_model reports (installed, loaded)
      if (gpu) for (const repo of ['hexgrad/Kokoro-82M', UNSUPPORTED]) {
        const p = await b.context.newPage();
        await p.goto(base + '/?' + new URLSearchParams({ tool: 'resolve_model', model: repo }));
        await p.waitForFunction(() => ['done', 'error'].includes(document.documentElement.dataset.toolState ?? ''), null, { timeout: 120_000 });
        ref.resolve[repo] = JSON.parse(await p.locator('#tool-result').textContent());
        await p.close();
      }
      for (const m of gpu ? MODELS : [CPU_MODEL]) {
        const r = await page.evaluate(([model, text]) => window.ttsEngineTools.call('speak', { model, text, seed: 42, format: 'wav', delivery: 'inline' }), [m, TEXT]);
        if (!r?.ok) throw new Error('reference speak ' + m + ': ' + JSON.stringify(r?.error));
        const bytes = Buffer.from(r.base64, 'base64');
        if (sha(bytes) !== r.sha256) throw new Error('reference sha256 mismatch');
        ref[gpu ? 'gpu' : 'cpu'][m] = { sha256: r.sha256, tier: r.tier };
        console.error('reference ' + (gpu ? 'gpu on ' : 'gpu off') + ' ' + m + ': tier ' + r.tier + ' ' + r.sha256);
      }
    } finally { await b.close(); }
  }

  // ---- CLI
  await cli(['stop']);
  const tl = await cli(['tools']);
  const got = Array.isArray(tl.json) ? tl.json.map((t) => t.name) : [];
  check('cli tools = site tools', JSON.stringify(got) === JSON.stringify(names) && tl.json.every((t) => t.inputSchema?.type === 'object') ? [] : [JSON.stringify(got)]);
  time('cold CLI, empty profile: browser start + page (tools)', tl.ms);

  // resolve before any install, so installed/loaded match the fresh reference profile
  for (const repo of ['hexgrad/Kokoro-82M', UNSUPPORTED]) {
    const r = await cli(['resolve', repo]);
    const same = JSON.stringify(r.json) === JSON.stringify(ref.resolve[repo]);
    check('cli resolve ' + repo + ' = site JSON (URL mode)' , same ? [] : ['cli ' + JSON.stringify(r.json).slice(0, 300) + ' vs site ' + JSON.stringify(ref.resolve[repo]).slice(0, 300)]);
  }
  const rs = (await cli(['resolve', UNSUPPORTED])).json;
  console.error('  ' + UNSUPPORTED + ': ' + JSON.stringify(rs?.model?.unsupportedReason ?? rs?.error).slice(0, 160));

  for (const m of MODELS) {
    const short = m.split('/')[1].slice(0, 18);
    await cli(['stop']);
    const c1 = await cli(['speak', '--model', m, '--text', TEXT, '--seed', '42', '--format', 'wav', '-o', join(outDir, short + '-1.wav')]);
    const r1 = await speakChecks('cli speak ' + m + ' (cold, downloads) = reference', c1, ref.gpu[m]?.sha256);
    time('cold CLI, model not cached: ' + short, c1.ms, 'browser start + download + load + speak; tier ' + r1?.tier);
    const c2 = await cli(['speak', '--model', m, '--text', TEXT, '--seed', '42', '-o', join(outDir, short + '-2.wav')]);
    await speakChecks('cli speak ' + m + ' (warm) same sha256', c2, r1?.sha256);
    time('warm CLI: ' + short, c2.ms, 'background browser, page open, model in memory; in-page callMs ' + c2.json?.timings?.callMs);
    const c3 = await cli(['speak', '--model', m, '--seed', '42', '-o', join(outDir, short + '-3.wav')], { stdin: TEXT + '\n' });
    await speakChecks('cli speak ' + m + ' (text on stdin) same sha256', c3, r1?.sha256);
    await cli(['stop']);
    const c4 = await cli(['speak', '--model', m, '--text', TEXT, '--seed', '42', '-o', join(outDir, short + '-4.wav')]);
    await speakChecks('cli speak ' + m + ' (cold, cached) same sha256', c4, r1?.sha256);
    time('cold CLI, model cached: ' + short, c4.ms, 'browser start + page + load from OPFS + speak');
  }

  // WebGPU off: CPU tier
  const g = await cli(['speak', '--model', CPU_MODEL, '--text', TEXT, '--seed', '42', '--no-gpu', '-o', join(outDir, 'cpu.wav')]);
  await speakChecks('cli --no-gpu speak ' + CPU_MODEL + ' = CPU reference', g, ref.cpu[CPU_MODEL]?.sha256, { notTier: 'gpu', expectTier: ref.cpu[CPU_MODEL]?.tier });
  const gr = await cli(['resources', '--no-gpu']);
  check('cli --no-gpu: page reports webgpu false', gr.json?.resources?.backend?.webgpu === false ? [] : [JSON.stringify(gr.json?.resources?.backend)]);
  const gw = await cli(['speak', '--model', CPU_MODEL, '--text', TEXT, '--seed', '42', '--no-gpu', '-o', join(outDir, 'cpu-2.wav')]);
  time('warm CLI --no-gpu: ' + CPU_MODEL.split('/')[1].slice(0, 18), gw.ms, 'tier ' + gw.json?.tier);

  // --no-daemon leaves nothing running
  await cli(['stop']);
  const nd = await cli(['speak', '--model', MODELS[0], '--text', TEXT, '--seed', '42', '--no-daemon', '-o', join(outDir, 'nd.wav')]);
  await speakChecks('cli --no-daemon speak same sha256', nd, ref.gpu[MODELS[0]]?.sha256);
  const st = await cli(['status']);
  const procs = await browserProcs();
  check('cli --no-daemon leaves no browser running', !st.json?.daemons?.gpu?.running && !st.json?.daemons?.nogpu?.running && !procs.length ? [] : [JSON.stringify(st.json?.daemons) + ' ' + procs.join(', ')]);
  time('one-shot CLI (--no-daemon), model cached', nd.ms, 'starts and closes its own browser');

  // ---- --accept-license (Supertonic 3, OpenRAIL-M)
  {
    const r0 = await cli(['install', RAIL]);
    check('cli install of a RAIL model without --accept-license -> license_required', r0.code === 1 && r0.json?.error?.code === 'license_required' && /--accept-license/.test(r0.json.error.hint ?? '')
      && /https:\/\//.test(r0.json.error.message ?? '') ? [] : [JSON.stringify(r0.json ?? r0.stderr).slice(0, 300)]);
    const rb = await cli(['resolve', RAIL]); // downloadBytes counts partly downloaded files as fetched
    const r1 = await cli(['install', RAIL, '--accept-license', '--timeout', '8']);
    check('cli install --accept-license starts the download (--timeout cancels it in the page)', r1.code === 2 && r1.json?.error?.code === 'timeout' && /cancelled in the page/.test(r1.json.error.message ?? '')
      ? [] : [JSON.stringify(r1.json ?? r1.stderr).slice(0, 300)]);
    await Bun.sleep(2000);
    const r2 = await cli(['resolve', RAIL]);
    const r3 = await cli(['resources']);
    await Bun.sleep(2000);
    const r4 = await cli(['resolve', RAIL]);
    const kept = (rb.json?.model?.downloadBytes ?? 0) - (r2.json?.model?.downloadBytes ?? Infinity);
    const stopped = r4.json?.model?.downloadBytes === r2.json?.model?.downloadBytes;
    check('cli: acceptance remembered, partial download kept, download stopped', r2.json?.model?.licenseAcceptance === 'accepted' && kept > 4e6 && stopped && r3.json?.resources?.busy === false
      ? [] : [JSON.stringify({ acceptance: r2.json?.model?.licenseAcceptance, kept, stopped, busy: r3.json?.resources?.busy })]);
    console.error('  ' + RAIL + ': partial download kept ' + (kept / 1e6).toFixed(1) + ' MB');
  }

  // ---- MCP: a scripted stdio session
  await cli(['stop']);
  {
    const t0 = performance.now();
    const p = spawn('bun', [CLI, 'mcp', '--url', base, '--home', home, '--browser', BROWSER], { stdio: ['pipe', 'pipe', 'pipe'] });
    let stderr = '';
    p.stderr.on('data', (d) => { stderr += d; });
    const waiting = new Map();
    const stray = [];
    createInterface({ input: p.stdout }).on('line', (l) => {
      let m;
      try { m = JSON.parse(l); } catch { stray.push(l); return; }
      waiting.get(m.id)?.(m);
    });
    let id = 0;
    const rpc = (method, params) => new Promise((resolve, reject) => {
      const n = ++id;
      const timer = setTimeout(() => reject(new Error(method + ' timed out; stderr: ' + stderr.slice(-300))), 600_000);
      waiting.set(n, (m) => { clearTimeout(timer); resolve(m); });
      p.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: n, method, params }) + '\n');
    });
    const init = await rpc('initialize', { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'cli-test', version: '1' } });
    check('mcp initialize', init.result?.protocolVersion === '2025-06-18' && init.result?.capabilities?.tools && init.result?.serverInfo?.name === 'tts-engine' ? [] : [JSON.stringify(init).slice(0, 300)]);
    p.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n');
    const tl2 = await rpc('tools/list', {});
    const tools = tl2.result?.tools ?? [];
    const sp = tools.find((t) => t.name === 'speak');
    check('mcp tools/list = site tools (speak: output, no delivery)', JSON.stringify(tools.map((t) => t.name)) === JSON.stringify(names) && sp?.inputSchema?.properties?.output && !sp.inputSchema.properties.delivery
      && JSON.stringify(sp.inputSchema.required) === JSON.stringify(TOOLS.find((t) => t.name === 'speak').inputSchema.required) ? [] : [JSON.stringify(tools.map((t) => t.name))]);
    time('MCP start: initialize + tools/list (browser start + page)', performance.now() - t0);
    const callSpeak = async (m, n) => {
      const t1 = performance.now();
      const r = await rpc('tools/call', { name: 'speak', arguments: { model: m, text: TEXT, seed: 42, format: 'wav', output: join(outDir, 'mcp-' + m.split('/')[1] + '-' + n + '.wav') } });
      const ms = performance.now() - t1;
      const res = r.result?.structuredContent;
      const f = [];
      if (r.result?.isError || !res?.ok) return { ms, f: [JSON.stringify(r).slice(0, 400)] };
      const file = new Uint8Array(await readFile(res.path));
      f.push(...wavFails(file, res));
      if (sha(file) !== ref.gpu[m]?.sha256) f.push('sha256 != reference');
      const text = JSON.parse(r.result.content.find((c) => c.type === 'text')?.text ?? 'null');
      if (text?.path !== res.path) f.push('text content lacks path');
      const audio = r.result.content.find((c) => c.type === 'audio');
      if (!audio || audio.mimeType !== 'audio/wav' || sha(Buffer.from(audio.data, 'base64')) !== res.sha256) f.push('audio block missing or differs');
      const link = r.result.content.find((c) => c.type === 'resource_link');
      if (!link?.uri?.startsWith('file://')) f.push('no resource_link');
      return { ms, f, res };
    };
    for (const m of MODELS) {
      const s1 = await callSpeak(m, 1);
      check('mcp tools/call speak ' + m + ' (first call) = reference', s1.f);
      time('MCP speak, first call in session: ' + m.split('/')[1].slice(0, 18), s1.ms, 'model cached; load + speak');
      const s2 = await callSpeak(m, 2);
      check('mcp tools/call speak ' + m + ' (warm) = reference', s2.f);
      time('MCP speak, warm: ' + m.split('/')[1].slice(0, 18), s2.ms, 'in-page callMs ' + s2.res?.timings?.callMs);
    }
    const bad = await rpc('tools/call', { name: 'speak', arguments: { model: 'missing/no-such-model-' + Date.now(), text: 'x' } });
    check('mcp error result: isError + error code', bad.result?.isError === true && bad.result?.structuredContent?.error?.code ? [] : [JSON.stringify(bad).slice(0, 300)]);
    const un = await rpc('tools/call', { name: 'resolve_model', arguments: { model: UNSUPPORTED } });
    check('mcp resolve_model unsupported = site JSON', JSON.stringify(un.result?.structuredContent) === JSON.stringify(ref.resolve[UNSUPPORTED]) ? [] : [JSON.stringify(un.result).slice(0, 300)]);
    const unknown = await rpc('no/such/method', {});
    check('mcp unknown method -> -32601', unknown.error?.code === -32601 ? [] : [JSON.stringify(unknown)]);
    p.stdin.end();
    const code = await new Promise((r) => p.on('exit', r));
    check('mcp exits 0 when stdin closes, stdout only JSON-RPC', code === 0 && stray.length === 0 ? [] : ['exit ' + code + ', stray ' + JSON.stringify(stray.slice(0, 3))]);
    const ds = await cli(['status']);
    check('mcp session leaves the background browser up for later calls', ds.json?.daemons?.gpu?.running ? [] : [JSON.stringify(ds.json?.daemons)]);
  }
} catch (e) {
  check('run', [String(e?.stack ?? e).slice(0, 600)]);
} finally {
  await cleanup();
}

const failed = checks.filter((c) => !c.ok);
console.log('\nbase ' + base + ', browser ' + BROWSER + ', ' + process.platform + '\n');
console.log('| check | result |\n| --- | --- |');
for (const c of checks) console.log('| ' + c.name + ' | ' + (c.ok ? 'ok' : 'FAIL: ' + c.fails.join('; ').slice(0, 300)) + ' |');
console.log('\n| timing | ms | note |\n| --- | ---: | --- |');
for (const t of timings) console.log('| ' + t.what + ' | ' + t.ms + ' | ' + t.note + ' |');
console.log('\n' + (checks.length - failed.length) + '/' + checks.length + ' checks passed; test cache dir ' + (existsSync(home) ? 'kept at ' + home : 'deleted'));
process.exit(failed.length ? 1 : 0);
