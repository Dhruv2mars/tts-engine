#!/usr/bin/env bun
// Smoke test for a live tts-engine deploy.   bun deploy/smoke.mjs [url] [--no-browser]
// 1. headers on every asset class (isolation, cache, content type, CORS for agent-readable files), 404s included;
// 2. recipes reachable; every pack file they list answers HEAD 200 with the right length and supports byte ranges;
//    one pack file downloads with a matching sha256;
// 3. the page boots in headless Helium with zero console errors, crossOriginIsolated === true, and fetches a Hugging
//    Face file (whole small file + a byte range of a large one) under the live headers.
// Exit code 0 only if every check passes. Prints a JSON report.
import { createHash } from 'node:crypto';
import { mkdtemp, rm, mkdir } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { packRefs } from './lib/recipes.mjs';

const ROOT = resolve(import.meta.dir, '..');
const config = await Bun.file(join(ROOT, 'deploy/config.json')).json();
const base = (process.argv.slice(2).find((a) => !a.startsWith('--')) || config.url).replace(/\/$/, '');
const noBrowser = process.argv.includes('--no-browser');
const HELIUM = '/Applications/Helium.app/Contents/MacOS/Helium';

const results = [];
const check = (name, ok, detail) => { results.push({ name, ok: ok === 'skip' ? 'skip' : !!ok, ...(detail === undefined ? {} : { detail }) }); return !!ok; };
const bust = () => '?smoke=' + Date.now().toString(36); // never let an edge-cached copy answer a smoke check
const get = (path, init) => fetch(base + path, { redirect: 'manual', ...init });

const info = await (await fetch(base + '/deploy.json' + bust())).json().catch(() => null);
if (!check('deploy.json readable', info, info ? { mode: info.mode, builtAt: info.builtAt, commit: info.commit } : undefined)) finish();
const coep = info.headers['Cross-Origin-Embedder-Policy'];

// ---- 1. headers per asset class
function isolation(name, r) {
  const h = (k) => r.headers.get(k);
  check(name + ': isolation headers', h('cross-origin-opener-policy') === 'same-origin' && h('cross-origin-embedder-policy') === coep
    && !!h('cross-origin-resource-policy') && h('x-content-type-options') === 'nosniff' && !!h('permissions-policy')
    && h('referrer-policy') === info.headers['Referrer-Policy'],
    { coop: h('cross-origin-opener-policy'), coep: h('cross-origin-embedder-policy'), corp: h('cross-origin-resource-policy'), referrer: h('referrer-policy') });
}
const classes = [
  ['html', '/', { type: /^text\/html/, cache: /^no-cache$/, corp: 'same-origin' }],
  ['hashed asset', info.samples.hashedAsset, { type: /javascript/, cache: /^public, max-age=31536000, immutable$/ }],
  ['wasm', info.samples.wasm, { type: /^application\/wasm$/, cache: /^no-cache$/ }],
  ['vendored module', info.samples.mjs, { type: /javascript/, cache: /^no-cache$/ }],
  ['recipe', info.samples.recipe, { type: /^application\/json/, cache: /^no-cache$/, cors: true }],
  ['llms.txt', info.samples.llms, { type: /^text\/plain/, cache: /^no-cache$/, cors: true }],
  ['agents.md', info.samples.agents, { type: /^text\/markdown/, cache: /^no-cache$/, cors: true }],
  ['licenses.json', info.samples.licenses, { type: /^application\/json/, cache: /^no-cache$/, cors: true }],
  ['licence notice', info.samples.notice, { cache: /^no-cache$/, cors: true }],
  ['deploy.json', 'deploy.json', { type: /^application\/json/, cache: /^no-cache$/, cors: true }],
];
for (const [name, rel, want] of classes) {
  if (!rel) { check(name + ': present in this build', info.mode === 'interim' || ['hashed asset', 'wasm', 'vendored module', 'recipe'].includes(name) ? 'skip' : false, 'not in this build'); continue; }
  const path = rel.startsWith('/') ? rel : '/' + rel;
  const r = await get(path + bust());
  const h = (k) => r.headers.get(k) ?? '';
  check(name + ' ' + path + ': 200', r.status === 200, r.status);
  isolation(name, r);
  if (want.type) check(name + ': Content-Type', want.type.test(h('content-type')), h('content-type'));
  if (want.cache) check(name + ': Cache-Control', want.cache.test(h('cache-control')), h('cache-control'));
  if (want.cors) check(name + ': readable cross-origin', h('access-control-allow-origin') === '*' && h('cross-origin-resource-policy') === 'cross-origin', { acao: h('access-control-allow-origin'), corp: h('cross-origin-resource-policy') });
  if (name === 'html' && info.originTrial === 'set') check('html: origin-trial meta tag', /<meta http-equiv="origin-trial"/.test(await r.text()));
  else await r.body?.cancel();
}
{
  const r = await get('/no-such-file-' + Date.now());
  check('404 for a missing file', r.status === 404, r.status);
  isolation('404', r);
  const p = await get('/packs/no-such-pack/x.bin');
  check('404 for a missing pack file', p.status === 404, p.status);
  isolation('pack 404', p);
}

// ---- 1b. eSpeak NG (GPL-3.0): worker, WASM, data, licence and source, byte for byte as built (deploy.json espeak)
if (info.espeak) {
  const types = { js: /javascript/, wasm: /^application\/wasm$/, data: /^application\/octet-stream$/, gz: /^application\/(gzip|x-gzip)$/, sh: /^text\/plain/, patch: /^text\/plain/, json: /^application\/json/, '': /^text\/plain/ };
  for (const f of info.espeak.files) {
    const r = await get('/' + f.path + bust());
    const buf = new Uint8Array(await r.arrayBuffer());
    const h = (k) => r.headers.get(k) ?? '';
    const ext = /\.([a-z]+)$/.exec(f.path)?.[1] ?? '';
    const isSource = f.path.startsWith('vendor/espeak/source/') || f.path === 'vendor/espeak/COPYING';
    check('espeak /' + f.path + ': 200 + sha256', r.status === 200 && buf.length === f.bytes && createHash('sha256').update(buf).digest('hex') === f.sha256 && (ext !== 'gz' || !h('content-encoding')), // a .tar.gz must arrive as the gzip file itself
      { status: r.status, bytes: buf.length, want: f.bytes, encoding: h('content-encoding') || undefined });
    isolation('espeak ' + f.path.split('/').pop(), r);
    check('espeak /' + f.path + ': Content-Type', (types[ext] ?? /./).test(h('content-type')), h('content-type'));
    check('espeak /' + f.path + ': Cache-Control', h('cache-control') === 'no-cache', h('cache-control'));
    if (isSource) check('espeak /' + f.path + ': readable cross-origin', h('access-control-allow-origin') === '*' && h('cross-origin-resource-policy') === 'cross-origin', { acao: h('access-control-allow-origin'), corp: h('cross-origin-resource-policy') });
  }
  const lic = await (await get('/licenses.json' + bust())).json().catch(() => null);
  const d = lic?.thirdParty?.find((t) => t.id === 'espeak-ng');
  check('espeak: licenses.json says served, with its source', d?.served === true && d?.source?.sha256 && info.espeak.files.some((f) => '/' + f.path === d.source.tarball), d ? { served: d.served, tarball: d.source?.tarball } : 'missing');
} else check('espeak: served', 'skip', 'this build serves no eSpeak NG');

// ---- 1c. agent bridge CLI: /cli.mjs and /cli.tgz byte for byte as built, readable from anywhere, and the served
// cli.mjs runs (--version) with this runtime
if (info.cli) {
  for (const f of [info.cli.mjs, info.cli.tgz]) {
    const r = await get('/' + f.path + bust());
    const buf = new Uint8Array(await r.arrayBuffer());
    const h = (k) => r.headers.get(k) ?? '';
    check('cli /' + f.path + ': 200 + sha256', r.status === 200 && buf.length === f.bytes && createHash('sha256').update(buf).digest('hex') === f.sha256, { status: r.status, bytes: buf.length, want: f.bytes });
    check('cli /' + f.path + ': Content-Type', (f.path.endsWith('.mjs') ? /javascript/ : /^application\/gzip$/).test(h('content-type')), h('content-type'));
    check('cli /' + f.path + ': readable cross-origin', h('access-control-allow-origin') === '*' && h('cross-origin-resource-policy') === 'cross-origin', { acao: h('access-control-allow-origin'), corp: h('cross-origin-resource-policy') });
    isolation('cli ' + f.path, r);
    if (f.path.endsWith('.mjs') && buf.length === f.bytes) {
      await mkdir(join(ROOT, 'deploy/.tmp'), { recursive: true });
      const tmp = join(ROOT, 'deploy/.tmp/cli-smoke.mjs');
      await Bun.write(tmp, buf);
      const run = Bun.spawnSync([process.execPath, tmp, '--version'], { stdout: 'pipe', stderr: 'pipe' });
      await rm(tmp, { force: true });
      check('cli /' + f.path + ': runs (--version)', run.exitCode === 0 && run.stdout.toString().trim() === info.cli.version, { exit: run.exitCode, out: run.stdout.toString().trim(), err: run.stderr.toString().slice(0, 200) || undefined });
    }
  }
} else check('cli: /cli.mjs served', false, 'deploy.json has no cli entry (built before the agent bridge existed?)');

// ---- 2. recipes and packs
const listed = new Map();
for (const rec of info.recipes) {
  const r = await get(rec.url + bust());
  let json = null;
  try { json = await r.json(); } catch {}
  if (!check('recipe ' + rec.url + ': 200 + JSON', r.status === 200 && json, r.status)) continue;
  for (const ref of packRefs(json, rec.url, base)) listed.set(ref.path, ref);
}
check('recipes list the same pack files as the build', listed.size === Object.keys(info.packs).length && [...listed.keys()].every((p) => info.packs[p]),
  { recipes: listed.size, build: Object.keys(info.packs).length });
const packs = [...listed.values()];
const pool = async (items, n, fn) => { const q = [...items]; await Promise.all(Array.from({ length: n }, async () => { while (q.length) await fn(q.shift()); })); };
const tails = new Map();
await pool(packs, 6, async (p) => {
  const url = encodeURI(p.path);
  const head = await get(url, { method: 'HEAD' });
  const h = (k) => head.headers.get(k) ?? '';
  const immutable = info.packs[p.path]?.immutable;
  check('pack ' + p.path + ': HEAD', head.status === 200 && Number(h('content-length')) === p.bytes && h('accept-ranges') === 'bytes'
    && h('cross-origin-embedder-policy') === coep && (immutable ? /immutable/.test(h('cache-control')) : h('cache-control') === 'no-cache'),
    { status: head.status, length: h('content-length'), want: p.bytes, cache: h('cache-control') });
  const first = await get(url, { headers: { Range: 'bytes=0-15' } });
  const fb = new Uint8Array(await first.arrayBuffer());
  check('pack ' + p.path + ': range 0-15', first.status === 206 && first.headers.get('content-range') === 'bytes 0-15/' + p.bytes && fb.length === 16,
    { status: first.status, contentRange: first.headers.get('content-range'), got: fb.length });
  const last = await get(url, { headers: { Range: 'bytes=-16' } });
  const lb = new Uint8Array(await last.arrayBuffer());
  check('pack ' + p.path + ': suffix range', last.status === 206 && last.headers.get('content-range') === 'bytes ' + (p.bytes - 16) + '-' + (p.bytes - 1) + '/' + p.bytes && lb.length === 16,
    { status: last.status, contentRange: last.headers.get('content-range') });
  tails.set(p.path, { first: Buffer.from(fb).toString('hex'), last: Buffer.from(lb).toString('hex') });
});
if (packs.length) {
  const p = packs.reduce((a, b) => (b.bytes < a.bytes ? b : a));
  const t0 = performance.now();
  const buf = new Uint8Array(await (await get(encodeURI(p.path))).arrayBuffer());
  const sec = (performance.now() - t0) / 1000;
  const got = createHash('sha256').update(buf).digest('hex');
  check('pack ' + p.path + ': full download sha256', got === p.sha256 && buf.length === p.bytes, { bytes: buf.length, MiBps: +(buf.length / 2 ** 20 / sec).toFixed(1) });
  const t = tails.get(p.path);
  check('pack ' + p.path + ': ranges match the file', t && t.first === Buffer.from(buf.subarray(0, 16)).toString('hex') && t.last === Buffer.from(buf.subarray(-16)).toString('hex'));
} else check('pack files', info.mode === 'interim' ? 'skip' : Object.keys(info.packs).length === 0 ? 'skip' : false, 'this build serves no packs');

// ---- 3. the page in headless Helium
if (!noBrowser) await browser();
finish();

async function browser() {
  const { chromium } = await import('playwright-core');
  await mkdir(join(ROOT, 'deploy/.tmp'), { recursive: true });
  const profile = await mkdtemp(join(ROOT, 'deploy/.tmp/helium-'));
  let context;
  try {
    context = await chromium.launchPersistentContext(profile, {
      executablePath: HELIUM, headless: true, env: { ...process.env, TMPDIR: profile },
      args: ['--enable-unsafe-webgpu', '--no-first-run', '--no-default-browser-check'],
    });
    const page = await context.newPage();
    for (const p of context.pages()) if (p !== page) await p.close();
    const errors = [], warnings = [], failed = [];
    page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text().slice(0, 400)); else if (m.type() === 'warning') warnings.push(m.text().slice(0, 300)); });
    page.on('pageerror', (e) => errors.push('pageerror: ' + String(e.message).slice(0, 400)));
    page.on('requestfailed', (r) => { const f = r.failure()?.errorText ?? ''; if (!/ERR_ABORTED/.test(f)) failed.push(r.url().slice(0, 160) + ' ' + f); });
    const resp = await page.goto(base + '/', { waitUntil: 'load', timeout: 60_000 });
    check('page: loads', resp?.status() === 200, resp?.status());
    // Interim page finishes its own probe; the app exposes window.ttsEngine (src/contract.d.ts).
    const ready = await page.waitForFunction(() => window.__interim?.done || window.ttsEngine, null, { timeout: 30_000 }).then(() => true, () => false);
    await page.waitForTimeout(3000);
    const probe = await page.evaluate(async (files) => {
      const res = { crossOriginIsolated, webgpu: 'gpu' in navigator, webmcp: 'modelContext' in document, ttsEngine: typeof window.ttsEngine,
        sharedArrayBuffer: typeof SharedArrayBuffer, hf: [] };
      for (const [i, url] of files.entries()) {
        try {
          const r = await fetch(url, i === 0 ? {} : { headers: { Range: 'bytes=0-1023' } });
          const b = new Uint8Array(await r.arrayBuffer());
          res.hf.push({ url, status: r.status, bytes: b.length, contentRange: r.headers.get('content-range') });
        } catch (err) { res.hf.push({ url, error: String(err) }); }
      }
      return res;
    }, config.smoke.hfFiles);
    check('page: app or interim probe ready', ready);
    check('page: crossOriginIsolated === true', probe.crossOriginIsolated === true && probe.sharedArrayBuffer === 'function');
    check('page: zero console errors', errors.length === 0, errors);
    check('page: no failed requests', failed.length === 0, failed);
    for (const h of probe.hf) check('page: Hugging Face fetch ' + h.url.replace('https://huggingface.co/', ''), (h.status === 200 || h.status === 206) && h.bytes > 0 && !h.error, h);
    check('page: info', true, { webgpu: probe.webgpu, webmcp: probe.webmcp, ttsEngine: probe.ttsEngine, warnings: warnings.slice(0, 10) });
    if (info.espeak) {
      // eSpeak NG's worker starts under the live headers (COEP) and phonemises, by messages only (its own protocol)
      const ph = await page.evaluate(async (url) => {
        const w = new Worker(url);
        try {
          await new Promise((res, rej) => { w.onmessage = (e) => e.data === 'ready' && res(undefined); w.onerror = (e) => rej(new Error(e.message || 'worker error')); setTimeout(() => rej(new Error('timeout')), 20000); });
          let id = 0;
          const call = (method, ...args) => new Promise((res) => { const c = ++id; w.onmessage = (e) => e.data?.callback === c && res(e.data.result[0]); w.postMessage({ method, args, callback: c }); });
          const v = await call('set_voice', 'gmw/en-US');
          return { voice: v, ipa: (await call('synthesize_ipa', 'Hello world')).ipa };
        } catch (err) { return { error: String(err?.message ?? err) }; } finally { w.terminate(); }
      }, base + '/' + info.espeak.worker);
      check('page: eSpeak NG worker phonemises', ph.voice === 0 && /h_ə_l_ˈoʊ w_ˈɜː_l_d/.test(ph.ipa ?? ''), ph);
    }
  } catch (err) {
    check('page: browser run', false, String(err?.message ?? err).slice(0, 500));
  } finally {
    await context?.close().catch(() => {});
    await rm(profile, { recursive: true, force: true });
  }
}

function finish() {
  const failedChecks = results.filter((r) => !r.ok);
  const skipped = results.filter((r) => r.ok === 'skip').length;
  console.log(JSON.stringify({ url: base, passed: results.length - failedChecks.length - skipped, skipped, failed: failedChecks.length, failures: failedChecks, results }, null, 1));
  process.exit(failedChecks.length ? 1 : 0);
}
