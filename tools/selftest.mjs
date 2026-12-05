#!/usr/bin/env bun
// Host self-test in headless Helium (throwaway browser process, persistent profile under .tmp/ so Hugging Face downloads
// are cached between runs; --fresh wipes it). For each recipe on each tier this machine supports and for the generic
// repos: resolve -> install from Hugging Face (+ packs) -> reload offline -> speak a fixed sentence twice (same seed:
// same sha256) -> check the audio -> unload -> resources() and the browser's RSS show the memory returned.
// Then the same with WebGPU disabled (tiers picked by probing), plus the pack-fallback check (and --resume).
// Usage: bun tools/selftest.mjs [--fresh] [--only=kokoro,mms] [--no-nogpu] [--resume] [--port=8792]
import { rm } from 'node:fs/promises';
import { join } from 'node:path';
import { startServer, launch, OUT } from './lib/browser.mjs';

const args = Object.fromEntries(process.argv.slice(2).map((a) => { const [k, ...v] = a.replace(/^--/, '').split('='); return [k, v.length ? v.join('=') : true]; }));
const PROFILE = join(OUT, 'profile');
if (args.fresh) await rm(PROFILE, { recursive: true, force: true });
const EN = 'The quick brown fox jumps over the lazy dog, and then it takes a long nap in the warm afternoon sun.';
const HI = 'नमस्ते, आज मौसम बहुत अच्छा है और हम पार्क में टहलने जा रहे हैं।';
const IP = 'sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8';
const CASES = [
  { key: 'indus-gpu', model: IP, kind: 'recipe', tier: 'gpu', text: HI },
  { key: 'indus-wasm', model: IP, kind: 'recipe', tier: 'wasm', text: HI },
  { key: 'indus-stock', model: IP, kind: 'recipe', tier: 'stock', text: HI },
  { key: 'kokoro', model: 'onnx-community/Kokoro-82M-v1.0-ONNX', kind: 'recipe', tier: 'stock', text: EN, voice: 'af_heart' },
  { key: 'supertonic', model: 'Supertone/supertonic-3', kind: 'recipe', tier: 'stock', text: EN },
  { key: 'mms', model: 'Xenova/mms-tts-eng', kind: 'generic', tier: 'stock', text: EN },
  { key: 'speecht5', model: 'Xenova/speecht5_tts', kind: 'unsupported', tier: 'stock', text: EN }, // Transformers.js 4.3.2 bug; must say so
  { key: 'supertonic-tjs', model: 'onnx-community/Supertonic-TTS-ONNX', kind: 'generic', tier: 'stock', text: EN, voice: 'F1' },
  { key: 'no-onnx', model: 'suno/bark-small', kind: 'unsupported' },
  { key: 'alias', model: 'hexgrad/Kokoro-82M', kind: 'recipe', aliasOf: 'onnx-community/Kokoro-82M-v1.0-ONNX' }, // PyTorch original -> Kokoro recipe
  { key: 'not-found', model: 'example/does-not-exist', kind: 'missing' }, // resolve() rejects with code unknown_model
];
const only = args.only ? String(args.only).split(',') : null;
const port = Number(args.port ?? 8792);
const MB = (b) => (b / 1e6).toFixed(1);
const signed = (b) => (b >= 0 ? '+' : '') + MB(b);

/** RSS (bytes) of every process of the browser using this profile. */
async function browserRss() {
  const out = await new Response(Bun.spawn(['ps', '-axo', 'rss=,command='], { stdout: 'pipe' }).stdout).text();
  let kb = 0;
  for (const line of out.split('\n')) if (line.includes(PROFILE) || (line.includes('Helium') && line.includes('--type=') && line.includes(OUT))) kb += Number(line.trim().split(/\s+/)[0]) || 0;
  return kb * 1024;
}

/** Plausible speech: sample rate as the model says, 0.03-0.2 s of audio per character, not silent. */
function checkWav(head, r, text, info) {
  const errs = [];
  const b = Uint8Array.from(head);
  const tag = String.fromCharCode(...b.subarray(0, 4)) + String.fromCharCode(...b.subarray(8, 12));
  if (tag !== 'RIFFWAVE') errs.push('not a WAV header');
  const sr = new DataView(b.buffer).getUint32(24, true);
  if (sr !== r.sampleRate || (info.sampleRate && sr !== info.sampleRate)) errs.push('sample rate ' + sr + ' (model says ' + info.sampleRate + ')');
  const perChar = r.durationMs / 1000 / [...text].length;
  if (perChar < 0.03 || perChar > 0.2) errs.push('implausible duration ' + r.durationMs + ' ms for ' + [...text].length + ' chars');
  if (r.rms !== undefined && r.rms < 1e-3) errs.push('silent (rms ' + r.rms + ')');
  return errs;
}

async function runPass({ webgpu }) {
  const srv = await startServer(port);
  const { context, close } = await launch({ webgpu, profile: PROFILE }).catch(async (e) => { await srv.stop(); throw e; });
  const rows = [];
  try {
    const page = context.pages()[0] ?? await context.newPage();
    const logs = [];
    page.on('console', (m) => { if (m.type() === 'error' && !m.text().includes('Failed to load resource')) logs.push(m.text().slice(0, 300)); });
    page.on('pageerror', (e) => logs.push('pageerror ' + e.message));
    for (const c of CASES) {
      if (only && !only.includes(c.key)) continue;
      const tierParam = webgpu ? '&tiers=' + c.tier : '';
      if (!webgpu && c.key !== 'indus-gpu' && c.key.startsWith('indus') && c.key !== 'indus-wasm') continue; // probing picks the tier
      if (!webgpu && c.key === 'indus-gpu') continue;
      const row = { model: c.key, repo: c.model, support: '', tier: '', installMB: '', fetchedMB: '', loadMs: '', genMs: '', audioS: '', ok: false, sameSha: false, sha: '', memLoaded: '', memAfter: '', release: '', note: '' };
      rows.push(row);
      const url = srv.base + '/host/selftest.html?idle=0' + tierParam;
      try {
        await page.goto(url);
        await page.evaluate(() => window.__ready);
        if (c.kind === 'missing') {
          const e = await page.evaluate((m) => ttsEngine.resolve(m).then((i) => ({ resolved: i.support }), (e) => ({ code: e.code, message: e.message })), c.model);
          row.support = 'error ' + (e.code ?? e.resolved); row.tier = '-'; row.ok = e.code === 'unknown_model' && !!e.message; row.note = e.message ?? 'resolved as ' + e.resolved;
          console.log((webgpu ? '' : '[no webgpu] ') + JSON.stringify(row));
          continue;
        }
        const info = await page.evaluate((m) => ttsEngine.resolve(m), c.model);
        row.support = info.support; row.tier = info.activeTier ?? '-';
        if (info.support !== c.kind) throw new Error('support ' + info.support + ' (expected ' + c.kind + '): ' + (info.unsupportedReason ?? ''));
        if (c.kind === 'unsupported') { row.ok = !!info.unsupportedReason; row.note = info.unsupportedReason; console.log(JSON.stringify(row)); continue; }
        if (c.aliasOf) { row.ok = info.id === c.aliasOf && info.resolvedFrom === c.model && !!info.aliasNote; row.note = info.id + ' (' + info.aliasNote + ')'; console.log(JSON.stringify(row)); continue; }
        if (webgpu && info.activeTier !== c.tier) throw new Error('active tier ' + info.activeTier + ' (expected ' + c.tier + ')');
        const inst = await page.evaluate(async (m) => {
          const before = (await ttsEngine.resolve(m)).downloadBytes;
          await ttsEngine.install(m);
          const r = await ttsEngine.resolve(m);
          const mk = await (await ttsEngine.storeP).marker(m, r.activeTier); // this tier's files (perModel counts every installed tier)
          return { before, installed: r.installed, last: ttsEngine.lastInstall ?? null, tierBytes: mk?.bytes ?? 0, perModel: (await ttsEngine.resources()).storage.perModel[m] };
        }, c.model);
        if (!inst.installed) throw new Error('not installed after install()');
        row.installMB = MB(inst.tierBytes); row.fetchedMB = inst.last?.model === c.model ? MB(inst.last.fetchedBytes + inst.last.runtimeBytes) : '0 (cached)';
        // reload with the network off: the service worker serves the app, OPFS holds the model
        await context.setOffline(true);
        await page.reload();
        await page.evaluate(() => window.__ready);
        const off = await page.evaluate(async (m) => { const r = await ttsEngine.resolve(m); return { installed: r.installed, tier: r.activeTier, support: r.support }; }, c.model);
        if (!off.installed) throw new Error('offline after reload: not installed (' + JSON.stringify(off) + ')');
        const rss0 = await browserRss();
        const sp = await page.evaluate(async ({ m, text, voice }) => {
          const req = { model: m, text, seed: 1234, ...(voice ? { voice } : {}) };
          const a = await __speak(req, true);
          const b = await __speak(req, true);
          // rms of the samples (WAV PCM16 after 44 header bytes)
          const bytes = Uint8Array.fromBase64(a.b64); const pcm = new Int16Array(bytes.buffer, 44, (bytes.length - 44) >> 1);
          let s = 0; for (const x of pcm) s += (x / 32768) ** 2;
          const mem = await ttsEngine.resources();
          return { a: { ...a, b64: undefined, rms: Math.sqrt(s / pcm.length) }, b: { ...b, b64: undefined }, mem };
        }, { m: c.model, text: c.text, voice: c.voice });
        const rssLoaded = await browserRss();
        await context.setOffline(false);
        row.sameSha = sp.a.sha256 === sp.b.sha256; row.sha = sp.a.sha256;
        row.loadMs = Math.round(sp.a.timings.loadMs); row.genMs = Math.round(sp.b.timings.totalMs); row.audioS = (sp.a.durationMs / 1000).toFixed(2);
        row.tier = sp.a.tier;
        const errs = checkWav(sp.a.head, sp.a, c.text, info);
        if (!row.sameSha) errs.push('sha256 differs between two runs with the same seed');
        row.memLoaded = 'gpu ' + MB(sp.mem.memory.gpuBytes) + ' / wasm ' + MB(sp.mem.memory.wasmHeapBytes) + ' MB, rss ' + signed(rssLoaded - rss0);
        await page.evaluate(() => ttsEngine.unload());
        await page.waitForTimeout(1500);
        const after = await page.evaluate(() => ttsEngine.resources());
        const rssAfter = await browserRss();
        if (after.loaded.length || after.memory.gpuBytes || after.memory.wasmHeapBytes) errs.push('memory not returned: ' + JSON.stringify(after.memory));
        row.memAfter = 'gpu ' + MB(after.memory.gpuBytes) + ' / wasm ' + MB(after.memory.wasmHeapBytes) + ' MB, rss ' + signed(rssAfter - rssLoaded);
        // Release policy (every tier and loader): released 1 s after a request (no worker, 0 bytes), the next request
        // reloads it (timings.reload) with the same audio, then it is loaded again.
        const req = { model: c.model, text: c.text, seed: 1234, ...(c.voice ? { voice: c.voice } : {}) };
        await page.evaluate((req) => __speak({ ...req, releaseAfterMs: 1000 }), req);
        const rssWarm = await browserRss();
        await page.waitForTimeout(3000);
        const rel = await page.evaluate(async (m) => { const r = await ttsEngine.resources(); return { row: r.loaded.find((l) => l.model === m), bytes: r.memory.gpuBytes + r.memory.wasmHeapBytes }; }, c.model);
        const rssRel = await browserRss();
        const again = await page.evaluate(async (req) => { const s = await __speak({ ...req, releaseAfterMs: 0 }); const r = await ttsEngine.resources(); await ttsEngine.unload(); return { reload: s.timings.reload, loadMs: s.timings.loadMs, sha: s.sha256, state: r.loaded.find((l) => l.model === req.model)?.state }; }, req);
        if (rel.row?.state !== 'released' || rel.bytes || !again.reload || again.sha !== sp.a.sha256 || again.state !== 'loaded') errs.push('release policy: ' + JSON.stringify({ rel, again: { ...again, sameSha: again.sha === sp.a.sha256 } }));
        row.release = 'released ' + signed(rssRel - rssWarm) + ' MB rss, reload ' + Math.round(again.loadMs) + ' ms';
        row.ok = errs.length === 0;
        row.note = errs.join('; ');
      } catch (e) {
        await context.setOffline(false);
        row.note = String(e?.message ?? e).split('\n')[0].slice(0, 300) + (logs.length ? ' | console: ' + logs.slice(-2).join(' | ') : '');
      }
      logs.length = 0;
      console.log((webgpu ? '' : '[no webgpu] ') + JSON.stringify(row));
    }
    if (webgpu && (!only || only.includes('fallback'))) rows.push(await fallbackCheck(page, srv));
    if (webgpu && args.resume) rows.push(await resumeCheck(page, srv));
  } finally { await close(); await srv.stop(); }
  return rows;
}

/** Packs unreachable: install must fall back gpu -> wasm -> stock and say so. Uses the Cache Storage backend (an empty,
 *  separate store) and stops as soon as the stock tier starts downloading. */
async function fallbackCheck(page, srv) {
  const row = { model: 'pack-fallback', repo: IP, support: 'recipe', tier: '', ok: false, note: '' };
  try {
    await page.goto(srv.base + '/host/selftest.html?idle=0&storage=cache&nosw&packs=' + encodeURIComponent(srv.base + '/packs-gone/'));
    await page.evaluate(() => window.__ready);
    const r = await page.evaluate(async (m) => {
      const notes = [];
      const off = ttsEngine.on((e) => { if (e.type === 'state' && e.detail?.includes('falling back')) notes.push(e.detail); });
      const started = new Promise((res) => ttsEngine.on((e) => { if (e.type === 'install-progress' && e.progress.loadedBytes > 0 && notes.length >= 2) res(); }));
      const inst = ttsEngine.install(m).then(() => 'done', (e) => 'error: ' + e.message);
      const first = await Promise.race([started.then(() => 'stock started'), inst, new Promise((res) => setTimeout(() => res('timeout'), 120000))]);
      off();
      return { first, notes, info: await ttsEngine.resolve(m) };
    }, IP);
    row.tier = r.info.activeTier;
    row.ok = r.notes.length === 2 && r.info.activeTier === 'stock' && /falling back from gpu to wasm/.test(r.notes[0]) && /falling back from wasm to stock/.test(r.notes[1]);
    row.note = r.first + '; ' + r.notes.join(' | ');
    await page.goto('about:blank'); // abandon the stock download
  } catch (e) { row.note = String(e?.message ?? e).slice(0, 300); }
  console.log(JSON.stringify(row));
  return row;
}

/** Interrupt a Hugging Face download and resume it with HTTP ranges (OPFS backend; uses MMS, 38 MB, re-downloaded). */
async function resumeCheck(page, srv) {
  const row = { model: 'resume', repo: 'Xenova/mms-tts-eng', ok: false, note: '' };
  const m = 'Xenova/mms-tts-eng';
  try {
    await page.goto(srv.base + '/host/selftest.html?idle=0&nosw');
    await page.evaluate(() => window.__ready);
    await page.evaluate((m) => ttsEngine.uninstall(m), m);
    await page.evaluate((m) => new Promise((res) => { ttsEngine.install(m, (p) => { if (p.totalBytes - p.loadedBytes < 26e6) res(); }) /* ~12 MB of model in; cached runtime counts as loaded */.catch(() => {}); }), m);
    await page.goto('about:blank'); // kill the page mid-download: the install worker dies with it
    await page.goto(srv.base + '/host/selftest.html?idle=0&nosw');
    await page.evaluate(() => window.__ready);
    const r = await page.evaluate(async (m) => { const res0 = await ttsEngine.resources(); await ttsEngine.install(m); return { partial: res0.storage.perModel[m] ?? 0, last: ttsEngine.lastInstall, installed: (await ttsEngine.resolve(m)).installed }; }, m);
    row.ok = r.installed && r.last.resumedBytes > 0 && r.last.fetchedBytes < 38366029;
    row.note = 'on disk before resume ' + MB(r.partial) + ' MB; resumed from ' + MB(r.last.resumedBytes) + ' MB; fetched ' + MB(r.last.fetchedBytes) + ' MB to finish';
  } catch (e) { row.note = String(e?.message ?? e).slice(0, 300); }
  console.log(JSON.stringify(row));
  return row;
}

const all = [...await runPass({ webgpu: true }), ...(args['no-nogpu'] ? [] : (await runPass({ webgpu: false })).map((r) => ({ ...r, model: r.model + ' (no WebGPU)' })))];
const cols = ['model', 'support', 'tier', 'installMB', 'fetchedMB', 'loadMs', 'genMs', 'audioS', 'sameSha', 'sha', 'ok', 'memLoaded', 'memAfter', 'release', 'note'];
console.log('\n| ' + cols.join(' | ') + ' |\n|' + cols.map(() => '---').join('|') + '|');
for (const r of all) console.log('| ' + cols.map((c) => String(c === 'sha' ? (r.sha ?? '').slice(0, 16) : r[c] ?? '')).join(' | ') + ' |');
const failed = all.filter((r) => !r.ok);
console.log(failed.length ? '\nFAILED: ' + failed.map((r) => r.model).join(', ') : '\nall passed');
process.exit(failed.length ? 1 : 0);
