#!/usr/bin/env bun
// Attribution probe for the product page's own memory (not a timing run): opens the product in one mode, then steps
// through host calls and reports MiB above about:blank per process kind after each step (5 s settle, 3 s window).
//   bun micro.mjs [--mode=js|ui] [--site=dist] [--port=8823] [--seed=indus] [--stub=gpu-probe,sw] [--gpu=off]
import { launch, startServer, sleep } from './lib/browser.mjs';
import { buildSampler, startSampler } from './lib/sampler.mjs';
const args = Object.fromEntries(process.argv.slice(2).map((a) => { const m = a.match(/^--([^=]+)(?:=(.*))?$/); return m ? [m[1], m[2] ?? true] : [a, true]; }));
const HERE = new URL('./', import.meta.url).pathname;
const MODEL = 'sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8';
const stub = String(args.stub ?? '').split(',').filter(Boolean);
buildSampler();
const server = await startServer(new URL('../../', import.meta.url).pathname, { SITE: args.site ?? 'dist', PORT: String(args.port ?? 8823) });
const b = await launch({ gpu: args.gpu !== 'off', seed: args.seed ? HERE + '.tmp/seed-' + args.seed : null });
const s = await startSampler(b.pid, { power: false });
const kinds = ['renderer', 'gpu', 'browser', 'utility:network', 'utility:storage'];
let base = null;
const out = [];
const take = async (name) => { await sleep(5000); const t0 = Date.now(); await sleep(3000); const w = s.window(t0, Date.now());
  const row = { step: name, total: +(w.fpMean - (base?.fpMean ?? w.fpMean)).toFixed(1) };
  for (const k of kinds) row[k] = +((w.perKind[k]?.fpMean ?? 0) - (base?.perKind[k]?.fpMean ?? 0)).toFixed(1);
  if (!base) base = w; out.push(row); console.error(JSON.stringify(row)); };
try {
  const page = b.page;
  if (stub.length) await page.addInitScript((stub) => {
    if (stub.includes('gpu-probe') && navigator.gpu) { const r = navigator.gpu.requestAdapter.bind(navigator.gpu); navigator.gpu.requestAdapter = async (o) => { const a = await r(o); return a && new Proxy(a, { get: (t, k) => k === 'requestDevice' ? async () => ({ destroy() {} }) : Reflect.get(t, k) }); }; }
    if (stub.includes('sw') && navigator.serviceWorker) navigator.serviceWorker.register = async () => ({});
  }, stub);
  await page.goto('about:blank'); await take('blank');
  await page.goto(server.base + (args.mode === 'ui' ? '/' : '/?ui=0'));
  await page.waitForFunction(() => window.ttsEngineTools); await page.evaluate(() => window.ttsEngineTools.ready);
  await take('open');
  await page.evaluate(() => window.ttsEngine.probe()); await take('probe');
  await page.evaluate((m) => window.ttsEngineTools.call('list_models', {}), MODEL); await take('list_models');
  await page.evaluate((m) => window.ttsEngineTools.call('install_model', { model: m }), MODEL); await take('installed');
  await page.evaluate((m) => window.ttsEngineTools.call('load_model', { model: m, releaseAfterMs: 0 }), MODEL); await take('loaded');
  const r = await page.evaluate((m) => window.ttsEngineTools.call('speak', { model: m, text: 'नमस्ते, आज मौसम बहुत अच्छा है और हम पार्क में टहलने जा रहे हैं।', seed: 1, format: 'pcm', delivery: 'inline' }).then((r) => ({ ok: r.ok, bytes: r.bytes })), MODEL);
  await take('spoke ' + JSON.stringify(r));
  await page.evaluate(() => window.ttsEngineTools.call('unload_model', {})); await take('unloaded');
  await page.evaluate(() => new Promise((r) => { const big = []; for (let i = 0; i < 3; i++) big.push(new Array(1e6).fill(i)); setTimeout(r, 100); })); // nudge GC
  await take('after GC nudge');
} finally { await s.stop(); await b.close(); await server.stop(); }
console.log(JSON.stringify({ args, out }));
