#!/usr/bin/env bun
// Indus Pocket gpu tier: host (pack + Hugging Face files, through createHost().speak) vs the research prototype's engine
// (its own files), same 30 s scripts and seeds as the prototype's climb bench. Reports PCM parity (bit-identical or SNR)
// and end-to-end time per script, medians of --reps runs, alternating host/prototype. Run it under the bench lock:
//   cd <prototype>/app && bun bench/lock.mjs -- bun <repo>/tools/parity.mjs
// Usage: bun tools/parity.mjs [--proto=<prototype dir>] [--reps=5] [--port=8792]
import { join } from 'node:path';
import { startServer, launch, OUT } from './lib/browser.mjs';

const args = Object.fromEntries(process.argv.slice(2).map((a) => { const [k, ...v] = a.replace(/^--/, '').split('='); return [k, v.length ? v.join('=') : true]; }));
const PROTO = args.proto ?? process.env.PROTO_DIR;
if (!PROTO) { console.error('usage: bun tools/parity.mjs --proto=<research prototype dir with app/ and models/> (or env PROTO_DIR)'); process.exit(2); }
const { buildScript, seeds, warmupSeed } = await import(PROTO + '/app/bench/lib/script.mjs');
const reps = Number(args.reps ?? 5);
const IP = 'sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8';
const srv = await startServer(Number(args.port ?? 8792), { PROTO });
const { context, close } = await launch({ webgpu: true, profile: join(OUT, 'profile') });
const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
try {
  const page = context.pages()[0] ?? await context.newPage();
  await page.goto(srv.base + '/host/selftest.html?idle=0&tiers=gpu');
  await page.evaluate(() => window.__ready);
  await page.evaluate(async (m) => { await ttsEngine.install(m); await ttsEngine.load(m); }, IP);
  await page.evaluate(async () => {
    const src = `import { PocketGpuEngine } from '${location.origin}/proto/engine/pocket-gpu.js';
      const e = new PocketGpuEngine();
      const ready = e.init({ loadBytes: async (p) => new Uint8Array(await (await fetch('${location.origin}/proto-models/' + p)).arrayBuffer()), opts: {} });
      onmessage = async ({ data }) => { await ready; const r = await e.synth(data.text, { seed: data.seed }); postMessage({ audio: r.audio, sr: r.sampleRate }, [r.audio.buffer]); };`;
    const w = new Worker(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })), { type: 'module' });
    window.__proto = (text, seed) => new Promise((res) => { const t0 = performance.now(); w.onmessage = ({ data }) => res({ ms: performance.now() - t0, audio: data.audio, sr: data.sr }); w.postMessage({ text, seed }); });
    window.__host = async (m, text, seed) => { const t0 = performance.now(); const r = await ttsEngine.speak({ model: m, text, seed, format: 'pcm' }); const audio = new Float32Array(await r.blob.arrayBuffer()); return { ms: performance.now() - t0, audio, sr: r.sampleRate, tier: r.tier }; };
    window.__cmp = (a, b) => {
      let same = a.length === b.length, sig = 0, err = 0, max = 0;
      const n = Math.min(a.length, b.length);
      for (let i = 0; i < n; i++) { const d = a[i] - b[i]; if (d !== 0) same = false; sig += b[i] * b[i]; err += d * d; max = Math.max(max, Math.abs(d)); }
      return { same, lenA: a.length, lenB: b.length, maxAbs: max, snrDb: err === 0 ? Infinity : 10 * Math.log10(sig / err) };
    };
  });
  const warm = buildScript(warmupSeed).text;
  await page.evaluate(async ({ m, t }) => { await __proto(t, 7039); await __host(m, t, 7039); }, { m: IP, t: warm });
  const rows = [];
  for (const seed of seeds) {
    const text = buildScript(seed).text;
    const r = await page.evaluate(async ({ m, text, seed, reps }) => {
      const h = [], p = []; let cmp = null, audioS = 0, tier = '';
      for (let i = 0; i < reps; i++) {
        const a = await __host(m, text, seed); const b = await __proto(text, seed);
        h.push(a.ms); p.push(b.ms); tier = a.tier;
        if (!cmp) { cmp = __cmp(a.audio, b.audio); audioS = b.audio.length / b.sr; }
      }
      return { h, p, cmp, audioS, tier };
    }, { m: IP, text, seed, reps });
    const row = { seed, tier: r.tier, audioS: r.audioS.toFixed(2), hostMs: Math.round(median(r.h)), protoMs: Math.round(median(r.p)),
      ratio: (median(r.h) / median(r.p)).toFixed(3), hostPer30s: (median(r.h) / 1000 / r.audioS * 30).toFixed(3), protoPer30s: (median(r.p) / 1000 / r.audioS * 30).toFixed(3),
      bitIdentical: r.cmp.same, snrDb: r.cmp.snrDb === null ? 'inf' : Number.isFinite(r.cmp.snrDb) ? r.cmp.snrDb.toFixed(1) : 'inf', maxAbs: r.cmp.maxAbs, runsHost: r.h.map(Math.round).join(','), runsProto: r.p.map(Math.round).join(',') };
    rows.push(row);
    console.log(JSON.stringify(row));
  }
  const worst = Math.max(...rows.map((r) => Number(r.ratio)));
  const parity = rows.every((r) => r.bitIdentical || Number(r.snrDb) >= 100 || r.snrDb === 'inf');
  console.log(`\nparity: ${parity ? 'PASS' : 'FAIL'}; worst host/prototype time ratio ${worst.toFixed(3)} (${worst <= 1.10 ? 'PASS' : 'FAIL'}, limit 1.10)`);
  process.exitCode = parity && worst <= 1.10 ? 0 : 1;
} finally { await close(); await srv.stop(); }
