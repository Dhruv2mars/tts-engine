#!/usr/bin/env bun
// Tier A teacher-forced gate for the GPU engine in the lab page: per-step conditioning / eos_logit / latent within 1e-3
// (max|a-b| / max|ref|), equal stop frames, PCM from the reference latents >= 40 dB, on seeds 1051, 2047, 3089.
//   bun gate.mjs [--engine-dir=<dir>] [--engine-opts='{json}']
import { launch, startServer, sleep, HERE } from './lib/browser.mjs';
import { loadCase, compareTrace, SEEDS } from './lib/teacher.mjs';
const args = Object.fromEntries(process.argv.slice(2).map((a) => { const m = a.match(/^--([^=]+)(?:=(.*))?$/); return m ? [m[1], m[2] ?? true] : [a, true]; }));
const c = { tier: 'gpu', policy: {}, engineOpts: args['engine-opts'] ? JSON.parse(args['engine-opts']) : {} };
const server = await startServer(HERE + 'lab', args['engine-dir'] ? { ENGINE_DIR: args['engine-dir'] } : {});
const b = await launch({ gpu: true });
const rows = [];
try {
  const page = b.page;
  await page.goto(server.base + '/'); await page.waitForFunction(() => window.__fp?.ready); await sleep(8000);
  await page.evaluate((c) => window.__fp.install(c), c);
  await page.evaluate((c) => window.__fp.load(c), c);
  for (const seed of SEEDS) {
    const ref = await loadCase(seed);
    const got = await page.evaluate(async ({ teacher, seed }) => {
      const r = await window.__fp.generate({ text: '', seed, teacher, keep: true });
      const u = new Uint8Array(r.audio.buffer, r.audio.byteOffset, r.audio.byteLength); let s = '';
      for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000));
      return { trace: r.trace, pcm: btoa(s) };
    }, { teacher: ref.trace, seed: ref.input.seed });
    const res = compareTrace(ref, { trace: got.trace, pcm: Buffer.from(got.pcm, 'base64') });
    rows.push({ seed, verdict: res.verdict, worst: Object.fromEntries(Object.entries(res.worst ?? {}).map(([k, v]) => [k, v.relative])),
      stops: res.chunks?.map((x) => x.actualStop + (x.equalStops ? '' : '!=' + x.expectedStop)).join(','), minSnrDb: Math.min(...(res.chunks ?? []).map((x) => +x.snrDb || Infinity)), reason: res.reason });
  }
} catch (e) { rows.push({ error: e.message }); }
await b.close(); await server.stop();
console.log(JSON.stringify({ verdict: rows.every((r) => r.verdict === 'PASS') ? 'PASS' : 'FAIL', engineDir: args['engine-dir'] ?? 'public/engine', opts: c.engineOpts, rows }, null, 1));
process.exit(0);
