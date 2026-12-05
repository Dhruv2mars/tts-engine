#!/usr/bin/env bun
// Step-by-step footprint of the GPU engine's pieces in the lab page (per process kind, MiB above about:blank):
// page open -> bare worker -> GPUDevice -> weights uploaded -> programs + pipelines (first request) -> device destroyed -> worker gone.
//   bun probe.mjs [--engine-opts='{json}'] [--label=x]   (one JSON line appended to probe.jsonl)
import { appendFile } from 'node:fs/promises';
import { launch, startServer, sleep, HERE } from './lib/browser.mjs';
import { buildSampler, startSampler } from './lib/sampler.mjs';
import { buildScript } from './lib/drivers.mjs';
const args = Object.fromEntries(process.argv.slice(2).map((a) => { const m = a.match(/^--([^=]+)(?:=(.*))?$/); return m ? [m[1], m[2] ?? true] : [a, true]; }));
const eo = args['engine-opts'] ? JSON.parse(args['engine-opts']) : {};
const { policy, ...engineOpts } = eo;
buildSampler();
const server = await startServer(HERE + 'lab', args['engine-dir'] ? { ENGINE_DIR: args['engine-dir'] } : {});
const b = await launch({ gpu: true });
const s = await startSampler(b.pid);
const steps = [];
const snap = async (name, holdMs = 4000) => { await sleep(1500); const t0 = Date.now(); await sleep(holdMs); const w = s.window(t0, Date.now()); steps.push({ name, total: w.fpMean, kinds: Object.fromEntries(Object.entries(w.perKind).map(([k, v]) => [k, v.fpMean])) }); };
try {
  const page = b.page;
  await page.goto('about:blank'); await sleep(6000); await snap('blank');
  await page.goto(server.base + '/'); await page.waitForFunction(() => window.__fp?.ready); await sleep(8000); await snap('open');
  const c = { tier: 'gpu', policy: policy ?? {}, engineOpts: { warmLanes: 0, ...engineOpts } };
  await page.evaluate((c) => window.__fp.install(c), c); await snap('installed');
  await page.evaluate((c) => window.__fp.probeSpawn(c), c); await snap('worker');
  await page.evaluate(() => window.__fp.probe('probeDevice')); await snap('device');
  await page.evaluate(() => window.__fp.probe('probeDrop')); await snap('deviceDropped');
  await page.evaluate((c) => window.__fp.probe('init', { cfg: c }), c); await snap('weights');
  const { text } = buildScript(1051);
  const r = await page.evaluate((text) => window.__fp.probe('synth', { text, seed: 1051 }), text); await snap('afterGen');
  steps.at(-1).gpuBytes = r.gpuBytes; steps.at(-1).wallMs = Math.round(r.wallMs);
  await page.evaluate(() => { window.__fp.probe('dispose'); }); await snap('disposed');
  await page.evaluate(() => window.__fp.unload()); await snap('terminated');
} catch (e) { steps.push({ error: e.message }); }
await s.stop(); await b.close(); await server.stop();
const base = steps[0];
const rows = steps.map((x) => x.error ? x : { name: x.name, total: +(x.total - base.total).toFixed(1), ...Object.fromEntries(Object.entries(x.kinds).filter(([k]) => !['renderer:extension', 'utility:tracing'].includes(k)).map(([k, v]) => [k, +(v - (base.kinds[k] ?? 0)).toFixed(1)])), ...(x.gpuBytes ? { gpuMiB: +(x.gpuBytes / 2 ** 20).toFixed(1), wallMs: x.wallMs } : {}) });
await appendFile(HERE + 'probe.jsonl', JSON.stringify({ at: new Date().toISOString(), label: args.label ?? 'probe', engineOpts: eo, rows }) + '\n');
console.table(rows);
process.exit(0);
