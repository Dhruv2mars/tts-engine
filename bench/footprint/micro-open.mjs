#!/usr/bin/env bun
// Renderer cost of just opening a page: fresh browser per URL, MiB above about:blank per process kind (open, settled).
//   bun micro-open.mjs --site=<dir> /path1 /path2 ...
import { launch, startServer, sleep } from './lib/browser.mjs';
import { buildSampler, startSampler } from './lib/sampler.mjs';
const args = process.argv.slice(2), site = args.find((a) => a.startsWith('--site='))?.slice(7) ?? 'dist', paths = args.filter((a) => !a.startsWith('--'));
buildSampler();
const server = await startServer(new URL('../../', import.meta.url).pathname, { SITE: site, PORT: '8824' });
const kinds = ['renderer', 'gpu', 'browser'];
try {
  for (const p of paths) for (let rep = 0; rep < 2; rep++) {
    const b = await launch({ gpu: true }); const s = await startSampler(b.pid, { power: false });
    try {
      const win = async () => { await sleep(6000); const t0 = Date.now(); await sleep(3000); return s.window(t0, Date.now()); };
      await b.page.goto('about:blank'); const base = await win();
      await b.page.goto(server.base + p); const w = await win();
      const heap = await b.page.evaluate(() => performance.memory?.usedJSHeapSize ?? null);
      console.log(p, rep, 'total', (w.fpMean - base.fpMean).toFixed(1), kinds.map((k) => k + ' ' + ((w.perKind[k]?.fpMean ?? 0) - (base.perKind[k]?.fpMean ?? 0)).toFixed(1)).join(' '), 'jsHeap', heap && (heap / 2 ** 20).toFixed(1));
    } finally { await s.stop(); await b.close(); }
  }
} finally { await server.stop(); }
