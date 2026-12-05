// A/B PCM check: the frozen 30 s scripts (seeds 1051, 2047, 3089) through two engine trees / configs in the lab page;
// prints sha256, wall time and GPU bytes per seed, and the SNR of B against A on seed 1051.
//   A=<engine dir> B=<engine dir> CFG_A='{json}' CFG_B='{json}' ONLY=A|B bun ab.mjs   (defaults: A = .tmp/engine-base, B = public/engine)
import { launch, startServer, sleep, HERE } from './lib/browser.mjs';
import { buildScript, SEEDS } from './lib/drivers.mjs';
const [dirA, dirB] = [process.env.A ?? HERE + '.tmp/engine-base', process.env.B ?? new URL('../../public/engine/', import.meta.url).pathname];
const c0 = JSON.parse(process.env.CFG ?? '{"tier":"gpu","policy":{}}');
const cfgs = { A: process.env.CFG_A ? JSON.parse(process.env.CFG_A) : c0, B: process.env.CFG_B ? JSON.parse(process.env.CFG_B) : c0 };
const out = {};
for (const [name, dir] of [['A', dirA], ['B', dirB]].filter(([n]) => !process.env.ONLY || process.env.ONLY === n)) {
  const c = cfgs[name];
  const server = await startServer(HERE + 'lab', { ENGINE_DIR: dir });
  const b = await launch({ gpu: true });
  const page = b.page;
  page.on('pageerror', (e) => console.log('[pageerror]', e.message));
  try {
    await page.goto(server.base + '/'); await page.waitForFunction(() => window.__fp?.ready); await sleep(8000);
    await page.evaluate((c) => window.__fp.install(c), c);
    const info = await page.evaluate((c) => window.__fp.load(c), c);
    const res = [];
    for (const seed of SEEDS) {
      const { text } = buildScript(seed);
      const r = await page.evaluate(async ({ text, seed }) => { const r = await window.__fp.generate({ text, seed, keep: true }); const a = r.audio; delete r.audio; window['pcm' + seed] = a; return r; }, { text, seed });
      res.push([seed, r.pcmSha256.slice(0, 16), Math.round(r.wallMs), r.gpuBytes, r.chunkFrames.join(','), r.kvRetries ?? 0].join(' '));
    }
    const pcm = await page.evaluate(() => Array.from(window.pcm1051));
    out[name] = { info: { loadMs: Math.round(info.loadMs), gpuBytes: info.gpuBytes, cold: info.cold && { compileMs: Math.round(info.cold.compileMs), fetchMs: Math.round(info.cold.fetchMs) } }, res, pcm };
  } catch (e) { out[name] = { error: e.message }; }
  await b.close(); await server.stop();
}
let snr = null;
if (out.A?.pcm && out.B?.pcm && out.A.pcm.length === out.B.pcm.length) { let s = 0, n = 0; for (let i = 0; i < out.A.pcm.length; i++) { s += out.A.pcm[i] ** 2; n += (out.A.pcm[i] - out.B.pcm[i]) ** 2; } snr = n ? 10 * Math.log10(s / n) : Infinity; }
for (const k of ['A', 'B']) delete out[k]?.pcm;
console.log(JSON.stringify({ ...out, snrDb: snr }));
process.exit(0);
