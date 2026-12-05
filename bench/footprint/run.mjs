#!/usr/bin/env bun
// Footprint harness: what the page costs the machine, relative to a blank page in the same headless Helium session.
//   bun run.mjs --target=proto --engine=indus-pocket-gpu --backend=webgpu --label=x
//   bun run.mjs --target=host  --model=indus-pocket --tier=gpu --label=x
// Options: --gpu=off (launch with --disable-gpu)  --idle=60 (s)  --gens=10  --settle=8 (s)  --infra (memory-infra dumps)
//          --save-pcm (write the first 30 s script's PCM to pcm/<label>.f32)  --engine-opts='{json}'  --threads=4  --repeat=N
// Output: one JSON line per run appended to results.jsonl, and a table on stdout.
import { appendFile, mkdir, writeFile } from 'node:fs/promises';
import { loadavg } from 'node:os';
import { launch, startServer, sleep, HERE } from './lib/browser.mjs';
import { buildSampler, startSampler } from './lib/sampler.mjs';
import { heapUsage, memoryInfra } from './lib/cdp.mjs';
import { protoDriver, hostDriver, labDriver, buildScript, SEEDS } from './lib/drivers.mjs';
import { cleanup } from '../../tools/lib/owned.mjs';

const REPO = new URL('../../', import.meta.url).pathname;
const PROTO = process.env.PROTO_APP ?? (() => { throw new Error('set PROTO_APP to the prototype app directory (the Phase 2 scratch app/)'); })();
const args = Object.fromEntries(process.argv.slice(2).map((a) => { const m = a.match(/^--([^=]+)(?:=(.*))?$/); return m ? [m[1], m[2] ?? true] : [a, true]; }));
const cfg = {
  target: args.target ?? 'proto', engine: args.engine ?? 'indus-pocket-gpu', model: args.model, tier: args.tier,
  backend: args.backend ?? 'webgpu', threads: +(args.threads ?? 4), gpu: args.gpu !== 'off',
  engineOpts: args['engine-opts'] ? JSON.parse(args['engine-opts']) : {}, idleS: +(args.idle ?? 60), gens: +(args.gens ?? 10),
  settleS: +(args.settle ?? 8), infra: !!args.infra, savePcm: !!args['save-pcm'], label: args.label ?? 'unlabelled',
  path: args.path, mode: args.mode, site: args.site ?? 'dist', script: args.script ?? 'all', engineDir: args['engine-dir'] ?? null, gen1: args.gen1 !== 'off', heap: args.heap !== 'off',
};
const MiB = 2 ** 20;
const log = (...a) => console.error(new Date().toISOString().slice(11, 19), ...a);

async function runOnce(rep) {
  const maxMs = +(args['max-min'] ?? 15) * 60000;
  const driver = cfg.target === 'host' ? hostDriver(cfg) : cfg.target === 'lab' ? labDriver(cfg) : protoDriver(cfg);
  const dir = cfg.target === 'host' ? REPO : cfg.target === 'lab' ? HERE + 'lab' : PROTO;
  const server = await startServer(dir, cfg.target === 'proto' ? { CLIMB: '1' } : cfg.target === 'host' ? { SITE: cfg.site, ...(args.port ? { PORT: String(args.port) } : {}) } : { PROTO_APP: PROTO, ...(args['engine-dir'] ? { ENGINE_DIR: args['engine-dir'] } : {}) });
  const b = await launch({ gpu: cfg.gpu, seed: args.seed ? HERE + '.tmp/seed-' + args.seed : null });
  const s = await startSampler(b.pid);
  const rec = { id: new Date().toISOString() + '-' + Math.random().toString(16).slice(2, 8), label: cfg.label, rep, cfg: { ...cfg, url: server.base + driver.path },
    load1AtStart: +loadavg()[0].toFixed(2), states: {}, gens: [], extra: {}, messages: b.messages };
  const hold = async (name, ms) => { const t0 = Date.now(); await sleep(ms); const w = s.window(t0, Date.now()); rec.states[name] = w; log(name, 'fp', w?.fpMean, 'MiB rss', w?.rssMean, 'cpu', w?.cpuCores); return w; };
  const during = async (name, fn) => { const t0 = Date.now(); const r = await fn(); await sleep(250); rec.states[name] = s.window(t0, Date.now()); log(name, 'fp peak', rec.states[name]?.fpPeak, 'mean', rec.states[name]?.fpMean); return r; };
  const settle = cfg.settleS * 1000;
  const watchdog = setTimeout(async () => { // a hung page or CDP call: record what we have and leave
    rec.error = 'watchdog: run exceeded ' + maxMs / 60000 + ' min'; log(rec.error);
    try { process.kill(b.pid, 'SIGKILL'); } catch {}
    try { s.stop(); summarize(rec); await appendFile(HERE + 'results.jsonl', JSON.stringify(rec) + '\n'); await server.stop(); } finally { process.exit(3); }
  }, maxMs);
  try {
    const page = b.page;
    await driver.prepare(page);
    // 1. blank page in the same session
    await page.goto('about:blank');
    await sleep(settle);
    await hold('blank', 5000);
    if (cfg.infra) rec.extra.infraBlank = await memoryInfra(b.cdp).catch((e) => ({ error: e.message }));
    // 2. page open
    await page.goto(server.base + driver.path);
    await driver.ready(page);
    await sleep(settle);
    await hold('open', 5000);
    if (cfg.infra) rec.extra.infraOpen = await memoryInfra(b.cdp).catch((e) => ({ error: e.message }));
    // 3. installed, not loaded
    await during('install', () => driver.install(page));
    await sleep(settle);
    await hold('installed', 5000);
    // 4. load, then idle
    rec.loadInfo = await during('load', () => driver.load(page));
    rec.resourcesLoaded = await driver.resources(page).catch((e) => ({ error: e.message }));
    const idleT0 = Date.now();
    await sleep(cfg.idleS * 1000);
    rec.states.idle = s.window(idleT0 + Math.min(10000, cfg.idleS * 500), Date.now()); // skip the first 10 s after load
    rec.states.idleFull = s.window(idleT0, Date.now());
    log('idle fp', rec.states.idle.fpMean, 'cpu', rec.states.idle.cpuCores, 'power', rec.states.idle.powerW?.all);
    if (cfg.heap) rec.extra.heapIdle = await heapUsage(b.cdp).catch((e) => ({ error: e.message }));
    rec.extra.uaMemoryIdle = await page.evaluate(() => (self.crossOriginIsolated && performance.measureUserAgentSpecificMemory
      ? Promise.race([performance.measureUserAgentSpecificMemory().then((m) => ({ bytes: m.bytes, breakdown: m.breakdown.filter((x) => x.bytes > 1 << 20).map((x) => ({ bytes: x.bytes, types: x.types, scope: x.attribution.map((a) => a.scope + ':' + (a.url ?? '').replace(/^https?:\/\/[^/]+/, '')) })) })), new Promise((r) => setTimeout(() => r({ timeout: true }), 30000))])
      : null)).catch((e) => ({ error: e.message }));
    if (cfg.infra) rec.extra.infraIdle = await memoryInfra(b.cdp).catch((e) => ({ error: e.message }));
    await sleep(3000);
    // 5. working: one 30 s script, then ten back to back
    if (cfg.gen1) {
      const sc = buildScript(SEEDS[0], cfg.script);
      const g = await during('gen1', () => driver.generate(page, { ...sc, keep: cfg.savePcm }));
      rec.gen1 = g;
      if (cfg.savePcm) { await mkdir(HERE + 'pcm', { recursive: true }); await writeFile(HERE + 'pcm/' + cfg.label + '.' + (cfg.target === 'host' ? 'bin' : 'f32'), await driver.pcm(page)); }
      await sleep(3000);
    }
    const tG = Date.now();
    for (let i = 0; i < cfg.gens; i++) {
      const sc = buildScript(SEEDS[i % 3], cfg.script);
      const g = await driver.generate(page, sc);
      const snap = s.snapshot();
      rec.gens.push({ ...g, seed: sc.seed, fpAfter: +(snap.fp.total / MiB).toFixed(1), rssAfter: +(snap.rss.total / MiB).toFixed(1) });
      log('gen', i, Math.round(g.wallMs), 'ms', (g.audioMs / 1000).toFixed(1), 's audio, fp', rec.gens.at(-1).fpAfter);
    }
    await sleep(250);
    if (cfg.gens) rec.states.gens = s.window(tG, Date.now());
    rec.resourcesWorking = await driver.resources(page).catch((e) => ({ error: e.message }));
    if (cfg.heap) rec.extra.heapWorking = await heapUsage(b.cdp).catch((e) => ({ error: e.message }));
    if (cfg.infra) rec.extra.infraWorking = await memoryInfra(b.cdp).catch((e) => ({ error: e.message }));
    await sleep(8000);
    await hold('postIdle', +(args['post-idle'] ?? 20) * 1000); // loaded and idle again, after work (lazily committed GPU memory is now resident)
    // 6. unload: level every second for 15 s
    const tU = Date.now();
    await driver.unload(page);
    rec.unloadTimeline = [];
    for (let i = 1; i <= 15; i++) { await sleep(1000 - ((Date.now() - tU) % 1000)); const sn = s.snapshot(); rec.unloadTimeline.push([Math.round((Date.now() - tU) / 100) / 10, +(sn.fp.total / MiB).toFixed(1), +(sn.rss.total / MiB).toFixed(1)]); }
    rec.states.unloaded = s.window(tU + 10000, Date.now());
    rec.resourcesUnloaded = await driver.resources(page).catch((e) => ({ error: e.message }));
    if (cfg.infra) rec.extra.infraUnloaded = await memoryInfra(b.cdp).catch((e) => ({ error: e.message }));
  } catch (e) {
    rec.error = String(e?.stack ?? e).slice(0, 2000);
    log('ERROR', rec.error);
  } finally {
    clearTimeout(watchdog);
    await s.stop();
    await b.close().catch(() => {});
    await server.stop();
  }
  summarize(rec);
  await appendFile(HERE + 'results.jsonl', JSON.stringify(rec) + '\n');
  return rec;
}

export function summarize(rec) {
  const st = rec.states, base = st.blank, open = st.open;
  if (!base) return;
  const d = (w, k) => (w ? Math.round((w[k] - base[k === 'fpPeak' ? 'fpMean' : k === 'rssPeak' ? 'rssMean' : k]) ) : null);
  const g = rec.gens ?? [];
  const after = g.map((x) => x.fpAfter);
  rec.summary = {
    blankFp: base.fpMean, blankRss: base.rssMean,
    openFp: d(open, 'fpMean'), installedFp: d(st.installed, 'fpMean'),
    idleFp: d(st.idle, 'fpMean'), postIdleFp: d(st.postIdle, 'fpMean'), loadedIdleFp: Math.max(d(st.idle, 'fpMean') ?? 0, d(st.postIdle, 'fpMean') ?? 0),
    postIdleCpuPctCore: st.postIdle ? +(st.postIdle.cpuCores * 100).toFixed(2) : null, idleRss: d(st.idle, 'rssMean'), idleCpuPctCore: st.idle ? +(st.idle.cpuCores * 100).toFixed(2) : null,
    idlePowerW: st.idle?.powerW?.all ?? null,
    loadPeakFp: d(st.load, 'fpPeak'), gen1PeakFp: d(st.gen1, 'fpPeak'), gen1MeanFp: d(st.gen1, 'fpMean'), gen1PeakRss: d(st.gen1, 'rssPeak'),
    gensPeakFp: d(st.gens, 'fpPeak'), gensMeanFp: d(st.gens, 'fpMean'), gensPeakRss: d(st.gens, 'rssPeak'),
    workPeakFp: Math.max(d(st.gen1, 'fpPeak') ?? 0, d(st.gens, 'fpPeak') ?? 0), workPeakRss: Math.max(d(st.gen1, 'rssPeak') ?? 0, d(st.gens, 'rssPeak') ?? 0),
    growthPct: after.length >= 3 ? +((after.at(-1) - after[1]) / (after[1] - base.fpMean) * 100).toFixed(2) : null,
    unloadedFp: d(st.unloaded, 'fpMean'), unloadedVsOpen: st.unloaded && open ? Math.round(st.unloaded.fpMean - open.fpMean) : null,
    unloadWithin50At: (() => { if (!open || !rec.unloadTimeline) return null; const hit = rec.unloadTimeline.find(([, fp]) => fp - open.fpMean <= 50); return hit ? hit[0] : null; })(),
    gen1Ms: rec.gen1 ? Math.round(rec.gen1.wallMs) : null, gen1AudioS: rec.gen1 ? +(rec.gen1.audioMs / 1000).toFixed(2) : null,
    gensMedianMs: g.length ? Math.round([...g.map((x) => x.wallMs)].sort((a, b) => a - b)[g.length >> 1]) : null,
    gpuBytesMiB: rec.gen1?.gpuBytes != null ? Math.round(rec.gen1.gpuBytes / MiB) : rec.resourcesLoaded?.memory ? Math.round(rec.resourcesLoaded.memory.gpuBytes / MiB) : null,
    ...energy(rec),
    storageMiB: rec.resourcesLoaded?.storage?.usage != null ? Math.round(rec.resourcesLoaded.storage.usage / MiB) : null,
    reloadMs: rec.gen1?.reloadMs ?? null, gensReloadMs: g.length ? Math.max(...g.map((x) => x.reloadMs ?? 0)) : null,
    pcm: rec.gen1?.pcmSha256 ?? rec.gen1?.wavSha256 ?? null, loadMs: rec.loadInfo?.loadMs ?? null, engine: rec.loadInfo?.engine ?? rec.cfg.engine, error: rec.error ? rec.error.slice(0, 120) : undefined,
  };
}

/** Whole-system energy (macmon) above the quietest page state, per generated audio-second; idle power above the same. */
function energy(rec) {
  const st = rec.states, ref = Math.min(...['blank', 'open', 'installed'].map((k) => st[k]?.powerW?.all ?? Infinity));
  if (!Number.isFinite(ref)) return {};
  const audioS = (rec.gens ?? []).reduce((a, x) => a + x.audioMs / 1000, 0);
  const w = st.gens;
  return { refPowerW: +ref.toFixed(3), idlePowerAboveW: st.idle?.powerW ? +(st.idle.powerW.all - ref).toFixed(3) : null,
    jPerAudioS: w?.powerW && audioS ? +(((w.powerW.all - ref) * w.seconds) / audioS).toFixed(4) : null,
    cpuCoreSPerAudioS: w && audioS ? +((w.cpuCores * w.seconds) / audioS).toFixed(4) : null };
}

export function table(rows) {
  const cols = ['label', 'engine', 'gpu', 'openFp', 'idleFp', 'postIdleFp', 'idleRss', 'workPeakFp', 'workPeakRss', 'gensMeanFp', 'gpuBytesMiB', 'idleCpuPctCore', 'jPerAudioS', 'storageMiB', 'reloadMs', 'growthPct', 'unloadedVsOpen', 'unloadWithin50At', 'gen1Ms', 'gensMedianMs', 'gen1AudioS'];
  const lines = [cols.join('\t')];
  for (const r of rows) lines.push(cols.map((c) => c === 'label' ? r.label : c === 'gpu' ? (r.cfg.gpu ? 'on' : 'off') : r.summary?.[c] ?? '').join('\t'));
  return lines.join('\n');
}

if (import.meta.main) {
  buildSampler();
  const rows = [];
  // server, browser and sampler are owned (tools/lib/owned.mjs): a failed start or a signal stops them too
  try { for (let i = 0; i < +(args.repeat ?? 1); i++) rows.push(await runOnce(i)); } finally { await cleanup(); }
  console.log(table(rows));
  process.exit(0);
}
