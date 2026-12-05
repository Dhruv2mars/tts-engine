// Process-tree footprint sampler (lib/tree.c) + whole-system power (macmon). Windows are queried after the fact.
import { execFileSync, spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { loadavg } from 'node:os';
import { HERE, stopChild } from './browser.mjs';
import { own } from '../../../tools/lib/owned.mjs';

const BIN = HERE + '.bin/tree';
const MiB = 2 ** 20;
/** Kinds left out of the totals (kept in perKind): Helium's own component-extension renderer, which wanders by itself
 *  and which a page cannot cause, and the tracing utility that CDP memory dumps start. */
export const EXCLUDE = new Set(['renderer:extension', 'utility:tracing']);
export function buildSampler() {
  execFileSync('mkdir', ['-p', HERE + '.bin']);
  execFileSync('clang', ['-O2', '-Wall', HERE + 'lib/tree.c', '-o', BIN]);
}

function lines(proc, onLine) {
  const rl = createInterface({ input: proc.stdout });
  rl.on('line', onLine);
}

/** Classify a Chromium child by its command line. */
const cmdCache = new Map();
function classify(pid, root) {
  if (pid === root) return 'browser';
  if (cmdCache.has(pid)) return cmdCache.get(pid);
  let cmd = '';
  try { cmd = execFileSync('ps', ['-ww', '-o', 'command=', '-p', String(pid)], { encoding: 'utf8' }); } catch { return 'gone'; }
  const type = cmd.match(/--type=([\w-]+)/)?.[1] ?? 'other';
  let k = type === 'gpu-process' ? 'gpu' : type;
  if (type === 'utility') k = 'utility:' + (cmd.match(/--utility-sub-type=([\w.]+)/)?.[1] ?? '?').split('.')[0];
  if (type === 'renderer' && cmd.includes('--extension-process')) k = 'renderer:extension';
  cmdCache.set(pid, k);
  return k;
}

export async function startSampler(rootPid, { intervalMs = 100, power = true } = {}) {
  const samples = []; // { ms, procs: [{pid, kind, cpu, rss, fp, fpMax, energy}], host }
  const tree = spawn(BIN, [String(rootPid), String(intervalMs)], { stdio: ['ignore', 'pipe', 'pipe'] });
  const stoppers = [own(tree.pid, () => stopChild(tree))];
  const stop = () => Promise.all(stoppers.map((s) => s()));
  lines(tree, (l) => {
    const [ms, rows, host] = JSON.parse(l);
    samples.push({ ms, host, procs: rows.map(([pid, ppid, born, cpu, rss, fp, fpInt, fpLife, energy]) => ({ pid, key: pid + ':' + born, kind: classify(pid, rootPid), cpu, rss, fp, fpInt, fpLife, energy })) });
  });
  const pw = [];
  let macmon = null;
  if (power) {
    macmon = spawn('macmon', ['pipe', '--interval', '200'], { stdio: ['ignore', 'pipe', 'pipe'] });
    stoppers.push(own(macmon.pid, () => stopChild(macmon)));
    lines(macmon, (l) => { try { const r = JSON.parse(l); pw.push({ ms: Date.parse(r.timestamp), cpu: r.cpu_power, gpu: r.gpu_power, all: r.all_power, sys: r.sys_power }); } catch {} });
  }
  for (let i = 0; i < 50 && !samples.length; i++) await new Promise((r) => setTimeout(r, 100));
  if (!samples.length) { await stop(); throw new Error('no tree samples'); }

  const sumBy = (procs, f) => { const by = {}; let total = 0; for (const p of procs) { const v = f(p); by[p.kind] = (by[p.kind] ?? 0) + v; if (!EXCLUDE.has(p.kind)) total += v; } return { total, by }; };
  const resetWorks = () => samples.some((s) => s.procs.some((p) => p.fpInt < p.fpLife));

  return {
    samples,
    now: () => samples[samples.length - 1],
    snapshot() { const s = samples[samples.length - 1]; return { ms: s.ms, fp: sumBy(s.procs, (p) => p.fp), rss: sumBy(s.procs, (p) => p.rss) }; },
    /** Stats over [t0, t1]: mean/peak tree footprint and RSS (total and per kind), CPU cores, power. */
    window(t0, t1) {
      const w = samples.filter((s) => s.ms >= t0 && s.ms <= t1);
      if (w.length < 2) return null;
      const exact = resetWorks();
      const fpT = w.map((s) => sumBy(s.procs, (p) => p.fp)), rssT = w.map((s) => sumBy(s.procs, (p) => p.rss));
      const peakFpT = w.map((s) => sumBy(s.procs, (p) => (exact ? Math.max(p.fp, p.fpInt) : p.fp)));
      const kinds = [...new Set(w.flatMap((s) => s.procs.map((p) => p.kind)))];
      const mean = (arr, k) => arr.reduce((a, x) => a + (k ? x.by[k] ?? 0 : x.total), 0) / arr.length;
      const max = (arr, k) => Math.max(...arr.map((x) => (k ? x.by[k] ?? 0 : x.total)));
      // CPU: per process (pid:born) delta across the window
      const first = new Map(), last = new Map();
      for (const s of w) for (const p of s.procs) { if (!first.has(p.key)) first.set(p.key, { ...p, ms: s.ms }); last.set(p.key, { ...p, ms: s.ms }); }
      const dur = (w[w.length - 1].ms - w[0].ms) / 1000;
      const cpuBy = {}; let cpu = 0, energy = 0;
      for (const [k, a] of first) { const b = last.get(k); const c = (b.cpu - a.cpu) / 1e9 / dur; cpuBy[a.kind] = (cpuBy[a.kind] ?? 0) + c; if (EXCLUDE.has(a.kind)) continue; cpu += c; energy += (b.energy - a.energy) / 1e9; }
      const hostCores = w[0].host != null ? (w[w.length - 1].host - w[0].host) / dur : null;
      const p = pw.filter((x) => x.ms >= t0 && x.ms <= t1);
      const pm = (k) => (p.length ? p.reduce((a, x) => a + (x[k] ?? 0), 0) / p.length : null);
      const r = (x) => Math.round(x / MiB * 10) / 10;
      const perKind = Object.fromEntries(kinds.map((k) => [k, { fpMean: r(mean(fpT, k)), fpPeak: r(max(peakFpT, k)), rssMean: r(mean(rssT, k)), rssPeak: r(max(rssT, k)), cpuCores: +(cpuBy[k] ?? 0).toFixed(4) }]));
      return { t0, t1, seconds: +dur.toFixed(2), n: w.length, exactPeaks: exact,
        fpMean: r(mean(fpT)), fpPeak: r(max(peakFpT)), fpEnd: r(fpT[fpT.length - 1].total), rssMean: r(mean(rssT)), rssPeak: r(max(rssT)), rssEnd: r(rssT[rssT.length - 1].total),
        cpuCores: +cpu.toFixed(4), processJ: +energy.toFixed(3), hostCores: hostCores === null ? null : +hostCores.toFixed(3),
        powerW: p.length ? { all: +pm('all').toFixed(3), cpu: +pm('cpu').toFixed(3), gpu: +pm('gpu').toFixed(3), sys: +pm('sys').toFixed(3), n: p.length } : null,
        load1: +loadavg()[0].toFixed(2), perKind };
    },
    stop,
  };
}
