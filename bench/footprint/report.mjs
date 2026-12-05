#!/usr/bin/env bun
// Summarises results.jsonl by label: mean of each metric over reps and the spread between reps (max-min over mean).
//   bun report.mjs [label-prefix ...]
import { readFileSync } from 'node:fs';
const rows = readFileSync(new URL('./results.jsonl', import.meta.url), 'utf8').trim().split('\n').map((l) => JSON.parse(l)).filter((r) => r.summary && !r.error);
const want = process.argv.slice(2);
const by = new Map();
for (const r of rows) if (!want.length || want.some((p) => r.label.startsWith(p))) (by.get(r.label) ?? by.set(r.label, []).get(r.label)).push(r);
const K = ['openFp', 'idleFp', 'postIdleFp', 'loadedIdleFp', 'gen1PeakFp', 'gensPeakFp', 'workPeakFp', 'gensMeanFp', 'gpuBytesMiB', 'idleCpuPctCore', 'postIdleCpuPctCore',
  'jPerAudioS', 'cpuCoreSPerAudioS', 'unloadedVsOpen', 'unloadWithin50At', 'growthPct', 'gen1Ms', 'gensMedianMs', 'reloadMs', 'storageMiB', 'loadMs'];
const out = {};
for (const [label, rs] of by) {
  const o = { n: rs.length };
  for (const k of K) {
    const v = rs.map((r) => r.summary[k]).filter((x) => typeof x === 'number');
    if (!v.length) continue;
    const m = v.reduce((a, b) => a + b, 0) / v.length;
    o[k] = +m.toFixed(k.includes('Pct') || k.includes('PerAudio') ? 4 : 1);
    if (v.length > 1 && Math.abs(m) > 1e-9) o[k + 'Spread'] = +(((Math.max(...v) - Math.min(...v)) / Math.abs(m)) * 100).toFixed(1);
  }
  o.pcm = [...new Set(rs.map((r) => r.summary.pcm?.slice(0, 12)))].join(',');
  o.perKindIdle = Object.fromEntries(Object.entries(rs[0].states.postIdle?.perKind ?? {}).filter(([k]) => !k.startsWith('renderer:ext') && k !== 'utility:tracing')
    .map(([k, v]) => [k, +(v.fpMean - (rs[0].states.blank.perKind[k]?.fpMean ?? 0)).toFixed(1)]));
  o.perKindWork = Object.fromEntries(Object.entries(rs[0].states.gen1?.perKind ?? {}).filter(([k]) => !k.startsWith('renderer:ext') && k !== 'utility:tracing')
    .map(([k, v]) => [k, +(v.fpPeak - (rs[0].states.blank.perKind[k]?.fpMean ?? 0)).toFixed(1)]));
  out[label] = o;
}
console.log(JSON.stringify(out, null, 1));
