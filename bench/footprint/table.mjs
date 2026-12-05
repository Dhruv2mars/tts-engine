#!/usr/bin/env bun
// Before/after footprint table (markdown) from results.jsonl: mean over runs of each label, MiB above about:blank in the
// same headless Helium session, whole browser process tree (unified memory: GPU buffers included).
//   bun table.mjs            prints the table used in docs/footprint.md
import { readFileSync } from 'node:fs';
const rows = readFileSync(new URL('./results.jsonl', import.meta.url), 'utf8').trim().split('\n').map((l) => JSON.parse(l)).filter((r) => r.summary && !r.error);
const mean = (label, k) => { const v = rows.filter((r) => r.label === label).map((r) => r.summary[k]).filter((x) => typeof x === 'number'); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
const runs = (label) => rows.filter((r) => r.label === label).length;
export const LINES = [
  // [model, tier, page, label]
  ['Indus Pocket', 'gpu', 'prototype app (baseline)', 'base-proto-gpu'],
  ['Indus Pocket', 'gpu', 'lab page, engines as copied (baseline)', 'base-lab-gpu'],
  ['Indus Pocket', 'gpu', 'lab page, after, kept resident', 'after-lab-gpu-resident'],
  ['Indus Pocket', 'gpu', 'lab page, after, released 5 s after a request', 'after-lab-gpu-release'],
  ['Indus Pocket', 'wasm', 'prototype app (baseline)', 'base-proto-wasm'],
  ['Indus Pocket', 'wasm', 'lab page, engines as copied (baseline)', 'base-lab-wasm'],
  ['Indus Pocket', 'wasm', 'lab page, after, kept resident', 'after-lab-wasm-resident'],
  ['Indus Pocket', 'wasm', 'lab page, after, released 5 s after a request', 'after-lab-wasm-release'],
  ['Kokoro 82M', 'wasm (stock ORT)', 'prototype app (baseline)', 'base-proto-kokoro'],
  ['Supertonic 3', 'wasm (stock ORT)', 'prototype app (baseline, English script)', 'base-proto-supertonic'],
];
const f = (x, d = 0) => (x === null || x === undefined ? 'n/a' : x.toFixed(d));
export function table(lines = LINES) {
  const head = '| model | tier | page | runs | loaded-idle MiB | peak working MiB | GPU buffers MiB | idle CPU % core | J / audio-s | after unload MiB (vs open) | warm 30 s time s | first-call extra ms |';
  const out = [head, '|' + '---|'.repeat(12)];
  for (const [m, t, p, l] of lines) {
    if (!runs(l)) continue;
    const audio = mean(l, 'gen1AudioS');
    const per30 = (ms) => (ms === null || !audio ? null : (ms / 1000) * (30 / audio));
    out.push('| ' + [m, t, p, runs(l), f(mean(l, 'loadedIdleFp')), f(mean(l, 'workPeakFp')), f(mean(l, 'gpuBytesMiB')), f(mean(l, 'postIdleCpuPctCore'), 2),
      f(mean(l, 'jPerAudioS'), 3), f(mean(l, 'unloadedVsOpen')), f(per30(mean(l, 'gensMedianMs')), 2), f(mean(l, 'reloadMs'))].join(' | ') + ' |');
  }
  return out.join('\n');
}
/** Product rows (bench/footprint/product.sh): [model, tier, mode, page, label, prototype baseline label]. */
export const PRODUCT = [];
for (const [m, t, name, base] of [['indus', 'gpu', 'Indus Pocket', 'base-proto-gpu'], ['indus', 'wasm', 'Indus Pocket', 'base-proto-wasm'], ['kokoro', 'stock', 'Kokoro 82M', 'base-proto-kokoro'], ['supertonic', 'stock', 'Supertonic 3', 'base-proto-supertonic']]) {
  PRODUCT.push([name, t, 'prototype app (baseline)', base, base]);
  for (const mode of ['js', 'ui']) PRODUCT.push([name, t, 'product at task start, ' + mode, 'product-before-' + m + '-' + t + '-' + mode, base]);
  PRODUCT.push([name, t, 'product, js, kept resident (releaseAfterMs 0)', 'product-' + m + '-' + t + '-js-resident', base]);
  for (const mode of ['js', 'url', 'ui']) PRODUCT.push([name, t, 'product, ' + mode + ', released 5 s after a request', 'product-' + m + '-' + t + '-' + mode, base]);
}
const MODE = { js: '`/?ui=0` + JS tools', url: 'URL mode', ui: 'UI mounted (`/`)' };
export function productTable() {
  const out = [table(PRODUCT.map(([m, t, p, l]) => [m, t, p.replace(/\b(js|url|ui)\b/, (x) => MODE[x]), l]))];
  out.push('', '| model | tier | mode | loaded-idle: baseline / product (ratio) | peak working (ratio) | idle CPU % core | J / audio-s (ratio) | first-call extra ms |', '|' + '---|'.repeat(8));
  for (const [name, t, p, l, base] of PRODUCT) {
    if (!l.startsWith('product-') || l.startsWith('product-before') || l.endsWith('resident') || !runs(l) || !runs(base)) continue;
    const r = (k, d = 0) => { const a = mean(base, k), b = mean(l, k); return f(a, d) + ' / ' + f(b, d) + (a && b > 0 ? ' (' + (a / b).toFixed(a / b >= 10 ? 0 : 1) + 'x)' : ''); };
    out.push('| ' + [name, t, MODE[l.split('-').pop()], r('loadedIdleFp'), r('workPeakFp'), f(mean(l, 'postIdleCpuPctCore'), 2), r('jPerAudioS', 3), f(mean(l, 'reloadMs'))].join(' | ') + ' |');
  }
  return out.join('\n');
}
if (import.meta.main) console.log(process.argv.includes('--product') ? productTable() : table());
