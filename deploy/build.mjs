#!/usr/bin/env bun
// Assembles dist/ for the Cloudflare Worker (wrangler.jsonc: assets.directory = ./dist) and checks it against the platform.
//   bun deploy/build.mjs               the real app: public/ + the artifacts/ shards that public/registry.json lists
//   bun deploy/build.mjs --validation  a small probe page + one real shard, to prove headers, ranges and caching
// Fails if a file is over the Workers static-asset limit, a registry size or sha256 does not match the file, a model has
// no licence decision in public/licenses.json, or a listed runtime file is missing. Models whose licence entry says
// redistributed: false are left out of dist/ (files and registry entry).
// Also writes dist/_headers (from deploy/config.json) and worker/shards.gen.json (path -> {sha256, bytes}, for the Worker).
import { createHash } from 'node:crypto';
import { cp, mkdir, readdir, readFile, rm, stat, writeFile, copyFile } from 'node:fs/promises';
import { dirname, join, relative, resolve } from 'node:path';

const ROOT = resolve(import.meta.dir, '..');
const DIST = join(ROOT, 'dist'), PUB = join(ROOT, 'public'), ART = join(ROOT, 'artifacts');
const NOTICES = join(ROOT, 'deploy/notices');
const validation = process.argv.includes('--validation');

// Workers static assets, Free plan (https://developers.cloudflare.com/workers/platform/limits/#static-assets)
const MAX_FILE = 25 * 1024 * 1024;
const MAX_FILES = 20_000;
const MAX_SHARD = 24 * 1024 * 1024; // the project's own shard size (tools/models.config.mjs)

const sha = (b) => createHash('sha256').update(b).digest('hex');
const exists = (p) => stat(p).then(() => true, () => false);
const readJson = async (p) => JSON.parse(await readFile(p, 'utf8'));
const errors = [];
const fail = (msg) => errors.push(msg);

async function walk(dir, base = dir) {
  const out = [];
  for (const e of await readdir(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) out.push(...await walk(p, base));
    else out.push({ rel: relative(base, p), abs: p, bytes: (await stat(p)).size });
  }
  return out;
}

const config = await readJson(join(ROOT, 'deploy/config.json'));
const licenses = await readJson(join(PUB, 'licenses.json'));
const decision = new Map(licenses.models.map((m) => [m.id, m]));

await rm(DIST, { recursive: true, force: true });
await mkdir(DIST, { recursive: true });

let registry;
if (validation) {
  // Probe page + one CC BY 4.0 shard (audit: deploy/LICENSES.md).
  await cp(join(ROOT, 'deploy/validation'), DIST, { recursive: true });
  await copyFile(join(PUB, 'licenses.json'), join(DIST, 'licenses.json'));
  const src = resolve(ROOT, '../models/inaya/text_conditioner.onnx');
  const buf = await readFile(src);
  if (buf.length > MAX_SHARD) throw new Error('validation shard too large');
  const base = 'models/indus-pocket/wasm/';
  await mkdir(join(DIST, base), { recursive: true });
  await writeFile(join(DIST, base, 'text_conditioner.onnx.000'), buf);
  registry = { version: 1, generatedBy: 'deploy/build.mjs --validation', validation: true, shardBytes: MAX_SHARD, models: [{
    id: 'indus-pocket', name: 'Indus Pocket TTS (validation shard only)', license: decision.get('indus-pocket').license,
    tiers: [{ tier: 'wasm', base, runtime: [], files: [{ path: 'text_conditioner.onnx', bytes: buf.length, sha256: sha(buf),
      shards: [{ name: 'text_conditioner.onnx.000', bytes: buf.length, sha256: sha(buf) }] }] }] }] };
} else {
  for (const need of ['index.html', 'registry.json', 'licenses.json']) if (!(await exists(join(PUB, need)))) throw new Error('public/' + need + ' is missing');
  if (!(await exists(ART))) throw new Error('artifacts/ is missing: run bun tools/pack.mjs first');
  await cp(PUB, DIST, { recursive: true, filter: (s) => !relative(PUB, s).split('/').some((part) => part.startsWith('.')) });
  await rm(join(DIST, '_headers'), { force: true });
  registry = await readJson(join(PUB, 'registry.json'));
  const kept = [], withheld = [];
  for (const m of registry.models) {
    const d = decision.get(m.id);
    if (!d) { fail(`model ${m.id} has no licence decision in public/licenses.json`); continue; }
    if (!d.redistributed) { withheld.push({ id: m.id, name: m.name, license: d.license?.spdx, reason: d.reason }); continue; }
    kept.push(m);
    for (const t of m.tiers) {
      for (const f of t.files) for (const s of f.shards) {
        const from = join(ART, m.id, t.tier, s.name), to = join(DIST, t.base, s.name);
        if (!to.startsWith(join(DIST, 'models') + '/')) { fail('shard outside /models/: ' + t.base + s.name); continue; }
        if (!(await exists(from))) { fail('missing artifact ' + relative(ROOT, from)); continue; }
        await mkdir(dirname(to), { recursive: true });
        await copyFile(from, to);
      }
    }
  }
  registry = { ...registry, models: kept, ...(withheld.length ? { withheld } : {}) };
}
await writeFile(join(DIST, 'registry.json'), JSON.stringify(registry, null, 1) + '\n');

// Licence notices next to the files they cover.
for (const id of [...decision.keys(), 'espeak-ng']) {
  if (await exists(join(NOTICES, id))) await cp(join(NOTICES, id), join(DIST, 'licenses', id), { recursive: true });
}
if (await exists(join(DIST, 'vendor/espeak'))) {
  if (!(await exists(join(DIST, 'vendor/espeak/COPYING')))) fail('vendor/espeak is served without its GPL licence text (COPYING)');
  if (!licenses.thirdParty?.some((t) => t.id === 'espeak-ng')) fail('vendor/espeak is served but licenses.json has no espeak-ng entry');
}

// Registry <-> files, byte for byte.
const shardShas = {};
let shardCount = 0, shardBytes = 0;
for (const m of registry.models) for (const t of m.tiers) {
  for (const r of t.runtime ?? []) if (!(await exists(join(DIST, r)))) fail(`${m.id}/${t.tier}: runtime file ${r} missing`);
  for (const f of t.files) {
    const whole = createHash('sha256');
    let total = 0;
    for (const s of f.shards) {
      const p = join(DIST, t.base, s.name);
      if (!(await exists(p))) continue; // already reported
      const buf = await readFile(p);
      whole.update(buf);
      total += buf.length;
      if (buf.length !== s.bytes) fail(`${t.base}${s.name}: ${buf.length} bytes, registry says ${s.bytes}`);
      if (buf.length > MAX_SHARD) fail(`${t.base}${s.name}: ${buf.length} bytes is over the 24 MiB shard size`);
      const h = sha(buf);
      if (h !== s.sha256) fail(`${t.base}${s.name}: sha256 ${h} does not match the registry (${s.sha256})`);
      shardShas['/' + t.base + s.name] = { sha256: s.sha256, bytes: s.bytes };
      shardCount++; shardBytes += buf.length;
    }
    if (f.sha256 && total === f.bytes && whole.digest('hex') !== f.sha256) fail(`${t.base}${f.path}: reassembled sha256 does not match`);
  }
}

// Platform limits over everything that will be uploaded.
const files = (await walk(DIST)).filter((f) => !['_headers', '_redirects', '.assetsignore'].includes(f.rel));
for (const f of files) if (f.bytes > MAX_FILE) fail(`${f.rel}: ${f.bytes} bytes is over the 25 MiB Workers asset limit`);
if (files.length > MAX_FILES) fail(`${files.length} files is over the ${MAX_FILES}-file Workers asset limit`);

await writeFile(join(ROOT, 'worker/shards.gen.json'), JSON.stringify(shardShas, null, 1) + '\n');
await writeFile(join(DIST, '_headers'), headers(config));

const total = files.reduce((a, f) => a + f.bytes, 0);
const summary = { mode: validation ? 'validation' : 'app', files: files.length, totalBytes: total, totalMiB: +(total / 2 ** 20).toFixed(1),
  shards: shardCount, shardMiB: +(shardBytes / 2 ** 20).toFixed(1), largestFile: files.reduce((a, f) => (f.bytes > a.bytes ? f : a), { bytes: 0 }),
  models: registry.models.map((m) => m.id), withheld: (registry.withheld ?? []).map((m) => m.id),
  originTrialToken: config.webmcpOriginTrialToken || process.env.WEBMCP_OT_TOKEN ? 'set' : 'not set' };
summary.largestFile = { path: summary.largestFile.rel, bytes: summary.largestFile.bytes };
console.log(JSON.stringify(summary, null, 1));
if (errors.length) { console.error('\nBUILD FAILED:\n- ' + errors.join('\n- ')); process.exit(1); }

function headers(cfg) {
  const token = (process.env.WEBMCP_OT_TOKEN || cfg.webmcpOriginTrialToken || '').trim();
  if (/\s/.test(token)) throw new Error('origin-trial token must be a single line');
  return `# Generated by deploy/build.mjs. Applies to responses from the asset layer; worker/index.js sets its own for /models/*.
/*
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
  Cross-Origin-Resource-Policy: same-origin
  X-Content-Type-Options: nosniff
  Referrer-Policy: strict-origin-when-cross-origin
  Permissions-Policy: camera=(), geolocation=(), microphone=()
  Cache-Control: no-cache
${token ? '  Origin-Trial: ' + token + '\n' : ''}
/*.wasm
  ! Content-Type
  Content-Type: application/wasm

/*.json
  ! Content-Type
  Content-Type: application/json; charset=utf-8

/*.txt
  ! Content-Type
  Content-Type: text/plain; charset=utf-8

/*.md
  ! Content-Type
  Content-Type: text/markdown; charset=utf-8

/*.bin
  ! Content-Type
  Content-Type: application/octet-stream

/*.data
  ! Content-Type
  Content-Type: application/octet-stream

/registry.json
  ! Cross-Origin-Resource-Policy
  Cross-Origin-Resource-Policy: cross-origin
  Access-Control-Allow-Origin: *

/licenses.json
  ! Cross-Origin-Resource-Policy
  Cross-Origin-Resource-Policy: cross-origin
  Access-Control-Allow-Origin: *

/llms.txt
  ! Cross-Origin-Resource-Policy
  Cross-Origin-Resource-Policy: cross-origin
  Access-Control-Allow-Origin: *

/models/*
  ! Cache-Control
  Cache-Control: public, max-age=0, must-revalidate
  ! Content-Type
  Content-Type: application/octet-stream
`;
}
