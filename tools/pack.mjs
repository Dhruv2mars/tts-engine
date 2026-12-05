#!/usr/bin/env bun
// Builds the accelerated packs and the recipe index.
//  1. artifacts/packs/<pack-id>/<sha256>: content-addressed shards (<= 24 MiB) of the DERIVED files a recipe's gpu/wasm
//     tiers run (re-exported graphs, packed int8 weights). Original Hugging Face files are never packed: the browser gets
//     those from Hugging Face. pack-id = <name>-<12 hex of the sha256 over its shard list>, so a pack never changes.
//  2. the "packs" section of each public/recipes/<name>.json (file -> shards with sha256).
//  3. public/recipes/index.json: recipe list, pack base URL, runtime file groups, and each adapter's static module graph
//     (what the host caches for offline use).
// Deletes artifact directories no recipe uses, so the deploy never publishes stale packs.
// Usage: bun tools/pack.mjs [--models=<dir with inaya-gpu/ and inaya-v2/>] [--check] [--offline]
//   --models (or env PACK_MODELS): where the derived pack sources live (the research prototype's models/ output). Without
//   it, packs are not rebuilt: the recipes' existing "packs" sections are kept and their shards checked on disk.
//   --check: verify only, write nothing. --offline: skip the Hub lock refresh.
import { createHash } from 'node:crypto';
import { mkdir, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises';
import { dirname, join, relative, resolve } from 'node:path';
import { repoInfo, licenseOf, hubFile } from '../public/host/hf.js';

export const SHARD_BYTES = 24 * 1024 * 1024;
const ROOT = resolve(import.meta.dir, '..');
const args = Object.fromEntries(process.argv.slice(2).map((a) => { const [k, ...v] = a.replace(/^--/, '').split('='); return [k, v.length ? v.join('=') : true]; }));
const SRC = args.models ?? process.env.PACK_MODELS ? resolve(args.models ?? process.env.PACK_MODELS) : null;
const PUB = join(ROOT, 'public'), ART = join(ROOT, 'artifacts'), PACKS = join(ART, 'packs');
const check = !!args.check;
const sha = (b) => createHash('sha256').update(b).digest('hex');

/** Where the pack base URL lives (the one place to change it, e.g. to a Hugging Face repo's resolve URL). Relative to
 *  recipes/index.json. */
const PACK_BASE = '../packs/';

/** Pack sources: [path in the pack, file under --models]. */
const PACKS_SRC = {
  'indus-pocket-gpu': { basedOn: 'sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8@c97aa3318cda8c1578cd4c38e96ac75d3c57094d',
    how: 'WebGPU weight pack: loop + Mimi weights repacked as int8/fp32 tensors for the WGSL kernels, and the text embedding LUT (prototype tools, models/inaya-gpu).',
    files: ['loop.json', 'loop.bin', 'text-lut.bin', 'mimi.json', 'mimi.bin'].map((f) => [f, 'inaya-gpu/' + f]) },
  'indus-pocket-wasm': { basedOn: 'sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8@c97aa3318cda8c1578cd4c38e96ac75d3c57094d',
    how: 'Batched re-export of the four graphs (lanes, cached KV, int8 weight-only main graph) for the WASM-threads engine (models/inaya-v2).',
    files: ['text_conditioner.onnx', 'flow_main_weight_int8.onnx', 'flow_one_step.onnx', 'mimi_decoder.onnx'].map((f) => [f, 'inaya-v2/' + f]) },
};

/** Runtime file groups a recipe tier names (served by this app, vendored by tools/vendor.mjs). */
const RUNTIME = {
  ort: ['vendor/ort/ort.wasm.min.mjs', 'vendor/ort/ort-wasm-simd-threaded.mjs', 'vendor/ort/ort-wasm-simd-threaded.wasm'],
  espeak: ['vendor/espeak/espeakng.worker.js', 'vendor/espeak/espeakng.worker.wasm', 'vendor/espeak/espeakng.worker.data'],
  transformers: ['vendor/transformers/transformers.min.js', 'vendor/transformers/ort-wasm-simd-threaded.mjs', 'vendor/transformers/ort-wasm-simd-threaded.wasm'],
};
const GENERIC_ADAPTER = 'engine/generic/transformers.js';

/** Static module graph from an entry: import/export ... from '...', import('...') with a literal, new URL('...', import.meta.url). */
async function moduleGraph(entry) {
  const seen = new Set(), queue = [entry];
  while (queue.length) {
    const rel = queue.shift();
    if (seen.has(rel)) continue;
    seen.add(rel);
    const src = await readFile(join(PUB, rel), 'utf8');
    for (const m of src.matchAll(/(?:from\s*|import\s*\(\s*|new URL\(\s*)['"](\.{1,2}\/[^'"]+)['"]/g)) {
      if (/\.(m?js|wasm|json)$/.test(m[1])) queue.push(relative(PUB, resolve(dirname(join(PUB, rel)), m[1])));
    }
  }
  return [...seen].sort();
}

// ---- packs
const packs = {};
const keepDirs = new Set();
if (!SRC) {
  // No sources: keep the packs the recipes already describe; their shards must be on disk to be published.
  for (const f of (await readdir(join(PUB, 'recipes'))).filter((f) => f.endsWith('.json') && f !== 'index.json')) {
    for (const [name, p] of Object.entries(JSON.parse(await readFile(join(PUB, 'recipes', f), 'utf8')).packs ?? {})) {
      packs[name] = p; keepDirs.add(p.id);
      const missing = p.files.flatMap((x) => x.shards).length - (await Promise.all(p.files.flatMap((x) => x.shards).map((s) => stat(join(PACKS, p.id, s.sha256)).then((st) => st.size === s.bytes, () => false)))).filter(Boolean).length;
      if (missing && check) throw new Error(`pack ${p.id}: ${missing} shards missing; rebuild with --models=<dir>`);
      console.log(`pack ${p.id}: kept from recipe${missing ? ` (${missing} shards NOT on disk: rebuild with --models=<dir>)` : ''}`);
    }
  }
}
for (const [name, spec] of SRC ? Object.entries(PACKS_SRC) : []) {
  const files = [];
  for (const [path, src] of spec.files) {
    const buf = await readFile(join(SRC, src));
    const f = { path, bytes: buf.length, sha256: sha(buf), shards: [] };
    for (let off = 0; off < buf.length || off === 0; off += SHARD_BYTES) {
      const part = buf.subarray(off, Math.min(buf.length, off + SHARD_BYTES));
      f.shards.push({ sha256: sha(part), bytes: part.length, data: part });
      if (!part.length) break;
    }
    files.push(f);
  }
  const id = name + '-' + sha(files.flatMap((f) => f.shards.map((s) => s.sha256)).join('\n') + '\n' + files.map((f) => f.path).join('\n')).slice(0, 12);
  const dir = join(PACKS, id);
  keepDirs.add(id);
  for (const f of files) for (const s of f.shards) {
    const to = join(dir, s.sha256);
    const have = await stat(to).then((x) => x.size, () => -1);
    if (check) { if (have !== s.bytes || sha(await readFile(to)) !== s.sha256) throw new Error('missing or stale shard ' + to); }
    else if (have !== s.bytes) { await mkdir(dir, { recursive: true }); await writeFile(to, s.data); }
    delete s.data;
  }
  const bytes = files.reduce((a, f) => a + f.bytes, 0);
  packs[name] = { id, basedOn: spec.basedOn, how: spec.how, bytes, files };
  console.log(`pack ${id}: ${files.length} files, ${files.reduce((a, f) => a + f.shards.length, 0)} shards, ${(bytes / 1e6).toFixed(1)} MB`);
}

// ---- recipes
const recipeNames = (await readdir(join(PUB, 'recipes'))).filter((f) => f.endsWith('.json') && f !== 'index.json').map((f) => f.slice(0, -5)).sort();
// Canonical aliases: repos people name that this app cannot run as published, mapped to the recipe for the same model.
// The host resolves "from" (without a revision) to "to" and reports resolvedFrom / aliasNote.
const ALIASES = [
  { from: 'hexgrad/Kokoro-82M', to: 'onnx-community/Kokoro-82M-v1.0-ONNX',
    note: 'hexgrad/Kokoro-82M is the original release (PyTorch weights, which a browser cannot run); onnx-community/Kokoro-82M-v1.0-ONNX is its ONNX export of the same v1.0 model and voices, run by the Kokoro recipe.' },
];
const index = { index: 1, generatedBy: 'tools/pack.mjs', packBase: PACK_BASE, shardBytes: SHARD_BYTES, recipes: [], aliases: ALIASES, runtime: RUNTIME, modules: {}, sizes: {} };
const adapters = new Set([GENERIC_ADAPTER]);
for (const name of recipeNames) {
  const file = join(PUB, 'recipes', name + '.json');
  const r = JSON.parse(await readFile(file, 'utf8'));
  if (r.recipe !== 1) throw new Error(file + ': unknown recipe format');
  const used = {};
  for (const t of r.tiers) {
    if (t.pack) { if (!packs[t.pack]) throw new Error(name + ': unknown pack ' + t.pack); used[t.pack] = packs[t.pack]; }
    for (const g of t.runtime ?? []) if (!RUNTIME[g]) throw new Error(name + ': unknown runtime group ' + g);
  }
  if (Object.keys(used).length) r.packs = used; else delete r.packs;
  // lock: what the Hub says about the tested revision (sizes, hashes, licence), so the default revision resolves and
  // lists without a Hub call (and offline). An explicit other revision is looked up live by the host.
  if (!args.offline) {
    const info = await repoInfo(r.repo, r.revision);
    if (info.sha !== r.revision) throw new Error(name + ': revision ' + r.revision + ' resolves to ' + info.sha + '; pin a full commit sha');
    const files = {};
    for (const p of [...new Set(r.tiers.flatMap((t) => t.hf))].sort()) { const f = hubFile(info, p); files[p] = f.sha256 ? { bytes: f.bytes, sha256: f.sha256 } : { bytes: f.bytes, gitOid: f.gitOid }; }
    r.lock = { revision: info.sha, author: info.author ?? r.repo.split('/')[0], license: licenseOf(info, r.attribution ?? ''), files };
  } else if (!r.lock) throw new Error(name + ': no lock yet; run once without --offline');
  const json = JSON.stringify(r, null, 1) + '\n';
  if (check) { if ((await readFile(file, 'utf8')) !== json) throw new Error(file + ' is stale: run bun tools/pack.mjs'); }
  else await writeFile(file, json);
  adapters.add(r.adapter);
  index.recipes.push({ name, repo: r.repo, title: r.title, featured: r.featured !== false });
}
for (const a of [...adapters].sort()) {
  const exists = await stat(join(PUB, a)).then(() => true, () => false);
  if (exists) index.modules[a] = [...new Set([...await moduleGraph('engine/host-worker.js'), ...await moduleGraph(a)])].sort();
}
// size limit: nothing this app serves may exceed one shard
for (const p of [...Object.values(RUNTIME).flat(), ...Object.values(index.modules).flat()]) {
  const size = await stat(join(PUB, p)).then((x) => x.size, () => { throw new Error('missing ' + p + ' (run bun run vendor)'); });
  if (size > SHARD_BYTES) throw new Error(p + ' exceeds 24 MiB');
  index.sizes[p] = size;
}
const indexJson = JSON.stringify(index, null, 1) + '\n';
if (check) { // sizes (download estimates) change with every code edit; the rest must match
  const have = JSON.parse(await readFile(join(PUB, 'recipes/index.json'), 'utf8'));
  if (JSON.stringify({ ...have, sizes: 0 }) !== JSON.stringify({ ...index, sizes: 0 })) throw new Error('public/recipes/index.json is stale: run bun tools/pack.mjs');
}
else await writeFile(join(PUB, 'recipes/index.json'), indexJson);

// ---- cleanup: artifact directories no recipe uses
if (!check) {
  for (const d of await readdir(ART).catch(() => [])) if (d !== 'packs') { await rm(join(ART, d), { recursive: true, force: true }); console.log('removed artifacts/' + d); }
  for (const d of await readdir(PACKS).catch(() => [])) if (!keepDirs.has(d)) { await rm(join(PACKS, d), { recursive: true, force: true }); console.log('removed artifacts/packs/' + d); }
}
console.log(check ? 'check ok' : 'recipes and index written');
