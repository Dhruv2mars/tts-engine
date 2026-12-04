#!/usr/bin/env bun
// Builds artifacts/<model>/<tier>/<file>.<NNN> (shards of at most 24 MiB, each with sha256) from $P/models, copies runtime
// files into public/vendor/, computes each adapter's static module graph, and writes public/registry.json.
// Usage: bun tools/pack.mjs [--models=../models] [--node-modules=../app/node_modules] [--check]  (--check: verify, write nothing)
import { createHash } from 'node:crypto';
import { mkdir, readFile, rm, stat, writeFile, copyFile } from 'node:fs/promises';
import { dirname, join, relative, resolve } from 'node:path';
import { MODELS, VENDOR, SHARD_BYTES } from './models.config.mjs';

const ROOT = resolve(import.meta.dir, '..');
const args = Object.fromEntries(process.argv.slice(2).map((a) => { const [k, ...v] = a.replace(/^--/, '').split('='); return [k, v.length ? v.join('=') : true]; }));
const SRC = resolve(ROOT, args.models ?? '../models');
const NM = resolve(ROOT, args['node-modules'] ?? '../app/node_modules');
const PUB = join(ROOT, 'public'), ART = join(ROOT, 'artifacts');
const check = !!args.check;
const sha = (b) => createHash('sha256').update(b).digest('hex');
const exists = (p) => stat(p).then(() => true, () => false);

// ---- runtime files
for (const [src, dest] of VENDOR) {
  const to = join(PUB, dest), from = join(NM, src);
  if (!check) { await mkdir(dirname(to), { recursive: true }); await copyFile(from, to); }
  const size = (await stat(check ? to : from)).size;
  if (size > SHARD_BYTES) throw new Error(dest + ' is ' + size + ' bytes, over the shard limit');
}

// onnxruntime-web ships no LICENSE file in its npm package; record its MIT licence next to the binaries.
if (!check) await writeFile(join(PUB, 'vendor/ort/LICENSE'), `onnxruntime-web ${JSON.parse(await readFile(join(NM, 'onnxruntime-web/package.json'), 'utf8')).version}, unmodified.
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
`);

/** Static module graph from an entry: import/export ... from '...', import('...') with a literal, new URL('...', import.meta.url). */
async function moduleGraph(entry) {
  const seen = new Set(), queue = [entry];
  while (queue.length) {
    const rel = queue.shift();
    if (seen.has(rel)) continue;
    seen.add(rel);
    const src = await readFile(join(PUB, rel), 'utf8');
    const re = /(?:from\s*|import\s*\(\s*|new URL\(\s*)['"](\.{1,2}\/[^'"]+)['"]/g;
    for (const m of src.matchAll(re)) if (/\.(m?js|wasm|json)$/.test(m[1])) queue.push(relative(PUB, resolve(dirname(join(PUB, rel)), m[1])));
  }
  return [...seen].sort();
}

// ---- model artifacts
const registry = { version: 1, generatedBy: 'tools/pack.mjs', shardBytes: SHARD_BYTES, models: [] };
let total = 0;
for (const m of MODELS) {
  const { tiers, adapter, ...meta } = m;
  const out = { ...meta, adapter, tiers: [] };
  for (const [tier, spec] of Object.entries(tiers)) {
    const base = `models/${m.id}/${tier}/`;
    const dir = join(ART, m.id, tier);
    if (!check) { await rm(dir, { recursive: true, force: true }); await mkdir(dir, { recursive: true }); }
    const files = [];
    for (const [srcRel, name] of spec.files) {
      const buf = await readFile(join(SRC, srcRel));
      const f = { path: name, bytes: buf.length, sha256: sha(buf), shards: [] };
      for (let i = 0, off = 0; off < buf.length || i === 0; i++, off += SHARD_BYTES) {
        const part = buf.subarray(off, Math.min(buf.length, off + SHARD_BYTES));
        const shardName = `${name}.${String(i).padStart(3, '0')}`;
        const to = join(dir, shardName);
        if (check) { if (sha(await readFile(to)) !== sha(part)) throw new Error('stale artifact ' + to); }
        else { await mkdir(dirname(to), { recursive: true }); await writeFile(to, part); }
        f.shards.push({ name: shardName, bytes: part.length, sha256: sha(part) });
        if (part.length === 0) break;
      }
      files.push(f);
    }
    const runtime = [];
    for (const r of [...new Set([...await moduleGraph('engine/host-worker.js'), ...await moduleGraph(adapter), ...spec.runtime])]) {
      const size = (await stat(join(PUB, r))).size;
      if (size > SHARD_BYTES) throw new Error(r + ' exceeds the shard limit');
      runtime.push({ path: r, bytes: size });
    }
    const bytes = files.reduce((a, f) => a + f.bytes, 0);
    total += bytes;
    out.tiers.push({ tier, base, requires: spec.requires, options: spec.options ?? {}, bytes,
      runtimeBytes: runtime.reduce((a, r) => a + r.bytes, 0), runtime: runtime.map((r) => r.path), files });
    console.log(`${m.id}/${tier}: ${files.length} files, ${files.reduce((a, f) => a + f.shards.length, 0)} shards, ${(bytes / 1e6).toFixed(1)} MB (+${(runtime.reduce((a, r) => a + r.bytes, 0) / 1e6).toFixed(1)} MB runtime)`);
  }
  registry.models.push(out);
}
const json = JSON.stringify(registry, null, 1) + '\n';
if (check) { if ((await readFile(join(PUB, 'registry.json'), 'utf8')) !== json) throw new Error('public/registry.json is stale'); console.log('check ok'); }
else { await writeFile(join(PUB, 'registry.json'), json); console.log(`registry.json written; ${(total / 1e6).toFixed(1)} MB of model files`); }
