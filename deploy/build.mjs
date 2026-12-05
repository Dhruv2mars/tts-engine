#!/usr/bin/env bun
// Assembles .deploy/ (the Worker's static-asset directory, wrangler.jsonc) and checks it against the platform and the
// licence audit. Never writes into dist/ or artifacts/.
//
//   bun deploy/build.mjs              frontend from dist/ (P3-B's "bun run build") + packs from artifacts/packs/
//   bun deploy/build.mjs --interim    frontend from deploy/interim/ (a status page) while dist/ is not ready
//
// Fails if: dist/ (or dist/index.html) is missing or is the old validation build; a file is over 25 MiB or there are
// over 20,000 files (Workers static assets, Free plan); a pack file is over 24 MiB, missing, unlisted in every recipe,
// or its size/sha256 differs from the recipe; a pack or vendored runtime has no licence decision in public/licenses.json;
// a served vendored runtime lacks its licence text; the served eSpeak NG files differ from tools/espeak/dist/BUILDINFO.json
// or its source (tarball, patches, build script) is missing; deploy/config.json's COEP disagrees with docs/isolation-notes.md.
// Writes: .deploy/** (+ _headers, deploy.json, .assetsignore) and .deploy/.worker/packs.json (bundled into the Worker).
import { createHash } from 'node:crypto';
import { cp, mkdir, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { dirname, join, relative, resolve } from 'node:path';
import { packRefs } from './lib/recipes.mjs';
import { cliPackage } from './lib/cli-pack.mjs';

const ROOT = resolve(import.meta.dir, '..');
// TTS_DIST / TTS_PACKS point the build at fixtures (deploy/test.sh); the deploy itself always uses the defaults.
const OUT = join(ROOT, '.deploy'), DIST = resolve(ROOT, process.env.TTS_DIST || 'dist'), PACKS = resolve(ROOT, process.env.TTS_PACKS || 'artifacts/packs');
const NOTICES = join(ROOT, 'deploy/notices');
const interim = process.argv.includes('--interim');

// https://developers.cloudflare.com/workers/platform/limits/#static-assets (Free plan)
const MAX_FILE = 25 * 1024 * 1024, MAX_FILES = 20_000, MAX_HEADER_RULES = 100, MAX_HEADER_LINE = 2000;
const MAX_SHARD = 24 * 1024 * 1024; // the project's own shard size

const errors = [], warnings = [];
const fail = (m) => errors.push(m), warn = (m) => warnings.push(m);
const sha = (b) => createHash('sha256').update(b).digest('hex');
const exists = (p) => stat(p).then(() => true, () => false);
const readJson = async (p) => JSON.parse(await readFile(p, 'utf8'));
async function walk(dir, base = dir) {
  const out = [];
  for (const e of await readdir(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) out.push(...await walk(p, base));
    else out.push({ rel: relative(base, p).split('\\').join('/'), abs: p, bytes: (await stat(p)).size });
  }
  return out;
}

const config = await readJson(join(ROOT, 'deploy/config.json'));
const licenses = await readJson(join(ROOT, 'public/licenses.json'));
const coep = config.coep;
if (!['require-corp', 'credentialless'].includes(coep)) throw new Error('deploy/config.json coep must be require-corp or credentialless');
const notes = join(ROOT, 'docs/isolation-notes.md');
if (await exists(notes)) {
  // P3-A's notes decide; the first "Cross-Origin-Embedder-Policy: <value>" in them is taken as the decision.
  const m = /Cross-Origin-Embedder-Policy:\s*(require-corp|credentialless)/i.exec(await readFile(notes, 'utf8'));
  if (m && m[1].toLowerCase() !== coep) fail('docs/isolation-notes.md says COEP ' + m[1] + ' but deploy/config.json says ' + coep);
  if (!m) warn('docs/isolation-notes.md names no Cross-Origin-Embedder-Policy value; using ' + coep);
} else warn('docs/isolation-notes.md does not exist yet; using COEP ' + coep + ' from deploy/config.json');

// ---- frontend
const FRONT = interim ? join(ROOT, 'deploy/interim') : DIST;
if (!interim) {
  if (!(await exists(join(DIST, 'index.html')))) throw new Error('dist/index.html is missing: run "bun run build" (P3-B) first, or use --interim');
  if (await exists(join(DIST, 'probe.js')) && /platform validation/.test(await readFile(join(DIST, 'index.html'), 'utf8'))) {
    throw new Error('dist/ holds the old validation build, not the frontend: run "bun run build" first');
  }
}
await rm(OUT, { recursive: true, force: true });
await mkdir(OUT, { recursive: true });
await cp(FRONT, OUT, { recursive: true, filter: (s) => !relative(FRONT, s).split('/').some((p) => p.startsWith('.')) });
for (const f of ['_headers', '_redirects', '_routes.json']) {
  if (await exists(join(OUT, f))) { warn(relative(ROOT, join(FRONT, f)) + ' replaced: deploy/build.mjs owns ' + f); await rm(join(OUT, f)); }
}
if (await exists(join(OUT, 'packs'))) fail('the frontend build contains /packs/: packs come only from artifacts/packs/');
await writeFile(join(OUT, 'licenses.json'), await readFile(join(ROOT, 'public/licenses.json')));

// ---- agent bridge CLI (cli/tts-engine.mjs): /cli.mjs for curl + bun/node, /cli.tgz for npx. Its default site is config.url.
const cliPkg = await cliPackage(join(ROOT, 'cli/tts-engine.mjs'), config.url);
const cliInfo = { version: cliPkg.version };
for (const [name, body] of [['cli.mjs', cliPkg.mjs], ['cli.tgz', cliPkg.tgz]]) {
  if (await exists(join(OUT, name))) warn(relative(ROOT, join(FRONT, name)) + ' replaced: deploy/build.mjs builds /' + name + ' from cli/tts-engine.mjs');
  await writeFile(join(OUT, name), body);
  cliInfo[name.split('.')[1]] = { path: name, bytes: body.length, sha256: sha(body) };
}

// ---- withheld paths (licence audit)
const withheld = [];
for (const w of config.withhold ?? []) {
  const p = join(OUT, w.path);
  if (await exists(p)) { await rm(p, { recursive: true, force: true }); withheld.push(w); warn('withheld /' + w.path + ': ' + w.reason); }
}

// ---- vendored runtimes: every vendor/<dir> needs a served licence decision and its notices
if (await exists(join(OUT, 'vendor'))) {
  for (const e of await readdir(join(OUT, 'vendor'), { withFileTypes: true })) {
    const rel = 'vendor/' + e.name + (e.isDirectory() ? '/' : '');
    if (!e.isDirectory() && e.name.endsWith('.json')) continue; // metadata (vendor/versions.json), not a runtime
    const d = licenses.thirdParty?.find((t) => t.path === rel || rel.startsWith(t.path));
    if (!d) { fail('/' + rel + ' has no licence decision in public/licenses.json thirdParty'); continue; }
    if (!d.served) { fail('/' + rel + ' is in the build but its licence decision says served: false (' + d.id + ')'); continue; }
  }
}
const usedThirdParty = [];
for (const t of licenses.thirdParty ?? []) if (t.served && await exists(join(OUT, t.path))) usedThirdParty.push(t);

// ---- eSpeak NG (GPL-3.0-or-later): the served worker must be exactly what tools/espeak/build.sh made, next to its
// complete corresponding source (pinned upstream tarball, patches, build script). BUILDINFO.json holds the hashes.
let espeak = null;
if (await exists(join(OUT, 'vendor/espeak'))) {
  const E = join(OUT, 'vendor/espeak'), biPath = join(E, 'source/BUILDINFO.json');
  if (!(await exists(biPath))) fail('/vendor/espeak/ is served without source/BUILDINFO.json: run bun run vendor');
  else {
    const bi = await readJson(biPath);
    const files = [];
    for (const [f, want] of Object.entries(bi.files)) {
      const p = join(E, f);
      if (!(await exists(p))) { fail('/vendor/espeak/' + f + ' is missing'); continue; }
      const h = sha(await readFile(p));
      if (h !== want.sha256) fail('/vendor/espeak/' + f + ': sha256 ' + h + ' is not the build in BUILDINFO.json (' + want.sha256 + ')');
      files.push({ path: 'vendor/espeak/' + f, bytes: want.bytes, sha256: want.sha256 });
    }
    const tar = 'vendor/espeak/source/espeak-ng-' + bi.espeakNg + '.tar.gz';
    if (!(await exists(join(OUT, tar)))) fail('/' + tar + ' (eSpeak NG source) is missing: GPL-3.0 needs it next to the binary');
    else {
      const buf = await readFile(join(OUT, tar));
      if (sha(buf) !== bi.sourceSha256) fail('/' + tar + ': sha256 does not match the pinned source ' + bi.sourceSha256);
      files.push({ path: tar, bytes: buf.length, sha256: bi.sourceSha256 });
    }
    const extra = ['vendor/espeak/source/build.sh', 'vendor/espeak/source/BUILDINFO.json', ...String(bi.patches ?? '').split(' ').filter(Boolean).map((p) => 'vendor/espeak/source/patches/' + p)];
    for (const rel of extra) {
      if (!(await exists(join(OUT, rel)))) { fail('/' + rel + ' (eSpeak NG source) is missing'); continue; }
      const buf = await readFile(join(OUT, rel));
      files.push({ path: rel, bytes: buf.length, sha256: sha(buf) });
    }
    espeak = { version: bi.espeakNg, emsdk: bi.emsdk, worker: 'vendor/espeak/espeakng.worker.js', files };
  }
}

// ---- accelerated packs
const packFiles = new Map(); // "/packs/<id>/<file>" -> { bytes, sha256, abs }
const packDecisions = new Map();
if (!interim && await exists(PACKS)) {
  for (const e of await readdir(PACKS, { withFileTypes: true })) {
    if (!e.isDirectory() || e.name.startsWith('.')) continue;
    const d = licenses.packs?.find((p) => e.name === p.prefix || e.name.startsWith(p.prefix + '-') || e.name.startsWith(p.prefix + '@'));
    if (!d) { fail('pack ' + e.name + ' has no licence decision in public/licenses.json packs'); continue; }
    if (!d.served) { withheld.push({ path: 'packs/' + e.name, reason: d.reason }); warn('withheld pack ' + e.name + ': ' + d.reason); continue; }
    packDecisions.set(e.name, d);
    for (const f of await walk(join(PACKS, e.name))) {
      if (f.rel.split('/').some((p) => p.startsWith('.'))) continue;
      const to = join(OUT, 'packs', e.name, f.rel);
      await mkdir(dirname(to), { recursive: true });
      await cp(f.abs, to);
      packFiles.set('/packs/' + e.name + '/' + f.rel, { bytes: f.bytes, abs: to });
    }
  }
} else if (!interim) warn('artifacts/packs/ does not exist: deploying without accelerated packs');

// ---- recipes <-> pack files, byte for byte
const recipeFiles = (await exists(join(OUT, 'recipes'))) ? (await walk(join(OUT, 'recipes'))).filter((f) => f.rel.endsWith('.json')) : [];
const recipes = [];
const listed = new Map(); // path -> { sha256, bytes, recipes: [] }
for (const f of recipeFiles) {
  const url = '/recipes/' + f.rel;
  let json;
  try { json = JSON.parse(await readFile(f.abs, 'utf8')); } catch (err) { fail(url + ' is not valid JSON: ' + err.message); continue; }
  const refs = packRefs(json, url);
  recipes.push({ url, packFiles: refs.length });
  for (const r of refs) {
    const prev = listed.get(r.path);
    if (prev && (prev.sha256 !== r.sha256 || prev.bytes !== r.bytes)) fail(r.path + ': recipes disagree (' + prev.recipes[0] + ' vs ' + url + ')');
    if (prev) prev.recipes.push(url); else listed.set(r.path, { sha256: r.sha256, bytes: r.bytes, recipes: [url] });
  }
}
const packManifest = {};
for (const [path, want] of listed) {
  const id = path.split('/')[2];
  const have = packFiles.get(path);
  if (!have) {
    if (withheld.some((w) => w.path === 'packs/' + id)) fail(path + ' is listed in ' + want.recipes[0] + ' but its pack is withheld by the licence audit; remove it from the recipe');
    else fail(path + ' is listed in ' + want.recipes[0] + ' but missing from artifacts/packs/');
    continue;
  }
  if (have.bytes > MAX_SHARD) fail(path + ': ' + have.bytes + ' bytes is over the 24 MiB shard size');
  if (have.bytes !== want.bytes) { fail(path + ': ' + have.bytes + ' bytes, recipe says ' + want.bytes); continue; }
  const h = sha(await readFile(have.abs));
  if (h !== want.sha256) { fail(path + ': sha256 ' + h + ' does not match ' + want.recipes[0] + ' (' + want.sha256 + ')'); continue; }
  const name = path.split('/').pop();
  // A shard URL is content-addressed (immutable) when its own file name carries at least the first 8 hex of its sha256.
  // Other shards are served "no-cache" (revalidated by ETag), unless the request carries ?sha256=<hex> (worker/index.js).
  packManifest[path] = { sha256: h, bytes: have.bytes, immutable: name.includes(h.slice(0, 8)) };
}
for (const [path] of packFiles) if (!listed.has(path)) fail(path + ' is in artifacts/packs/ but no recipe lists it (unverifiable; not served)');

// ---- licence notices next to the files they cover
const noticeIds = new Set(['indus-pocket', 'kokoro', 'supertonic', ...usedThirdParty.map((t) => t.id)]);
for (const id of noticeIds) if (await exists(join(NOTICES, id))) await cp(join(NOTICES, id), join(OUT, 'licenses', id), { recursive: true });
for (const t of usedThirdParty) for (const n of t.notices ?? []) if (!(await exists(join(OUT, n)))) fail(t.id + ' is served without its licence text ' + n);
for (const [, d] of packDecisions) for (const n of d.notices ?? []) if (!(await exists(join(OUT, n)))) fail('pack ' + d.prefix + ' is served without ' + n);

// ---- origin-trial token (meta tag in every HTML file)
const token = (process.env.WEBMCP_OT_TOKEN || config.webmcpOriginTrialToken || '').trim();
if (/[\s"<>]/.test(token)) throw new Error('origin-trial token must be one line of base64');
let all = await walk(OUT);
const html = all.filter((f) => f.rel.endsWith('.html'));
if (token) {
  for (const f of html) {
    const src = await readFile(f.abs, 'utf8');
    if (src.includes(token)) continue;
    const meta = '<meta http-equiv="origin-trial" content="' + token + '">';
    const out = /<head[^>]*>/i.test(src) ? src.replace(/<head[^>]*>/i, (m) => m + '\n' + meta) : meta + '\n' + src;
    await writeFile(f.abs, out);
  }
}

// ---- hashed assets (Vite: /assets/<name>-<hash>.<ext>) are immutable
const assetFiles = all.filter((f) => f.rel.startsWith('assets/'));
for (const f of assetFiles) if (!/[-.][A-Za-z0-9_-]{8,}\.[a-z0-9]+$/i.test(f.rel)) fail('/' + f.rel + ' is under /assets/ (served immutable) but its name carries no content hash');

// ---- _headers, deploy.json, Worker manifest
const base = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': coep,
  'Cross-Origin-Resource-Policy': 'same-origin',
  'X-Content-Type-Options': 'nosniff',
  // same-origin: no Referer on cross-origin requests. Hugging Face's CDN answers 404 without CORS headers to any request
  // whose Referer is on *.workers.dev (checked 2026-12-04; deploy/NOTES.md), which breaks every model download.
  'Referrer-Policy': 'same-origin',
  'Permissions-Policy': config.permissionsPolicy,
};
const headersFile = makeHeaders(base);
const rules = headersFile.split('\n').filter((l) => l.startsWith('/')).length;
if (rules > MAX_HEADER_RULES) fail('_headers has ' + rules + ' rules (max ' + MAX_HEADER_RULES + ')');
for (const l of headersFile.split('\n')) if (l.length > MAX_HEADER_LINE) fail('_headers line over ' + MAX_HEADER_LINE + ' characters');
await writeFile(join(OUT, '_headers'), headersFile);
await writeFile(join(OUT, '.assetsignore'), '.worker\n');
await mkdir(join(OUT, '.worker'), { recursive: true });
await writeFile(join(OUT, '.worker/packs.json'), JSON.stringify({ headers: base, packs: packManifest }) + '\n');

let commit = 'unknown';
try { commit = (await Bun.$`git -C ${ROOT} rev-parse --short HEAD`.quiet().text()).trim(); } catch {}
all = (await walk(OUT)).filter((f) => !f.rel.startsWith('.worker/') && !['_headers', '.assetsignore'].includes(f.rel));
const pick = (re) => all.find((f) => re.test(f.rel))?.rel;
const deployInfo = {
  app: 'tts-engine', builtAt: new Date().toISOString(), commit, mode: interim ? 'interim' : 'app',
  headers: base, originTrial: token ? 'set' : 'not set',
  recipes, packs: packManifest, withheld, thirdParty: usedThirdParty.map((t) => t.id), espeak, cli: cliInfo,
  samples: {
    html: '/', hashedAsset: pick(/^assets\/.+\.js$/), wasm: pick(/\.wasm$/), mjs: pick(/^vendor\/.+\.m?js$/),
    recipe: recipes[0]?.url?.slice(1), llms: pick(/^llms\.txt$/), agents: pick(/^agents\.md$/), licenses: 'licenses.json',
    notice: pick(/^licenses\/.+/), onnx: pick(/\.onnx$/), bin: pick(/\.bin$/),
  },
};
await writeFile(join(OUT, 'deploy.json'), JSON.stringify(deployInfo, null, 1) + '\n');
all = (await walk(OUT)).filter((f) => !f.rel.startsWith('.worker/') && !['_headers', '.assetsignore'].includes(f.rel));

// ---- platform limits over everything that will be uploaded
for (const f of all) if (f.bytes > MAX_FILE) fail('/' + f.rel + ': ' + f.bytes + ' bytes is over the 25 MiB Workers static-asset limit');
if (all.length > MAX_FILES) fail(all.length + ' files is over the ' + MAX_FILES + '-file Workers static-asset limit (Free plan)');

const total = all.reduce((a, f) => a + f.bytes, 0);
const largest = all.reduce((a, f) => (f.bytes > a.bytes ? f : a), { bytes: 0 });
const packBytes = Object.values(packManifest).reduce((a, p) => a + p.bytes, 0);
console.log(JSON.stringify({
  mode: deployInfo.mode, files: all.length, totalMiB: +(total / 2 ** 20).toFixed(1),
  packFiles: Object.keys(packManifest).length, packMiB: +(packBytes / 2 ** 20).toFixed(1),
  immutablePackFiles: Object.values(packManifest).filter((p) => p.immutable).length,
  recipes: recipes.length, largestFile: { path: '/' + (largest.rel ?? ''), MiB: +(largest.bytes / 2 ** 20).toFixed(2) },
  withheld: withheld.map((w) => w.path), thirdParty: deployInfo.thirdParty, espeak: espeak ? espeak.version + ', ' + espeak.files.length + ' files' : 'not served', coep, originTrial: deployInfo.originTrial,
}, null, 1));
for (const w of warnings) console.error('warning: ' + w);
if (errors.length) { console.error('\nBUILD FAILED:\n- ' + errors.join('\n- ')); process.exit(1); }

function makeHeaders(h) {
  const lines = ['# Generated by deploy/build.mjs; do not edit. Applies to the asset layer; worker/index.js sets the same base set for /packs/*.', '/*'];
  for (const [k, v] of Object.entries(h)) lines.push('  ' + k + ': ' + v);
  lines.push('  Cache-Control: no-cache', '');
  const rule = (pattern, set) => { lines.push(pattern); for (const [k, v] of Object.entries(set)) lines.push('  ! ' + k, '  ' + k + ': ' + v); lines.push(''); };
  // Specific rules come after /* so that "! Header" detaches the broad value (developers.cloudflare.com/workers/static-assets/headers/).
  rule('/assets/*', { 'Cache-Control': 'public, max-age=31536000, immutable' });
  const types = { wasm: 'application/wasm', mjs: 'text/javascript; charset=utf-8', js: 'text/javascript; charset=utf-8',
    json: 'application/json; charset=utf-8', onnx: 'application/octet-stream', bin: 'application/octet-stream',
    data: 'application/octet-stream', safetensors: 'application/octet-stream', txt: 'text/plain; charset=utf-8',
    md: 'text/markdown; charset=utf-8', gz: 'application/gzip', tgz: 'application/gzip', sh: 'text/plain; charset=utf-8', patch: 'text/plain; charset=utf-8' };
  for (const [ext, type] of Object.entries(types)) rule('/*.' + ext, { 'Content-Type': type });
  rule('/vendor/espeak/COPYING', { 'Content-Type': 'text/plain; charset=utf-8' }); // GPL text (no extension)
  // Readable from any origin (agents, other tools): recipes, licences, agent docs, deploy info.
  // eSpeak NG's licence and source too (GPL-3.0 source offer), and the agent bridge CLI.
  for (const p of ['/recipes/*', '/licenses/*', '/licenses.json', '/llms.txt', '/agents.md', '/deploy.json', '/cli.mjs', '/cli.tgz', '/vendor/espeak/COPYING', '/vendor/espeak/source/*']) {
    rule(p, { 'Cross-Origin-Resource-Policy': 'cross-origin' });
    lines.splice(lines.length - 1, 0, '  Access-Control-Allow-Origin: *');
  }
  return lines.join('\n');
}
