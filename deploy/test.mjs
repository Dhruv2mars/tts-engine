#!/usr/bin/env bun
// Local test of the whole pipeline on fixtures: fake dist/ + fake packs -> deploy/build.mjs -> wrangler dev -> smoke.mjs.
//   bun deploy/test.mjs [--no-browser]
// Fixtures live in deploy/.tmp/ (git-ignored); nothing is uploaded. Leaves .deploy/ holding the fixture build, so
// run deploy/build.mjs (or deploy.sh) afterwards before a real deploy.
import { createHash, randomBytes } from 'node:crypto';
import { mkdir, rm, writeFile, cp } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { espeakFiles } from '../tools/espeak/files.mjs';

const ROOT = resolve(import.meta.dir, '..');
// --current: skip the fixtures and test whatever .deploy/ holds now (run deploy/build.mjs first).
const current = process.argv.includes('--current');
const passArgs = process.argv.slice(2).filter((a) => a !== '--current');
if (!current) await fixtures();
async function fixtures() {
const T = join(ROOT, 'deploy/.tmp/fixture'), DIST = join(T, 'dist'), PACKS = join(T, 'packs');
const sha = (b) => createHash('sha256').update(b).digest('hex');
await rm(T, { recursive: true, force: true });
await mkdir(join(DIST, 'assets'), { recursive: true });
// a page that boots like the app as far as the smoke test looks: it exposes window.ttsEngine
await writeFile(join(DIST, 'index.html'), '<!doctype html>\n<meta charset="utf-8">\n<link rel="icon" href="data:,">\n<title>tts-engine fixture</title>\n<script type="module" src="/assets/app-Bx3k9QzA.js"></script>\n');
await writeFile(join(DIST, 'assets/app-Bx3k9QzA.js'), 'window.ttsEngine = { version: "fixture" };\n');
await mkdir(join(DIST, 'vendor/ort'), { recursive: true });
await writeFile(join(DIST, 'vendor/ort/ort.wasm.min.mjs'), 'export default 1;\n');
await writeFile(join(DIST, 'vendor/ort/ort-wasm-simd-threaded.wasm'), Buffer.from([0, 97, 115, 109, 1, 0, 0, 0]));
await writeFile(join(DIST, 'llms.txt'), '# tts-engine\n');
await writeFile(join(DIST, 'agents.md'), '# agents\n');
// eSpeak NG (GPL-3.0): the real build and its source (tools/espeak/), served and checked byte for byte by the smoke test
for (const [from, dest] of await espeakFiles()) { await mkdir(dirname(join(DIST, dest)), { recursive: true }); await cp(from, join(DIST, dest)); }

const a = randomBytes(3 * 1024 * 1024 + 7), b = randomBytes(1000);
const nameB = 'mimi.bin.' + sha(b).slice(0, 12) + '.000';
await mkdir(join(PACKS, 'indus-pocket-gpu'), { recursive: true });
await writeFile(join(PACKS, 'indus-pocket-gpu/loop.bin.000'), a);
await writeFile(join(PACKS, 'indus-pocket-gpu', nameB), b);
await mkdir(join(DIST, 'recipes'), { recursive: true });
await writeFile(join(DIST, 'recipes/indus-pocket.json'), JSON.stringify({
  id: 'sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8',
  tiers: [{ tier: 'gpu', base: '/packs/indus-pocket-gpu/', files: [
    { path: 'loop.bin', bytes: a.length, sha256: sha(a), shards: [{ name: 'loop.bin.000', bytes: a.length, sha256: sha(a) }] },
    { path: nameB, bytes: b.length, sha256: sha(b) }] },
  { tier: 'stock', files: [{ url: 'https://huggingface.co/x/y/resolve/main/model.onnx', bytes: 5, sha256: sha(b) }] }],
}));

const env = { ...process.env, TTS_DIST: DIST, TTS_PACKS: PACKS };
const build = Bun.spawnSync(['bun', 'deploy/build.mjs'], { cwd: ROOT, env, stdout: 'inherit', stderr: 'inherit' });
if (build.exitCode !== 0) process.exit(build.exitCode);
}

const port = 8790 + Math.floor(Math.random() * 100);
const dev = Bun.spawn(['bunx', 'wrangler', 'dev', '--local', '--port', String(port), '--ip', '127.0.0.1', '--show-interactive-dev-session=false'], { cwd: ROOT, stdout: 'pipe', stderr: 'pipe' });
const url = 'http://127.0.0.1:' + port;
let up = false;
for (let i = 0; i < 60 && !up; i++) { await Bun.sleep(1000); up = await fetch(url + '/deploy.json').then((r) => r.ok, () => false); }
let code = 1;
try {
  if (!up) throw new Error('wrangler dev did not come up');
  const smoke = Bun.spawnSync(['bun', 'deploy/smoke.mjs', url, ...passArgs], { cwd: ROOT, stdout: 'inherit', stderr: 'inherit' });
  code = smoke.exitCode;
} finally {
  dev.kill();
  await dev.exited;
}
process.exit(code);
