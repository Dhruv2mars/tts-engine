#!/usr/bin/env bun
// bun run vendor: copies the third-party runtime files the engine loads by URL from node_modules into public/vendor/
// (git-ignored). Run after `bun install` on a fresh clone, before `vite build` / the dev server.
// Every file must stay <= 24 MiB (the app serves no file larger than that).
import { copyFile, mkdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { espeakFiles, buildInfo } from './espeak/files.mjs';

const ROOT = resolve(import.meta.dir, '..');
const NM = join(ROOT, 'node_modules'), PUB = join(ROOT, 'public');
const LIMIT = 24 * 1024 * 1024;
const TF = '@huggingface/transformers';
// Transformers.js pins its own onnxruntime-web build; bun may hoist it or nest it.
const tfOrt = await stat(join(NM, TF, 'node_modules/onnxruntime-web/package.json')).then(() => join(TF, 'node_modules/onnxruntime-web'), () => 'onnxruntime-web');

/** [source under node_modules, destination under public/] */
export const VENDOR = [
  // onnxruntime-web (WASM backend only) for the recipe adapters: stock and wasm tiers
  ['onnxruntime-web/dist/ort.wasm.min.mjs', 'vendor/ort/ort.wasm.min.mjs'],
  ['onnxruntime-web/dist/ort-wasm-simd-threaded.mjs', 'vendor/ort/ort-wasm-simd-threaded.mjs'],
  ['onnxruntime-web/dist/ort-wasm-simd-threaded.wasm', 'vendor/ort/ort-wasm-simd-threaded.wasm'],
  ['onnxruntime-web/LICENSE', 'vendor/ort/LICENSE', true],
  // Transformers.js (self-contained browser build) and the plain WASM build of its own onnxruntime-web, for the generic
  // loader. The default asyncify/JSEP builds are 25-27 MB (over the limit) and only needed for WebGPU, which the generic
  // loader does not use.
  [TF + '/dist/transformers.min.js', 'vendor/transformers/transformers.min.js'],
  [TF + '/LICENSE', 'vendor/transformers/LICENSE', true],
  [tfOrt + '/dist/ort-wasm-simd-threaded.mjs', 'vendor/transformers/ort-wasm-simd-threaded.mjs'],
  [tfOrt + '/dist/ort-wasm-simd-threaded.wasm', 'vendor/transformers/ort-wasm-simd-threaded.wasm'],
];

const versions = {};
await rm(join(PUB, 'vendor'), { recursive: true, force: true });
for (const [src, dest, optional] of VENDOR) {
  const from = join(NM, src), to = join(PUB, dest);
  const st = await stat(from).catch(() => null);
  if (!st) { if (optional) continue; throw new Error('missing ' + from + ': run bun install'); }
  if (st.size > LIMIT) throw new Error(dest + ' is ' + st.size + ' bytes, over the 24 MiB limit');
  await mkdir(dirname(to), { recursive: true });
  await copyFile(from, to);
}
// eSpeak NG phonemizer for Kokoro (GPL-3.0-or-later): our own build from the pinned upstream release
// (tools/espeak/build.sh, output committed in tools/espeak/dist/), served with its corresponding source.
for (const [from, dest] of await espeakFiles()) {
  const st = await stat(from);
  if (st.size > LIMIT) throw new Error(dest + ' is ' + st.size + ' bytes, over the 24 MiB limit');
  await mkdir(dirname(join(PUB, dest)), { recursive: true });
  await copyFile(from, join(PUB, dest));
}
versions.espeak = (await buildInfo()).espeakNg + ' (tools/espeak/build.sh)';
for (const [pkg, dir] of [['onnxruntime-web', 'ort'], [TF, 'transformers']]) {
  versions[dir] = JSON.parse(await readFile(join(NM, pkg, 'package.json'), 'utf8')).version;
}
versions.transformersOrt = JSON.parse(await readFile(join(NM, tfOrt, 'package.json'), 'utf8')).version;
const MIT_ORT = `MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
`;
if (!(await stat(join(PUB, 'vendor/ort/LICENSE')).catch(() => null))) {
  await writeFile(join(PUB, 'vendor/ort/LICENSE'), 'onnxruntime-web ' + versions.ort + ' (unmodified; the npm package ships no LICENSE file).\n\n' + MIT_ORT);
}
await writeFile(join(PUB, 'vendor/versions.json'), JSON.stringify(versions, null, 1) + '\n');
console.log('vendored into public/vendor/:', versions);
