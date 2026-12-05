// eSpeak NG files the site serves under vendor/espeak/: the worker built by tools/espeak/build.sh (committed in
// tools/espeak/dist/) and its corresponding source (the pinned upstream tarball, the patch, the build script).
// Used by tools/vendor.mjs and deploy/test.mjs. The tarball is committed in tools/espeak/source/ (GitHub tag archives
// can change bytes, and the GPL source must stay available); without it, it is fetched from the pinned upstream URL
// into .tmp/espeak-src/ (the same cache build.sh uses). Either way it must match the sha256 in BUILDINFO.json.
import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, rename, stat, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';

const ROOT = resolve(import.meta.dir, '../..');
export const ESPEAK_DIR = join(ROOT, 'tools/espeak');
export const DIST = join(ESPEAK_DIR, 'dist');

/** @returns {Promise<{ espeakNg: string, source: string, sourceSha256: string, files: Record<string, { bytes: number, sha256: string }> }>} */
export async function buildInfo() { return JSON.parse(await readFile(join(DIST, 'BUILDINFO.json'), 'utf8')); }

/** Path of the verified upstream source tarball (downloads it on first use). */
export async function sourceTarball() {
  const info = await buildInfo();
  const committed = join(ESPEAK_DIR, 'source', 'espeak-ng-' + info.espeakNg + '.tar.gz');
  if (await stat(committed).catch(() => null)) {
    const got = createHash('sha256').update(await readFile(committed)).digest('hex');
    if (got !== info.sourceSha256) throw new Error('committed eSpeak NG source ' + committed + ' sha256 ' + got + ' does not match BUILDINFO.json (' + info.sourceSha256 + ')');
    return committed;
  }
  const dir = join(ROOT, '.tmp/espeak-src'), file = join(dir, 'espeak-ng-' + info.espeakNg + '.tar.gz');
  const sha = async () => createHash('sha256').update(await readFile(file)).digest('hex');
  if (!(await stat(file).catch(() => null)) || (await sha()) !== info.sourceSha256) {
    const r = await fetch(info.source, { headers: { 'user-agent': 'tts-engine-vendor' } });
    if (!r.ok) throw new Error('eSpeak NG source ' + info.source + ': HTTP ' + r.status);
    await mkdir(dir, { recursive: true });
    await writeFile(file + '.part', new Uint8Array(await r.arrayBuffer()));
    await rename(file + '.part', file);
  }
  const got = await sha();
  if (got !== info.sourceSha256) throw new Error('eSpeak NG source tarball sha256 ' + got + ' does not match BUILDINFO.json (' + info.sourceSha256 + ')');
  return file;
}

/** [absolute source path, destination relative to the site root] for everything served under vendor/espeak/. */
export async function espeakFiles() {
  const info = await buildInfo();
  const out = [];
  for (const f of ['espeakng.worker.js', 'espeakng.worker.wasm', 'espeakng.worker.data', 'COPYING']) out.push([join(DIST, f), 'vendor/espeak/' + f]);
  out.push([await sourceTarball(), 'vendor/espeak/source/espeak-ng-' + info.espeakNg + '.tar.gz']);
  out.push([join(ESPEAK_DIR, 'build.sh'), 'vendor/espeak/source/build.sh']);
  for (const p of (await readdir(join(ESPEAK_DIR, 'patches'))).filter((n) => n.endsWith('.patch')).sort()) out.push([join(ESPEAK_DIR, 'patches', p), 'vendor/espeak/source/patches/' + p]);
  out.push([join(DIST, 'BUILDINFO.json'), 'vendor/espeak/source/BUILDINFO.json']);
  return out;
}
