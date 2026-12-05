// The agent bridge CLI as the site serves it: /cli.mjs (one file: curl it and run it with bun or node) and /cli.tgz
// (an npm package tarball, so "npx -y <site>/cli.tgz ..." works). Built from cli/tts-engine.mjs by deploy/build.mjs.
import { readFile } from 'node:fs/promises';
import { gzipSync } from 'node:zlib';

const MTIME = Date.UTC(2026, 0, 1) / 1000; // fixed, so the tarball is byte-for-byte reproducible

/** ustar archive of [{ name, data, mode }] (names under 100 bytes), gzipped. */
export function tgz(entries) {
  const parts = [];
  for (const { name, data, mode } of entries) {
    const h = Buffer.alloc(512);
    const field = (s, off, len) => h.write(s, off, len, 'ascii');
    field(name, 0, 100);
    field(mode.toString(8).padStart(7, '0') + '\0', 100, 8);
    field('0000000\0', 108, 8);
    field('0000000\0', 116, 8);
    field(data.length.toString(8).padStart(11, '0') + '\0', 124, 12);
    field(MTIME.toString(8).padStart(11, '0') + '\0', 136, 12);
    field('        ', 148, 8);
    field('0', 156, 1);
    field('ustar\0', 257, 6);
    field('00', 263, 2);
    let sum = 0;
    for (const b of h) sum += b;
    field(sum.toString(8).padStart(6, '0') + '\0 ', 148, 8);
    parts.push(h, data, Buffer.alloc((512 - (data.length % 512)) % 512));
  }
  parts.push(Buffer.alloc(1024));
  return gzipSync(Buffer.concat(parts), { level: 9 });
}

/** { version, mjs, tgz } from cli/tts-engine.mjs, with its default site set to url. */
export async function cliPackage(src, url) {
  let mjs = await readFile(src, 'utf8');
  const version = /const VERSION = '([^']+)'/.exec(mjs)?.[1];
  if (!version) throw new Error(src + ' has no VERSION');
  if (!/const DEFAULT_URL = '[^']*';/.test(mjs)) throw new Error(src + ' has no DEFAULT_URL');
  mjs = mjs.replace(/const DEFAULT_URL = '[^']*';/, () => 'const DEFAULT_URL = ' + JSON.stringify(url).replace(/"/g, "'") + ';');
  const pkg = { name: 'tts-engine', version, description: 'Text-to-speech for agents: drives a local headless browser running ' + url + ' (CLI + stdio MCP server).',
    type: 'module', bin: { 'tts-engine': 'cli.mjs' }, engines: { node: '>=22' }, homepage: url };
  const body = Buffer.from(mjs);
  return {
    version, mjs: body,
    tgz: tgz([
      { name: 'package/package.json', data: Buffer.from(JSON.stringify(pkg, null, 2) + '\n'), mode: 0o644 },
      { name: 'package/cli.mjs', data: body, mode: 0o755 },
    ]),
  };
}
