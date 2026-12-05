// Headless Helium launcher (adapted from app/bench/lib/browser.mjs): a throwaway profile, never the owner's own window.
import { mkdtemp, rm, mkdir } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { chromium } from 'playwright-core';

export const HELIUM = '/Applications/Helium.app/Contents/MacOS/Helium';
export const ROOT = resolve(import.meta.dir, '../..');
export const OUT = resolve(ROOT, '.tmp/selftest');

/** Starts server.mjs on a port and resolves once it is listening. */
export async function startServer(port, env = {}) {
  const proc = Bun.spawn(['bun', 'server.mjs'], { cwd: ROOT, env: { ...process.env, PORT: String(port), DEV_LOG: '1', ...env }, stdout: 'pipe', stderr: 'inherit' });
  const reader = proc.stdout.getReader();
  let text = '';
  while (!text.includes('http://')) {
    const { value, done } = await reader.read();
    if (done) throw new Error('server exited: ' + text);
    text += new TextDecoder().decode(value);
  }
  reader.releaseLock();
  return { proc, base: 'http://127.0.0.1:' + port, stop: async () => { proc.kill(); await proc.exited; } };
}

/** profile: a directory to keep (OPFS, so installed models survive between runs), or a fresh temporary one.
 *  @param {{ webgpu?: boolean, profile?: string }} o */
export async function launch({ webgpu = true, profile: keep } = {}) {
  await mkdir(OUT, { recursive: true });
  const profile = keep ?? await mkdtemp(join(OUT, 'helium-'));
  await mkdir(profile, { recursive: true });
  // --disable-extensions: Helium bundles uBlock Origin, which reloads open tabs ~2 s after a fresh profile starts.
  const args = ['--no-first-run', '--no-default-browser-check', '--disable-extensions'];
  if (webgpu) args.push('--enable-unsafe-webgpu', '--ignore-gpu-blocklist');
  else args.push('--disable-features=WebGPUService'); // navigator.gpu stays, requestAdapter() returns null (as on a GPU-less machine); --disable-blink-features=WebGPU has no effect in Helium 158
  const context = await chromium.launchPersistentContext(profile, { executablePath: HELIUM, headless: true, args, env: { ...process.env, TMPDIR: OUT } });
  // A fresh Helium reloads its first tab ~2 s after start when a cross-site request is in flight (seen with and without
  // extensions); let it settle before a page starts work.
  await new Promise((r) => setTimeout(r, 3000));
  const close = async () => { try { await context.close(); } finally { if (!keep) await rm(profile, { recursive: true, force: true }); } };
  return { context, close };
}
