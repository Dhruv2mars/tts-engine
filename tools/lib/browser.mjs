// Headless Helium launcher (adapted from app/bench/lib/browser.mjs): a throwaway profile, never the owner's own window.
import { mkdtemp, rm, mkdir } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { chromium } from 'playwright-core';

export const HELIUM = '/Applications/Helium.app/Contents/MacOS/Helium';
export const ROOT = resolve(import.meta.dir, '../..');
export const OUT = resolve(ROOT, '../out/tts-engine');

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

/** @param {{ webgpu?: boolean }} o */
export async function launch({ webgpu = true } = {}) {
  await mkdir(OUT, { recursive: true });
  const profile = await mkdtemp(join(OUT, 'helium-'));
  const args = ['--no-first-run', '--no-default-browser-check'];
  if (webgpu) args.push('--enable-unsafe-webgpu', '--ignore-gpu-blocklist');
  else args.push('--disable-blink-features=WebGPU');
  const context = await chromium.launchPersistentContext(profile, { executablePath: HELIUM, headless: true, args, env: { ...process.env, TMPDIR: OUT } });
  const close = async () => { try { await context.close(); } finally { await rm(profile, { recursive: true, force: true }); } };
  return { context, close };
}
