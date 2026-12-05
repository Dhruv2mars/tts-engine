// Headless Helium launcher (adapted from app/bench/lib/browser.mjs): a throwaway or locked profile, never the owner's own window.
// Every process started here is owned (./owned.mjs): stopped on a normal end, a startup failure, SIGINT, SIGTERM and SIGHUP.
import { mkdtemp, rm, mkdir } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { chromium } from 'playwright-core';
import { own, lockProfile, browserPid, portHolder } from './owned.mjs';

export const HELIUM = process.env.HELIUM ?? '/Applications/Helium.app/Contents/MacOS/Helium';
export const ROOT = resolve(import.meta.dir, '../..');
export const OUT = resolve(ROOT, '.tmp/selftest');

/** Starts server.mjs on a port and resolves once it is listening. */
export async function startServer(port, env = {}) {
  const proc = Bun.spawn(['bun', 'server.mjs'], { cwd: ROOT, env: { ...process.env, PORT: String(port), DEV_LOG: '1', ...env }, stdout: 'pipe', stderr: 'inherit' });
  const stop = own(proc.pid, async () => { proc.kill(); await proc.exited; });
  const reader = proc.stdout.getReader();
  let text = '';
  while (!text.includes('http://')) {
    const { value, done } = await reader.read();
    if (done) { await stop(); const h = portHolder(port); throw new Error('server exited: ' + text + (h ? ' (port ' + port + ' is held by ' + h + ')' : '')); }
    text += new TextDecoder().decode(value);
  }
  reader.releaseLock();
  return { proc, base: 'http://127.0.0.1:' + port, stop };
}

/** profile: a directory to keep (OPFS, so installed models survive between runs; locked for this run, so a second run
 *  on it fails fast), or a fresh temporary one.
 *  @param {{ webgpu?: boolean, profile?: string }} o */
export async function launch({ webgpu = true, profile: keep } = {}) {
  await mkdir(OUT, { recursive: true });
  const release = keep ? lockProfile(keep) : () => {};
  const profile = keep ? resolve(keep) : await mkdtemp(join(OUT, 'helium-')); // absolute, as the browser's --user-data-dir shows it
  const dispose = async () => { try { if (!keep) await rm(profile, { recursive: true, force: true }); } finally { release(); } };
  // --disable-extensions: Helium bundles uBlock Origin, which reloads open tabs ~2 s after a fresh profile starts.
  const args = ['--no-first-run', '--no-default-browser-check', '--disable-extensions'];
  if (webgpu) args.push('--enable-unsafe-webgpu', '--ignore-gpu-blocklist');
  else args.push('--disable-features=WebGPUService'); // navigator.gpu stays, requestAdapter() returns null (as on a GPU-less machine); --disable-blink-features=WebGPU has no effect in Helium 158
  let context;
  try {
    await mkdir(profile, { recursive: true });
    // signals are ours (owned.mjs): Playwright's own SIGINT handler would exit before our cleanup finishes
    context = await chromium.launchPersistentContext(profile, { executablePath: HELIUM, headless: true, args, env: { ...process.env, TMPDIR: OUT }, handleSIGINT: false, handleSIGTERM: false, handleSIGHUP: false });
  } catch (e) { await dispose(); throw e; }
  const close = own(browserPid(profile), async () => { try { await context.close(); } finally { await dispose(); } });
  // A fresh Helium reloads its first tab ~2 s after start when a cross-site request is in flight (seen with and without
  // extensions); let it settle before a page starts work.
  await new Promise((r) => setTimeout(r, 3000));
  return { context, close };
}
