// Headless Helium with a fresh profile (adapted from app/bench/lib/browser.mjs), plus a DevTools port for raw CDP.
import { chromium } from 'playwright';
import { execFileSync, spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { mkdtemp, rm, mkdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { connectCdp } from './cdp.mjs';
import { own, browserPid } from '../../../tools/lib/owned.mjs';

export const HERE = new URL('../', import.meta.url).pathname;
export const TMP = HERE + '.tmp/';
export const helium = process.env.HELIUM ?? '/Applications/Helium.app/Contents/MacOS/Helium';
/** Stops a node ChildProcess and waits for it to close. */
export const stopChild = (proc) => (proc.exitCode !== null || proc.signalCode !== null ? Promise.resolve() : new Promise((r) => { proc.once('close', r); proc.kill(); }));
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Starts a static server (`bun server.mjs` in dir with PORT=0) and resolves its base URL. */
export async function startServer(dir, env = {}) {
  await mkdir(TMP, { recursive: true });
  const proc = spawn('bun', ['server.mjs'], { cwd: dir, stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, PORT: '0', TMPDIR: TMP, ...env } });
  const stop = own(proc.pid, () => stopChild(proc));
  let err = '';
  proc.stderr.on('data', (d) => { err = (err + d).slice(-4000); });
  const lines = createInterface({ input: proc.stdout })[Symbol.asyncIterator]();
  const { value } = await lines.next();
  const base = value?.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0];
  if (!base) { await stop(); throw new Error('server did not report its URL: ' + value + ' ' + err); }
  (async () => { for await (const _ of lines); })();
  return { base, pid: proc.pid, stop };
}

/** seed: a profile directory to start from (APFS clone, so OPFS installs survive between runs without a new download);
 *  when it does not exist yet, the profile of this run is saved there on close. */
export async function launch({ gpu = true, extraArgs = [], seed = null } = {}) {
  await mkdir(TMP, { recursive: true });
  const profile = await mkdtemp(TMP + 'helium-');
  const seeded = seed && existsSync(seed);
  if (seeded) { await rm(profile, { recursive: true, force: true }); execFileSync('cp', ['-cR', seed, profile]); }
  const port = 9300 + Math.floor(Math.random() * 600);
  const args = ['--no-first-run', '--no-default-browser-check', '--remote-debugging-port=' + port,
    '--enable-blink-features=ForceEagerMeasureMemory', '--enable-precise-memory-info',
    // Helium's component extensions run their own renderer whose memory and CPU wander; an agent's browser would not have them.
    '--disable-extensions', '--disable-component-extensions-with-background-pages', ...extraArgs,
    ...(gpu ? ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'] : ['--disable-gpu'])];
  let context;
  // signals are ours (tools/lib/owned.mjs): Playwright's own SIGINT handler would exit before our cleanup finishes
  try { context = await chromium.launchPersistentContext(profile, { executablePath: helium, headless: true, args, env: { ...process.env, TMPDIR: TMP }, handleSIGINT: false, handleSIGTERM: false, handleSIGHUP: false }); }
  catch (e) { await rm(profile, { recursive: true, force: true }); throw e; }
  let cdp;
  const pid = browserPid(profile);
  const dispose = own(pid, async () => { try { cdp?.close(); await context.close(); } finally { await rm(profile, { recursive: true, force: true }); } });
  // the normal end: only it saves the seed (a failed start or a run stopped by a signal must not)
  const close = async () => {
    try {
      cdp?.close(); await context.close();
      if (seed && !seeded) { try { execFileSync('cp', ['-cR', profile, seed]); } catch { /* best effort */ } }
    } finally { await dispose(); }
  };
  try {
    if (!pid) throw new Error('could not identify the Helium process');
    cdp = await connectCdp(port);
    const initial = context.pages();
    const page = await context.newPage();
    for (const p of initial) await p.close();
    const messages = [];
    page.on('console', (m) => { if (['error', 'warning'].includes(m.type()) && messages.length < 40) messages.push(m.text().slice(0, 300)); });
    page.on('pageerror', (e) => { if (messages.length < 40) messages.push('pageerror: ' + e.message.slice(0, 300)); });
    return { context, page, pid, cdp, messages, profile, close, args };
  } catch (e) { await dispose(); throw e; }
}
