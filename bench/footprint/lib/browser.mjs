// Headless Helium with a fresh profile (adapted from app/bench/lib/browser.mjs), plus a DevTools port for raw CDP.
import { chromium } from 'playwright';
import { execFileSync, spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { mkdtemp, rm, mkdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { connectCdp } from './cdp.mjs';

export const HERE = new URL('../', import.meta.url).pathname;
export const TMP = HERE + '.tmp/';
export const helium = '/Applications/Helium.app/Contents/MacOS/Helium';
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Starts a static server (`bun server.mjs` in dir with PORT=0) and resolves its base URL. */
export async function startServer(dir, env = {}) {
  await mkdir(TMP, { recursive: true });
  const proc = spawn('bun', ['server.mjs'], { cwd: dir, stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, PORT: '0', TMPDIR: TMP, ...env } });
  let err = '';
  proc.stderr.on('data', (d) => { err = (err + d).slice(-4000); });
  const lines = createInterface({ input: proc.stdout })[Symbol.asyncIterator]();
  const { value } = await lines.next();
  const base = value?.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0];
  if (!base) { proc.kill(); throw new Error('server did not report its URL: ' + value + ' ' + err); }
  (async () => { for await (const _ of lines); })();
  return { base, pid: proc.pid, stop: async () => { proc.kill(); await new Promise((r) => proc.once('close', r)); } };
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
  const context = await chromium.launchPersistentContext(profile, { executablePath: helium, headless: true, args, env: { ...process.env, TMPDIR: TMP } });
  let cdp;
  const close = async () => {
    try { cdp?.close(); await context.close(); }
    finally {
      if (seed && !seeded) { try { execFileSync('cp', ['-cR', profile, seed]); } catch { /* best effort */ } }
      await rm(profile, { recursive: true, force: true });
    }
  };
  try {
    const rows = execFileSync('ps', ['-axww', '-o', 'pid=,command='], { encoding: 'utf8' }).split('\n');
    const row = rows.find((l) => l.includes(helium) && l.includes('--user-data-dir=' + profile));
    const pid = Number(row?.trim().split(/\s+/)[0]);
    if (!pid) throw new Error('could not identify the Helium process');
    cdp = await connectCdp(port);
    const initial = context.pages();
    const page = await context.newPage();
    for (const p of initial) await p.close();
    const messages = [];
    page.on('console', (m) => { if (['error', 'warning'].includes(m.type()) && messages.length < 40) messages.push(m.text().slice(0, 300)); });
    page.on('pageerror', (e) => { if (messages.length < 40) messages.push('pageerror: ' + e.message.slice(0, 300)); });
    return { context, page, pid, cdp, messages, profile, close, args };
  } catch (e) { await close(); throw e; }
}
