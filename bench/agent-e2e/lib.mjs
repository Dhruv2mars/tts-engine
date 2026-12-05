// Headless Helium launcher for the agent e2e test (approach from the research prototype's bench/lib/browser.mjs):
// a throwaway profile per launch, Playwright driving the Helium binary headless. Never touches a visible window.
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { chromium } from 'playwright-core';

export const helium = process.env.HELIUM ?? '/Applications/Helium.app/Contents/MacOS/Helium';
export const repo = new URL('../../', import.meta.url).pathname;

/** @param {{ gpu?: boolean, args?: string[], downloads?: string }} [o] */
export async function launch({ gpu = true, args = [], downloads } = {}) {
  const profile = await mkdtemp(tmpdir() + '/tts-agent-e2e-');
  // --disable-extensions: Helium bundles uBlock Origin, which reloads open tabs about 2 s after a fresh profile starts.
  const flags = ['--no-first-run', '--no-default-browser-check', '--disable-extensions', '--autoplay-policy=no-user-gesture-required', ...args];
  if (gpu) flags.push('--enable-unsafe-webgpu', '--ignore-gpu-blocklist');
  else flags.push('--disable-webgpu', '--disable-gpu');
  const context = await chromium.launchPersistentContext(profile, {
    executablePath: helium, headless: true, acceptDownloads: true, downloadsPath: downloads, args: flags,
  });
  const initial = context.pages();
  return {
    context, profile,
    /** A fresh tab; the profile's initial tab is closed once another exists. */
    async page() { const p = await context.newPage(); for (const x of initial.splice(0)) await x.close().catch(() => {}); return p; },
    close: async () => { try { await context.close(); } finally { await rm(profile, { recursive: true, force: true }); } },
  };
}

/** goto, then wait until the main frame has not navigated for quietMs: a fresh Helium profile can reload its first page. */
export async function open(page, url, quietMs = 3000) {
  let last = Date.now();
  const on = (f) => { if (f === page.mainFrame()) last = Date.now(); };
  page.on('framenavigated', on);
  try {
    await page.goto(url);
    while (Date.now() - last < quietMs) await new Promise((r) => setTimeout(r, 200));
    await page.waitForLoadState('load');
  } finally { page.off('framenavigated', on); }
}

/** Start a server command that prints its URL; resolves { url, stop }. */
export async function startServer(cmd, args, env = {}) {
  const proc = spawn(cmd, args, { cwd: repo, env: { ...process.env, ...env }, stdio: ['ignore', 'pipe', 'pipe'] });
  const lines = createInterface({ input: proc.stdout });
  const url = await new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new Error(cmd + ' did not print a URL')), 30_000);
    lines.on('line', (l) => { const m = l.replace(/\x1b\[[0-9;]*m/g, '').match(/http:\/\/(?:127\.0\.0\.1|localhost):\d+/); if (m) { clearTimeout(t); resolve(m[0].replace('localhost', '127.0.0.1')); } });
    proc.on('exit', (c) => reject(new Error(cmd + ' exited ' + c)));
  });
  return { url, stop: () => new Promise((r) => { proc.once('exit', r); proc.kill(); }) };
}
