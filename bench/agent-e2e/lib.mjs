// Headless Helium launcher for the agent e2e test. Adapted from app/bench/lib/browser.mjs + runtime.mjs.
import { mkdtemp, rm, mkdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';

export const helium = process.env.HELIUM ?? '/Applications/Helium.app/Contents/MacOS/Helium';
// tts-engine has no dependencies; reuse the Playwright already installed for the probe app.
export const PLAYWRIGHT = fileURLToPath(new URL('../../../app/node_modules/playwright/index.mjs', import.meta.url));
const { chromium } = await import(PLAYWRIGHT);

/**
 * Launch headless Helium on a throwaway profile.
 * @param {{ gpu?: boolean, args?: string[], downloads?: string }} [o]
 */
export async function launch({ gpu = true, args = [], downloads } = {}) {
  const profile = await mkdtemp(tmpdir() + '/tts-agent-e2e-');
  const flags = ['--no-first-run', '--no-default-browser-check', ...args];
  if (gpu) flags.push('--enable-unsafe-webgpu', '--ignore-gpu-blocklist');
  else flags.push('--disable-webgpu', '--disable-gpu');
  const context = await chromium.launchPersistentContext(profile, {
    executablePath: helium, headless: true, acceptDownloads: true, downloadsPath: downloads, args: flags,
  });
  for (const p of context.pages()) await p.close().catch(() => {});
  return { context, profile, close: async () => { try { await context.close(); } finally { await rm(profile, { recursive: true, force: true }); } } };
}
