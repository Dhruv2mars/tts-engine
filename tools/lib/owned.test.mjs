// The harnesses own their browser profile and their child processes (tools/lib/owned.mjs):
//   1. two runs on one profile: the second fails fast with "profile busy ... held by pid N", the first is unaffected;
//   2. a browser that fails to launch, and 3. SIGTERM mid-run: afterwards the port is free and no child process remains.
// Each check runs the selftest-shaped harness (tools/lib/test/harness.mjs) and bench/footprint/run.mjs as real processes,
// with every descendant they start recorded while they run.
import { test, expect, afterEach, afterAll, describe } from 'bun:test';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, writeFileSync, chmodSync, rmSync, mkdirSync, symlinkSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { alive, lockProfile, portHolder } from './owned.mjs';

const ROOT = resolve(import.meta.dir, '../..');
const HELIUM = process.env.HELIUM ?? '/Applications/Helium.app/Contents/MacOS/Helium';
const hasHelium = existsSync(HELIUM);
const footprintReady = existsSync(join(ROOT, 'bench/footprint/node_modules/playwright'));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const TMP = mkdtempSync(join(tmpdir(), 'tts-owned-'));
const port = () => 20000 + Math.floor(Math.random() * 20000);
const started = [];

/** pid -> command of root and everything below it right now. */
function tree(root) {
  const rows = execFileSync('ps', ['-axo', 'pid=,ppid=,command='], { encoding: 'utf8' }).trim().split('\n')
    .map((l) => l.trim().match(/^(\d+)\s+(\d+)\s+(.*)$/)).filter(Boolean).map(([, pid, ppid, cmd]) => ({ pid: +pid, ppid: +ppid, cmd }));
  const out = new Map(), todo = [root];
  while (todo.length) { const p = todo.pop(); for (const r of rows) if (r.ppid === p && !out.has(r.pid)) { out.set(r.pid, r.cmd); todo.push(r.pid); } }
  return out;
}

/** Runs a harness, recording every descendant it starts while it runs. */
function run(argv, env = {}) {
  const p = Bun.spawn(['bun', ...argv], { cwd: ROOT, env: { ...process.env, ...env }, stdout: 'pipe', stderr: 'pipe' });
  const h = { p, seen: new Map(), out: '' };
  started.push(h);
  for (const s of [p.stdout, p.stderr]) (async () => { for await (const c of s) h.out += new TextDecoder().decode(c); })();
  const poll = setInterval(() => { try { for (const [k, v] of tree(p.pid)) if (!h.seen.has(k)) h.seen.set(k, v); } catch {} }, 50);
  h.code = p.exited.then(async (c) => { clearInterval(poll); await sleep(100); return c; });
  h.waitFor = async (pred, ms) => { const t = Date.now(); while (!pred(h)) { if (Date.now() - t > ms) throw new Error('timed out; output:\n' + h.out); if (p.exitCode !== null) throw new Error('exited ' + p.exitCode + ':\n' + h.out); await sleep(50); } };
  return h;
}

/** Children of a finished harness that are still alive after a short grace period. */
async function leftovers(h) {
  for (let i = 0; i < 60 && [...h.seen.keys()].some(alive); i++) await sleep(50);
  return [...h.seen].filter(([pid]) => alive(pid)).map(([pid, cmd]) => pid + ' ' + cmd.slice(0, 120));
}

afterAll(() => rmSync(TMP, { recursive: true, force: true }));

afterEach(() => { // never leak what a failing check left behind
  for (const h of started.splice(0)) { try { h.p.kill('SIGKILL'); } catch {} for (const pid of h.seen.keys()) { try { process.kill(pid, 'SIGKILL'); } catch {} } }
});

/** A "browser" that dies at startup, after the server is up. */
function fakeHelium() {
  const f = join(TMP, 'fake-helium');
  writeFileSync(f, '#!/bin/sh\nsleep 1\nexit 1\n');
  chmodSync(f, 0o755);
  return f;
}

/** Another process that holds a profile lock until killed; resolves once it holds it. */
async function holder(profile) {
  const p = Bun.spawn(['bun', '-e', `const { lockProfile } = await import(${JSON.stringify(join(import.meta.dir, 'owned.mjs'))}); lockProfile(${JSON.stringify(profile)}); console.log('held'); setInterval(() => {}, 1000);`], { stdout: 'pipe' });
  started.push({ p, seen: new Map() });
  for await (const c of p.stdout) if (new TextDecoder().decode(c).includes('held')) break;
  return p;
}

describe('lockProfile', () => {
  test('re-entrant in one process; free again after the last release', async () => {
    const profile = join(TMP, 'p-reentrant');
    const a = lockProfile(profile), b = lockProfile(profile + '/.');
    b();
    const other = Bun.spawnSync(['bun', '-e', `(await import(${JSON.stringify(join(import.meta.dir, 'owned.mjs'))})).lockProfile(${JSON.stringify(profile)})`]);
    expect(other.exitCode).not.toBe(0);
    a();
    const again = Bun.spawnSync(['bun', '-e', `(await import(${JSON.stringify(join(import.meta.dir, 'owned.mjs'))})).lockProfile(${JSON.stringify(profile)})`]);
    expect(again.exitCode).toBe(0);
  });
  test('busy while another process holds it, under any spelling of the path; free once that process is killed', async () => {
    const profile = join(TMP, 'p-busy');
    const h = await holder(profile);
    mkdirSync(profile, { recursive: true });
    const link = join(TMP, 'link'), plink = join(TMP, 'p-busy-link'), dangling = join(TMP, 'p-dangling-link');
    symlinkSync(TMP, link);
    symlinkSync(profile, plink);
    rmSync(profile, { recursive: true }); // as after --fresh
    symlinkSync(profile, dangling);
    // a relative link inside a symlinked directory: read from its physical parent (deep/real), not the logical one
    mkdirSync(join(TMP, 'deep/real'), { recursive: true });
    symlinkSync(join(TMP, 'deep/real'), join(TMP, 'rlink'));
    symlinkSync('../../p-busy', join(TMP, 'deep/real/alias'));
    // and .. after a symlinked directory inside the link target: jump/.. is deep, not TMP
    symlinkSync(join(TMP, 'deep/real'), join(TMP, 'jump'));
    symlinkSync('../../jump/../../p-busy', join(TMP, 'deep/real/alias2'));
    for (const spelling of [profile, profile + '/', profile + '/.', join(link, 'p-busy'), plink, dangling, join(TMP, 'rlink/alias'), join(TMP, 'rlink/alias2')]) {
      expect(() => lockProfile(spelling)).toThrow('is held by pid ' + h.pid);
    }
    h.kill('SIGKILL'); // no cleanup runs: the kernel drops the lock
    await h.exited;
    lockProfile(profile)();
  });
});

describe.skipIf(!hasHelium)('selftest-shaped harness', () => {
  test('1. a second run on the same profile fails fast; the first is unaffected', async () => {
    const profile = join(TMP, 'shared-profile'), pa = port(), pb = port();
    const a = run(['tools/lib/test/harness.mjs', '--profile=' + profile, '--port=' + pa, '--hold=5000']);
    await a.waitFor((h) => h.out.includes('ready'), 60000);
    const t0 = Date.now();
    const b = run(['tools/lib/test/harness.mjs', '--profile=' + profile, '--port=' + pb, '--fresh']);
    expect(await b.code).not.toBe(0);
    expect(Date.now() - t0).toBeLessThan(3000);
    expect(b.out).toContain('profile busy: ' + profile + ' is held by pid ' + a.p.pid);
    expect(existsSync(profile)).toBe(true); // --fresh did not delete a profile in use
    expect(await a.code).toBe(0);
    expect(a.out).toContain('alive 2');
    expect(await leftovers(a)).toEqual([]);
    expect(await leftovers(b)).toEqual([]);
    expect(portHolder(pa)).toBe('');
    expect(portHolder(pb)).toBe('');
  }, 90000);

  test('2. browser launch fails: server stopped, port free, no children left', async () => {
    const p = port();
    const h = run(['tools/lib/test/harness.mjs', '--profile=' + join(TMP, 'p-fail'), '--port=' + p], { HELIUM: fakeHelium() });
    expect(await h.code).not.toBe(0);
    expect([...h.seen.values()].some((c) => c.includes('server.mjs'))).toBe(true);
    expect(await leftovers(h)).toEqual([]);
    expect(portHolder(p)).toBe('');
  }, 60000);

  test('3. SIGTERM mid-run: exits 143, port free, no children left', async () => {
    const p = port();
    const h = run(['tools/lib/test/harness.mjs', '--profile=' + join(TMP, 'p-term'), '--port=' + p, '--hold=60000']);
    await h.waitFor((x) => x.out.includes('ready'), 60000);
    expect([...h.seen.values()].some((c) => c.includes('Helium'))).toBe(true);
    h.p.kill('SIGTERM');
    expect(await h.code).toBe(143);
    expect(await leftovers(h)).toEqual([]);
    expect(portHolder(p)).toBe('');
  }, 90000);
});

describe.skipIf(!hasHelium || !footprintReady)('bench/footprint/run.mjs', () => {
  const argv = ['bench/footprint/run.mjs', '--target=host', '--label=owned-test', '--gens=0', '--idle=1', '--settle=30'];
  const env = { PROTO_APP: TMP }; // required at import, unused by --target=host
  test('2. browser launch fails: server stopped, no children left', async () => {
    const h = run(argv, { ...env, HELIUM: fakeHelium() });
    expect(await h.code).not.toBe(0);
    expect([...h.seen.values()].some((c) => c.includes('server.mjs'))).toBe(true);
    expect(await leftovers(h)).toEqual([]);
  }, 60000);

  for (const [sig, code] of [['SIGTERM', 143], ['SIGINT', 130]]) test('3. ' + sig + ' mid-run: exits ' + code + ', server, sampler, browser and temporary profile gone', async () => {
    const before = new Set(readdirSync(join(ROOT, 'bench/footprint/.tmp')).filter((n) => n.startsWith('helium-')));
    const h = run(argv, env);
    await h.waitFor((x) => [...x.seen.values()].some((c) => /\.bin\/tree \d+ \d+$/.test(c)), 60000); // the running sampler, not its clang build
    h.p.kill(sig);
    expect(await h.code).toBe(code);
    expect(await leftovers(h)).toEqual([]);
    expect(readdirSync(join(ROOT, 'bench/footprint/.tmp')).filter((n) => n.startsWith('helium-') && !before.has(n))).toEqual([]);
  }, 90000);
});
