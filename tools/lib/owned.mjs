// Run ownership for the harnesses (tools/selftest.mjs, bench/footprint/run.mjs): an exclusive lock per browser profile,
// and one cleanup path for every process a run starts, taken on a normal end, a startup failure, SIGINT, SIGTERM and SIGHUP.
// Why: parallel runs on one persistent Helium profile collided ("Failed to create a ProcessSingleton"), and failed or
// interrupted runs left their server, sampler or browser alive, holding ports and profiles for the next run.
import { execFileSync } from 'node:child_process';
import { dlopen, FFIType } from 'bun:ffi';
import { closeSync, constants, ftruncateSync, lstatSync, mkdirSync, openSync, readFileSync, readlinkSync, realpathSync, writeSync } from 'node:fs';
import { constants as os } from 'node:os';
import { basename, dirname, isAbsolute, join, resolve } from 'node:path';

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
/** True while pid exists (EPERM: it exists but belongs to someone else). */
export const alive = (pid) => { try { process.kill(pid, 0); return true; } catch (e) { return e.code === 'EPERM'; } };
/** pid, or a process group it led (a detached browser's helpers can outlive it), is still there. */
const groupAlive = (pid) => alive(pid) || alive(-pid);

export class ProfileBusyError extends Error {
  constructor(profile, holder) {
    super('profile busy: ' + profile + ' is held by pid ' + holder.pid + (holder.cmd ? ' (' + holder.cmd + ')' : '') + '; wait for that run or stop it');
    this.name = 'ProfileBusyError';
    this.pid = holder.pid;
  }
}

const LOCK_EX = 2, LOCK_NB = 4;
let flock;
const locks = new Map(); // lock path -> { fd, count }

/** Takes the exclusive lock of a browser profile directory: an OS lock (flock) on `<profile>.lock` next to it, so --fresh
 *  can delete the profile while holding it, and the kernel releases it when the holder exits, however it exits. Throws
 *  ProfileBusyError at once while another process holds it. Re-entrant within one process; returns release(). */
export function lockProfile(profile) {
  // one lock however the path is spelled: relative, trailing /., a symlinked parent, or the profile itself a symlink
  // (followed by hand, so a dangling one and a profile that --fresh just deleted resolve the same way)
  // (followed hop by hop from the physical parent, as the kernel reads a relative link)
  // .. stays as written until realpath resolves the parent (resolve() would collapse it lexically, across symlinks)
  const physical = (p) => { try { return join(realpathSync.native(dirname(p)), basename(p)); } catch { return resolve(p); } }; // .native: JS realpath also collapses .. lexically
  const under = (dir, p) => (isAbsolute(p) ? p : dir + '/' + p);
  let abs = physical(under(process.cwd(), profile));
  for (let i = 0; i < 16; i++) { try { if (!lstatSync(abs).isSymbolicLink()) break; } catch { break; } abs = physical(under(dirname(abs), readlinkSync(abs))); }
  mkdirSync(dirname(abs), { recursive: true });
  const path = physical(abs) + '.lock';
  let l = locks.get(path);
  if (!l) {
    flock ??= dlopen(process.platform === 'darwin' ? '/usr/lib/libSystem.B.dylib' : 'libc.so.6', { flock: { args: [FFIType.i32, FFIType.i32], returns: FFIType.i32 } }).symbols.flock;
    const fd = openSync(path, constants.O_RDWR | constants.O_CREAT | constants.O_NOFOLLOW, 0o644);
    if (flock(fd, LOCK_EX | LOCK_NB) !== 0) {
      closeSync(fd);
      throw new ProfileBusyError(profile, holderOf(path));
    }
    try {
      ftruncateSync(fd);
      writeSync(fd, JSON.stringify({ pid: process.pid, cmd: process.argv.slice(1).join(' ').slice(0, 200), since: new Date().toISOString() }), 0);
    } catch (e) { closeSync(fd); throw e; }
    locks.set(path, l = { fd, count: 0 });
  }
  l.count++;
  // clear our record while still holding the lock, so it never names us to the next holder's contenders; closing releases it
  return once(() => { if (--l.count === 0) { locks.delete(path); try { ftruncateSync(l.fd); } catch {} closeSync(l.fd); } });
}

/** The live process named in a held lock file. A holder writes its record just after taking the lock, so wait briefly for it. */
function holderOf(path) {
  for (let t = Date.now(); Date.now() - t < 500; Bun.sleepSync(10)) {
    try { const h = JSON.parse(readFileSync(path, 'utf8')); if (h.pid && alive(h.pid)) return h; } catch {}
  }
  return { pid: 'unknown' };
}

const once = (fn) => { let done = false; return () => { if (!done) { done = true; fn(); } }; };

const owned = []; // newest last: { pid, stop, run, done }
const killGroup = (pid, sig) => {
  try { process.kill(-pid, sig); } catch {} // the process group it leads (Playwright starts browsers detached), if any
  try { process.kill(pid, sig); } catch {}
};

/** Registers a process this run started (pid, graceful stop) and returns the one function that stops it: stop() with a
 *  deadline, then SIGTERM and SIGKILL to the pid (and the process group it leads) while it is still there. Idempotent;
 *  use the returned function in place of the raw stop so a later cleanup() does not stop it twice. */
export function own(pid, stop = null, { graceMs = 5000 } = {}) {
  exitHooks();
  const it = { pid, stop, done: null };
  it.run = () => it.done ??= (async () => {
    try {
      if (it.stop) {
        let timer;
        await Promise.race([Promise.resolve().then(it.stop).catch(() => {}), new Promise((r) => { timer = setTimeout(r, graceMs); })]);
        clearTimeout(timer);
      }
      if (it.pid) {
        if (groupAlive(it.pid)) killGroup(it.pid, 'SIGTERM');
        for (let i = 0; i < 40 && groupAlive(it.pid); i++) await sleep(50);
        if (groupAlive(it.pid)) killGroup(it.pid, 'SIGKILL');
      }
    } finally { const i = owned.indexOf(it); if (i >= 0) owned.splice(i, 1); }
  })();
  owned.push(it);
  return it.run;
}

/** Stops everything still owned, newest first (browser before sampler before server). */
export async function cleanup() { while (owned.length) await owned[owned.length - 1].run(); }

/** pid of the browser this process started on a profile: a direct child whose --user-data-dir is exactly that profile, or 0. */
export function browserPid(profile) {
  const arg = ' --user-data-dir=' + profile + ' ';
  for (const l of execFileSync('ps', ['-axww', '-o', 'pid=,ppid=,command='], { encoding: 'utf8' }).split('\n')) {
    const m = l.trim().match(/^(\d+)\s+(\d+)\s+(.*)$/);
    if (m && +m[2] === process.pid && (m[3] + ' ').includes(arg)) return +m[1];
  }
  return 0;
}

/** A description of whoever listens on a TCP port, for "port in use" errors, or ''. */
export function portHolder(port) {
  try { return execFileSync('lsof', ['-nP', '-iTCP:' + port, '-sTCP:LISTEN', '-Fpc'], { encoding: 'utf8' }).split('\n').filter((l) => /^[pc]/.test(l)).map((l) => (l[0] === 'p' ? 'pid ' : '') + l.slice(1)).join(' '); } catch { return ''; }
}

let hooked = false;
function exitHooks() {
  if (hooked) return;
  hooked = true;
  let signalled = 0;
  for (const sig of ['SIGINT', 'SIGTERM', 'SIGHUP']) {
    process.on(sig, () => {
      const code = 128 + os.signals[sig];
      if (signalled++) { killAll(); process.exit(code); } // a second signal: no more waiting
      console.error(sig + ': stopping ' + owned.length + ' owned process(es)');
      cleanup().finally(() => process.exit(code));
    });
  }
  process.on('exit', killAll); // profile locks need nothing here: the kernel drops them with the process
}
/** Last resort at exit (process.exit, an uncaught error): SIGKILL whatever is still owned, synchronously. */
function killAll() { for (const it of owned) if (it.pid && groupAlive(it.pid)) killGroup(it.pid, 'SIGKILL'); }
