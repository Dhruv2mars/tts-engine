// Page side of the footprint lab: window.__fp = { install, load, generate, unload, resources }.
// The page holds no model state. One engine worker at a time; policy.linger (ms) releases it after the last request
// (worker terminated, GPU device destroyed); the next request reloads from OPFS and reports reloadMs.
let worker = null, cfg = null, timer = null, seq = 0, loading = null;
const waiters = new Map();
const spawn = () => {
  const w = new Worker('./worker.js', { type: 'module' });
  w.onmessage = ({ data }) => { if (data.log) { console.log('[w]', data.log); return; } const p = waiters.get(data.id); if (!p) return; waiters.delete(data.id); data.error ? p.reject(new Error(data.error)) : p.resolve(data.value); };
  w.onerror = (e) => { for (const p of waiters.values()) p.reject(new Error('worker: ' + (e.message ?? 'crashed'))); waiters.clear(); };
  return w;
};
const call = (w, op, msg = {}) => new Promise((resolve, reject) => { const id = ++seq; waiters.set(id, { resolve, reject }); w.postMessage({ ...msg, op, id }); });
function release() {
  clearTimeout(timer); timer = null;
  if (!worker) return;
  const w = worker; worker = null; loading = null;
  w.postMessage({ op: 'dispose' }); // destroys the GPU device; terminate() then drops the isolate, its heaps and its child workers
  setTimeout(() => w.terminate(), 50);
}
async function ensure() {
  if (worker) return loading;
  worker = spawn();
  const t = performance.now();
  loading = call(worker, 'init', { cfg }).then((info) => ({ ...info, loadMs: performance.now() - t }));
  return loading;
}
const arm = () => { clearTimeout(timer); timer = null; const l = cfg?.policy?.linger; if (l !== undefined && l >= 0) timer = setTimeout(release, l); };
window.__fp = {
  ready: true,
  async install(c) { const w = spawn(); try { return await call(w, 'install', { cfg: c }); } finally { w.terminate(); } },
  async load(c) { release(); cfg = c; const info = await ensure(); arm(); return info; },
  async generate(o) {
    clearTimeout(timer); timer = null;
    const cold = !worker, t = performance.now();
    const info = await ensure();
    const reloadMs = cold ? performance.now() - t : 0;
    const r = await call(worker, 'synth', o);
    arm();
    return { ...r, reloadMs: Math.round(reloadMs), reloadInfo: cold ? info : undefined };
  },
  async unload() { release(); },
  /** probes: spawn a bare worker, then send it raw ops (probeDevice / init / synth / dispose) */
  async probeSpawn(c) { release(); cfg = c; worker = spawn(); return true; },
  async probe(op, msg = {}) { return call(worker, op, msg); },
  async resources() { return worker ? call(worker, 'resources') : { worker: false }; },
  async storage() { const e = await navigator.storage.estimate(); return { usage: e.usage, quota: e.quota }; },
};
