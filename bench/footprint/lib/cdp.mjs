// Minimal flat-session CDP client over the browser's DevTools WebSocket (Helium launched with --remote-debugging-port).
// Playwright keeps its own pipe; this second connection reaches every target (page, dedicated and nested workers).
export async function connectCdp(port) {
  let info;
  for (let i = 0; i < 100 && !info; i++) {
    try { info = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json(); } catch { await new Promise((r) => setTimeout(r, 100)); }
  }
  if (!info) throw new Error('no DevTools endpoint on port ' + port);
  const ws = new WebSocket(info.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  let seq = 0;
  const waiters = new Map(), listeners = new Set();
  ws.onmessage = ({ data }) => {
    const m = JSON.parse(data);
    if (m.id && waiters.has(m.id)) { const w = waiters.get(m.id); waiters.delete(m.id); m.error ? w.reject(new Error(m.error.message + ' ' + (m.error.data ?? ''))) : w.resolve(m.result); }
    else if (m.method) for (const l of listeners) l(m);
  };
  const send = (method, params = {}, sessionId, timeoutMs = 120000) => new Promise((resolve, reject) => {
    const id = ++seq;
    const t = setTimeout(() => { waiters.delete(id); reject(new Error(method + ' timed out')); }, timeoutMs);
    waiters.set(id, { resolve: (v) => { clearTimeout(t); resolve(v); }, reject: (e) => { clearTimeout(t); reject(e); } });
    ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
  });
  const on = (fn) => { listeners.add(fn); return () => listeners.delete(fn); };
  const close = () => { try { ws.close(); } catch {} };
  return { send, on, close, info };
}

/** Attach to every page and worker target (recursively, via auto-attach) and return [{ sessionId, type, url, targetId }]. */
export async function attachAll(cdp) {
  const sessions = new Map();
  const off = cdp.on((m) => {
    if (m.method === 'Target.attachedToTarget') {
      const { sessionId, targetInfo } = m.params;
      sessions.set(sessionId, { sessionId, type: targetInfo.type, url: targetInfo.url, targetId: targetInfo.targetId });
      cdp.send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: false, flatten: true }, sessionId).catch(() => {});
      cdp.send('Runtime.runIfWaitingForDebugger', {}, sessionId).catch(() => {});
    }
    if (m.method === 'Target.detachedFromTarget') sessions.delete(m.params.sessionId);
  });
  const { targetInfos } = await cdp.send('Target.getTargets');
  for (const t of targetInfos) {
    if (!['page', 'worker', 'service_worker', 'shared_worker'].includes(t.type) || t.url.startsWith('chrome') || t.url.startsWith('devtools')) continue;
    if (/ort-wasm|pthread/.test(t.url)) continue;
    try {
      const { sessionId } = await cdp.send('Target.attachToTarget', { targetId: t.targetId, flatten: true }, undefined, 5000);
      sessions.set(sessionId, { sessionId, type: t.type, url: t.url, targetId: t.targetId });
      await cdp.send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: false, flatten: true }, sessionId, 5000).catch(() => {});
    } catch { /* busy or gone */ }
  }
  await new Promise((r) => setTimeout(r, 300));
  return { list: () => [...sessions.values()], detach: async () => { off(); for (const s of sessions.values()) await cdp.send('Target.detachFromTarget', { sessionId: s.sessionId }).catch(() => {}); } };
}

/** V8 heap usage per JS context (page and every worker): used/total heap, embedder heap, ArrayBuffer backing stores. */
export async function heapUsage(cdp, { gc = false, budgetMs = 20000 } = {}) {
  const a = await attachAll(cdp);
  const out = [], t0 = Date.now();
  try {
    for (const s of a.list()) {
      // WASM pthread workers (onnxruntime's thread pool) block in Atomics.wait and never answer: skip them.
      if (/ort-wasm|pthread/.test(s.url) || Date.now() - t0 > budgetMs) { out.push({ type: s.type, url: s.url.replace(/^https?:\/\/[^/]+/, ''), skipped: true }); continue; }
      try {
        if (gc) await cdp.send('HeapProfiler.collectGarbage', {}, s.sessionId, 5000);
        const h = await cdp.send('Runtime.getHeapUsage', {}, s.sessionId, 5000);
        out.push({ type: s.type, url: s.url.replace(/^https?:\/\/[^/]+/, ''), ...h });
      } catch (e) { out.push({ type: s.type, url: s.url, error: e.message }); }
    }
  } finally { await a.detach(); }
  return out;
}

/** Chrome memory-infra detailed dump: per process, allocator totals (malloc, partition_alloc, v8, gpu, shared_memory ...). */
export async function memoryInfra(cdp, { minBytes = 1 << 20, depth = 4 } = {}) {
  const events = [];
  const off = cdp.on((m) => { if (m.method === 'Tracing.dataCollected') events.push(...m.params.value); });
  const complete = new Promise((r) => { const o = cdp.on((m) => { if (m.method === 'Tracing.tracingComplete') { o(); r(m.params); } }); });
  await cdp.send('Tracing.start', { traceConfig: { includedCategories: ['disabled-by-default-memory-infra'], memoryDumpConfig: { triggers: [] } }, transferMode: 'ReportEvents' });
  let ok = false;
  try { ok = (await cdp.send('Tracing.requestMemoryDump', { deterministic: true, levelOfDetail: 'detailed' }, undefined, 60000)).success; }
  finally { await cdp.send('Tracing.end'); await complete; off(); }
  const procs = {};
  for (const e of events) {
    if (e.ph !== 'v' || !e.args?.dumps) continue;
    const d = e.args.dumps, p = (procs[e.pid] ??= { pid: e.pid, allocators: {} });
    if (d.process_totals) for (const [k, v] of Object.entries(d.process_totals)) p[k] = typeof v === 'string' ? parseInt(v, 16) : v;
    for (const [name, a] of Object.entries(d.allocators ?? {})) {
      if (name.split('/').length > depth) continue;
      const size = a.attrs?.size ? parseInt(a.attrs.size.value, 16) : null;
      const eff = a.attrs?.effective_size ? parseInt(a.attrs.effective_size.value, 16) : null;
      if ((size ?? 0) >= minBytes || (eff ?? 0) >= minBytes) p.allocators[name] = { size, ...(eff !== null && eff !== size ? { effective: eff } : {}) };
    }
  }
  return { ok, processes: Object.values(procs) };
}
