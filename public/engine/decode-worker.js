// Generic streaming decoder host (its own ORT instance and thread pool). The model module exports
// createDecoder(ort, bytes, opts) -> { session, frameSize, samplesPerFrame, axes, initState(), run(latents, B, T, states) }.
// Streams that have decoded the same number of frames share one batched call (their states line up).
import { takeLanes, joinLanes } from './tensors.js';
import { wasmHeapBytes } from './wasm-mem.js';

let ort, dec, busy = false;
const streams = new Map();
const now = () => performance.timeOrigin + performance.now();
const yieldTask = () => new Promise((r) => { const c = new MessageChannel(); c.port1.onmessage = () => r(); c.port2.postMessage(0); });
const want = (s) => (s.decoded ? s.block : s.firstBlock);

self.onmessage = async ({ data }) => {
  try {
    if (data.op === 'init') {
      ort = await import(data.ortUrl);
      ort.env.wasm.wasmPaths = data.wasmPaths;
      if (data.wasmBinary) ort.env.wasm.wasmBinary = data.wasmBinary; // shared by the page's worker: no second download
      ort.env.wasm.numThreads = self.crossOriginIsolated ? data.threads : 1;
      ort.env.wasm.proxy = false;
      dec = await (await import(data.module)).createDecoder(ort, data.bytes, data.opts);
      self.postMessage({ req: data.req, value: { threads: ort.env.wasm.numThreads } });
    } else if (data.op === 'frames') {
      for (const it of data.items) {
        let s = streams.get(it.id);
        if (!s) streams.set(it.id, (s = { id: it.id, block: it.block, firstBlock: it.firstBlock, q: [], pending: 0, decoded: 0, ended: false, group: null, lane: 0 }));
        if (it.data.length) { s.q.push(it.data); s.pending += it.data.length / dec.frameSize; }
        s.ended ||= it.end;
      }
      drain();
    } else if (data.op === 'memory') {
      self.postMessage({ req: data.req, value: wasmHeapBytes() });
    } else if (data.op === 'drop') {
      for (const id of data.ids) streams.delete(id);
    } else if (data.op === 'run') {
      // Raw graph call, used by the teacher-forced fixture check.
      const feeds = Object.fromEntries(Object.entries(data.feeds).map(([k, v]) => [k, new ort.Tensor(v.type, v.data, v.dims)]));
      const out = await dec.session.run(feeds);
      self.postMessage({ req: data.req, value: Object.fromEntries(Object.entries(out).map(([k, t]) => [k, { type: t.type, data: t.data, dims: t.dims }])) });
    }
  } catch (e) {
    self.postMessage(data.req ? { req: data.req, error: String(e?.message ?? e) } : { op: 'error', error: String(e?.message ?? e) });
  }
};

async function drain() {
  if (busy) return;
  busy = true;
  try {
    for (let call; (call = pick()); await yieldTask()) await decode(call);
  } catch (e) {
    self.postMessage({ op: 'error', error: String(e?.message ?? e) });
  } finally { busy = false; }
}

function pick() {
  for (const s of streams.values()) {
    if (s.ended && !s.pending) { streams.delete(s.id); self.postMessage({ op: 'pcm', id: s.id, pcm: new Float32Array(0), frames: 0, end: true, at: now(), runMs: 0 }); }
  }
  const ready = [...streams.values()].filter((s) => s.pending >= want(s) || s.ended);
  if (!ready.length) return null;
  const lead = ready.reduce((a, b) => (a.id < b.id ? a : b));
  let members = ready.filter((s) => s.decoded === lead.decoded && want(s) === want(lead));
  const T = Math.min(want(lead), Math.max(...members.map((s) => s.pending)));
  members = members.filter((s) => s.pending >= T || s.ended);
  return { members, T };
}

function takeFrames(s, k, out, offset) {
  let need = k * dec.frameSize;
  while (need) {
    const head = s.q[0], n = Math.min(need, head.length);
    out.set(head.subarray(0, n), offset);
    offset += n; need -= n;
    if (n === head.length) s.q.shift(); else s.q[0] = head.subarray(n);
  }
  s.pending -= k;
}

// Batched state for exactly these members, reusing the previous call's tensors when the group is unchanged.
function gather(members) {
  const g = members[0].group;
  if (g && g.ids.length === members.length && members.every((s, b) => s.group === g && s.lane === b)) return g;
  const parts = members.map((s) => (s.group ? s.group.states.map((t, i) => takeLanes(t.data, t.dims, dec.axes[i], [s.lane])) : dec.initState()));
  const group = { ids: members.map((s) => s.id), states: parts[0].map((_, i) => joinLanes(parts.map((p) => p[i]), dec.axes[i])) };
  members.forEach((s, b) => { s.group = group; s.lane = b; });
  return group;
}

async function decode({ members, T }) {
  const B = members.length, F = dec.frameSize, spf = dec.samplesPerFrame;
  const latents = new Float32Array(B * T * F); // short, ended lanes are end-padded with zeros
  const taken = members.map((s, b) => { const k = Math.min(T, s.pending); takeFrames(s, k, latents, b * T * F); return k; });
  const group = gather(members);
  const t = performance.now();
  const out = await dec.run(latents, B, T, group.states);
  const runMs = performance.now() - t, at = now();
  group.states = out.states;
  members.forEach((s, b) => {
    s.decoded += taken[b];
    const end = s.ended && !s.pending;
    const pcm = out.pcm.slice(b * T * spf, (b * T + taken[b]) * spf);
    if (end) streams.delete(s.id);
    self.postMessage({ op: 'pcm', id: s.id, pcm, frames: taken[b], end, at, runMs: runMs / B, batch: B, T }, [pcm.buffer]);
  });
}
