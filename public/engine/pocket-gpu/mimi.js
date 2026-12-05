// Mimi decoder (Indus Pocket) on WebGPU: streaming blocks of T latent frames for B lanes, all state on the GPU.
// Plan adapted from lab/wgsl-mimi/bench.js (E7, "stream8" best variants); 34 dispatches per block + 1 latent gather.
// Per-block RoPE tables and gather offsets are precomputed so any number of blocks can be encoded into one command buffer.
// Model-specific.
import * as K from './mimi-kernels.js';

const ST = 0x80, CD = 0x8, CS = 0x4, UNIFORM = 0x40;
export const SPF = 1920; // samples per latent frame (24 kHz / 12.5 Hz)
const VARIANTS = {
  naive: { kind: 'naive' },
  't64x64x16r4': { kind: 'tiled', TM: 64, TN: 64, TK: 16, RM: 4 },
  't32x128x16r4': { kind: 'tiled', TM: 32, TN: 128, TK: 16, RM: 4 },
  't64x128x8r8': { kind: 'tiled', TM: 64, TN: 128, TK: 8, RM: 8 },
  't64x64x32r4': { kind: 'tiled', TM: 64, TN: 64, TK: 32, RM: 4 },
};
const BEST = { qkv: 't64x64x16r4', oproj: 't32x128x16r4', lin1: 't64x64x16r4', lin2: 't32x128x16r4', c0: 't32x128x16r4', ct1: 't32x128x16r4', r1a: 't64x64x32r4',
  r1b: 't32x128x16r4', ct2: 't32x128x16r4', r2a: 't64x64x32r4', r2b: 't32x128x16r4', ct3: 't32x128x16r4', r3a: 't32x128x16r4', r3b: 't64x128x8r8', cf: 'naive' };
const baseName = (n) => n.replace(/^l\d\./, '');

function plan({ B, T, ring, layout, variants = BEST, attnQB = 8, slabs = true }) {
  const NT = 16 * T, rows = B * NT, o = (n) => layout[n].offset;
  const v = (n) => VARIANTS[variants[n] ?? variants[baseName(n)] ?? 't64x64x16r4'];
  const sizes = { LAT: B * T * 32, Z: rows * 512, HN: rows * 512, AB: rows * 512, F: rows * 2048, PQ0: B * 512, PQ1: B * 512,
    QKV0: B * 8 * NT * 64 + 2 * B * 8 * ring * 64, QKV1: B * 8 * NT * 64 + 2 * B * 8 * ring * 64,
    X0: B * 512 * (6 + NT), E0: B * 512 * (1 + NT), X1: B * 256 * (2 + 6 * NT), H1: B * 128 * 6 * NT, E1: B * 256 * (1 + 6 * NT),
    X2: B * 128 * (2 + 30 * NT), H2: B * 64 * 30 * NT, E2: B * 128 * (1 + 30 * NT), X3: B * 64 * (2 + 120 * NT), H3: B * 32 * 120 * NT,
    E3: B * 64 * (2 + 120 * NT), PCM: B * 120 * NT };
  const ks = [];
  const add = (name, k, bind) => ks.push({ name, k, bind });
  add('up', K.latentUp({ B, T, stdOff: o('emb_std'), meanOff: o('emb_mean'), qOff: o('q_w'), upOff: o('up_w') }), { W: 'W', LAT: 'LAT', Z: 'Z', PQI: 'PQ0', PQO: 'PQ1' });
  for (const l of [0, 1]) {
    const p = 'l' + l + '.', QKV = 'QKV' + l;
    add(p + 'ln1', K.layerNorm({ rows, gOff: o(p + 'ln1_w'), bOff: o(p + 'ln1_b') }), { W: 'W', X: 'Z', Y: 'HN' });
    add(p + 'qkv', K.linear({ rows, K: 512, M: 1536, wOff: o(p + 'wqkv'), kind: 'qkv', NT, B, ring, variant: v(p + 'qkv') }), { W: 'W', X: 'HN', Y: QKV, U: 'U' });
    add(p + 'attn', K.attention({ B, NT, ring, QB: attnQB }), { QKV, A: 'AB', U: 'U' });
    add(p + 'oproj', K.linear({ rows, K: 512, M: 512, wOff: o(p + 'wo'), kind: 'resid', lsOff: o(p + 'ls1'), variant: v(p + 'oproj') }), { W: 'W', X: 'AB', Y: 'Z' });
    add(p + 'ln2', K.layerNorm({ rows, gOff: o(p + 'ln2_w'), bOff: o(p + 'ln2_b') }), { W: 'W', X: 'Z', Y: 'HN' });
    add(p + 'lin1', K.linear({ rows, K: 512, M: 2048, wOff: o(p + 'w1'), kind: 'gelu', variant: v(p + 'lin1') }), { W: 'W', X: 'HN', Y: 'F' });
    if (l === 0) add(p + 'lin2', K.linear({ rows, K: 2048, M: 512, wOff: o(p + 'w2'), kind: 'resid', lsOff: o(p + 'ls2'), variant: v(p + 'lin2') }), { W: 'W', X: 'F', Y: 'Z' });
    else add(p + 'lin2', K.linear({ rows, K: 2048, M: 512, wOff: o(p + 'w2'), kind: 'resid_cf', lsOff: o(p + 'ls2'), NT, PY: 6, variant: v(p + 'lin2') }), { W: 'W', X: 'F', Y: 'X0', R: 'Z' });
  }
  const cv = (name, a, bind) => add(name, K.conv1d({ B, ...a, wOff: o(name + '_w'), bOff: o(name + '_b'), variant: v(name) }), bind);
  // [buffer, rows, tail columns P, columns after the tail]
  const TAILS = [['X0', B * 512, 6, NT], ['E0', B * 512, 1, NT], ['X1', B * 256, 2, 6 * NT], ['E1', B * 256, 1, 6 * NT],
    ['X2', B * 128, 2, 30 * NT], ['E2', B * 128, 1, 30 * NT], ['X3', B * 64, 2, 120 * NT], ['E3', B * 64, 2, 120 * NT]];
  if (slabs) return planSlabs({ B, NT, rows, ring, sizes, ks, add, cv, TAILS });
  cv('c0', { Cin: 512, Cout: 512, KW: 7, T: NT, PY: 1, eluOut: true }, { W: 'W', X: 'X0', Y: 'E0' });
  cv('ct1', { Cin: 512, Cout: 1536, KW: 2, T: NT, S: 6, PY: 2 }, { W: 'W', X: 'E0', Y: 'X1' });
  cv('r1a', { Cin: 256, Cout: 128, KW: 3, T: 6 * NT, eluIn: true, eluOut: true }, { W: 'W', X: 'X1', Y: 'H1' });
  cv('r1b', { Cin: 128, Cout: 256, KW: 1, T: 6 * NT, PY: 1, res: { P: 2 }, eluOut: true }, { W: 'W', X: 'H1', Y: 'E1', R: 'X1' });
  cv('ct2', { Cin: 256, Cout: 640, KW: 2, T: 6 * NT, S: 5, PY: 2 }, { W: 'W', X: 'E1', Y: 'X2' });
  cv('r2a', { Cin: 128, Cout: 64, KW: 3, T: 30 * NT, eluIn: true, eluOut: true }, { W: 'W', X: 'X2', Y: 'H2' });
  cv('r2b', { Cin: 64, Cout: 128, KW: 1, T: 30 * NT, PY: 1, res: { P: 2 }, eluOut: true }, { W: 'W', X: 'H2', Y: 'E2', R: 'X2' });
  cv('ct3', { Cin: 128, Cout: 256, KW: 2, T: 30 * NT, S: 4, PY: 2 }, { W: 'W', X: 'E2', Y: 'X3' });
  cv('r3a', { Cin: 64, Cout: 32, KW: 3, T: 120 * NT, eluIn: true, eluOut: true }, { W: 'W', X: 'X3', Y: 'H3' });
  cv('r3b', { Cin: 32, Cout: 64, KW: 1, T: 120 * NT, PY: 2, res: { P: 2 }, eluOut: true }, { W: 'W', X: 'H3', Y: 'E3', R: 'X3' });
  cv('cf', { Cin: 64, Cout: 1, KW: 3, T: 120 * NT }, { W: 'W', X: 'E3', Y: 'PCM' });
  for (const [b, rowsC, P, TT] of TAILS) add('tail.' + b, K.tailCopy({ rows: rowsC, P, T: TT }), { BUF: b });
  return { B, T, NT, rows, ring, sizes, ks, alias: {} };
}

/** Conv stack with activations in three slabs by liveness: X0..X3 in one, E0..E3 in another, H1..H3 in the scratch pool.
 *  Each buffer's streaming tail (its last P columns) lives in its own small buffer: loaded into the slab just before the
 *  buffer's producer runs and saved right after its last consumer. Same arithmetic, same order as the in-place tails. */
function planSlabs({ B, NT, rows, ring, sizes, ks, add, cv, TAILS }) {
  const tail = Object.fromEntries(TAILS.map(([b, r, P, TT]) => [b, { r, P, TT }]));
  const io = (b, dir) => add(dir + '.' + b, K.tailIO({ rows: tail[b].r, P: tail[b].P, T: tail[b].TT, dir }), { BUF: b, TAIL: 'T' + b });
  for (const [b, r, P] of TAILS) sizes['T' + b] = r * P;
  // X0's producer (the last transformer linear) is already in the list: load its tail just before it
  const li = ks.findIndex((e) => e.name === 'l1.lin2');
  const lin2 = ks.splice(li, 1)[0];
  io('X0', 'load'); ks.push(lin2);
  io('E0', 'load');
  cv('c0', { Cin: 512, Cout: 512, KW: 7, T: NT, PY: 1, eluOut: true }, { W: 'W', X: 'X0', Y: 'E0' });
  io('X0', 'save'); io('X1', 'load');
  cv('ct1', { Cin: 512, Cout: 1536, KW: 2, T: NT, S: 6, PY: 2 }, { W: 'W', X: 'E0', Y: 'X1' });
  io('E0', 'save');
  cv('r1a', { Cin: 256, Cout: 128, KW: 3, T: 6 * NT, eluIn: true, eluOut: true }, { W: 'W', X: 'X1', Y: 'H1' });
  io('E1', 'load');
  cv('r1b', { Cin: 128, Cout: 256, KW: 1, T: 6 * NT, PY: 1, res: { P: 2 }, eluOut: true }, { W: 'W', X: 'H1', Y: 'E1', R: 'X1' });
  io('X1', 'save'); io('X2', 'load');
  cv('ct2', { Cin: 256, Cout: 640, KW: 2, T: 6 * NT, S: 5, PY: 2 }, { W: 'W', X: 'E1', Y: 'X2' });
  io('E1', 'save');
  cv('r2a', { Cin: 128, Cout: 64, KW: 3, T: 30 * NT, eluIn: true, eluOut: true }, { W: 'W', X: 'X2', Y: 'H2' });
  io('E2', 'load');
  cv('r2b', { Cin: 64, Cout: 128, KW: 1, T: 30 * NT, PY: 1, res: { P: 2 }, eluOut: true }, { W: 'W', X: 'H2', Y: 'E2', R: 'X2' });
  io('X2', 'save'); io('X3', 'load');
  cv('ct3', { Cin: 128, Cout: 256, KW: 2, T: 30 * NT, S: 4, PY: 2 }, { W: 'W', X: 'E2', Y: 'X3' });
  io('E2', 'save');
  cv('r3a', { Cin: 64, Cout: 32, KW: 3, T: 120 * NT, eluIn: true, eluOut: true }, { W: 'W', X: 'X3', Y: 'H3' });
  io('E3', 'load');
  cv('r3b', { Cin: 32, Cout: 64, KW: 1, T: 120 * NT, PY: 2, res: { P: 2 }, eluOut: true }, { W: 'W', X: 'H3', Y: 'E3', R: 'X3' });
  io('X3', 'save');
  cv('cf', { Cin: 64, Cout: 1, KW: 3, T: 120 * NT }, { W: 'W', X: 'E3', Y: 'PCM' });
  io('E3', 'save');
  return { B, T: NT / 16, NT, rows, ring, sizes, ks, alias: { SLAB_X: ['X0', 'X1', 'X2', 'X3'], SLAB_E: ['E0', 'E1', 'E2', 'E3'] } };
}

// latents (step-major history [s][B][32]) -> LAT [B][T][32] for block i (s0 = i * T from a dynamic-offset uniform)
const gatherCode = (B, T) => `
struct Blk { s0: u32, a: u32, b: u32, c: u32 }
@group(0) @binding(0) var<storage, read> SRC: array<f32>;
@group(0) @binding(1) var<storage, read_write> LAT: array<f32>;
@group(1) @binding(0) var<uniform> P: Blk;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x; if (i >= ${B * T * 32}u) { return; }
  let b = i / ${T * 32}u; let t = (i / 32u) % ${T}u; let c = i % 32u;
  LAT[i] = SRC[((P.s0 + t) * ${B}u + b) * 32u + c];
}`;

export class MimiDecoder {
  /** W: GPUBuffer holding the f32 weight blob; layout: name -> { offset (floats) }; freqs: RoPE freqs (32 floats) */
  constructor(gpu, pipes, W, layout, freqs) { this.gpu = gpu; this.pipes = pipes; this.W = W; this.layout = layout; this.freqs = freqs; this.plans = new Map(); }

  /** Plan for B lanes, T frames per block, up to maxFrames frames per lane. sources: { name: GPUBuffer } step-major latent histories. */
  async plan(B, T, maxFrames, sources, tag = '') {
    const key = B + 'x' + T + 'x' + maxFrames + '|' + tag;
    if (this.plans.has(key)) return this.plans.get(key);
    const t0 = performance.now(), gpu = this.gpu, dev = gpu.device, bytes0 = gpu.bytes;
    // KV ring: exactly the positions attention can see (one block of queries + 249 context); indices are taken mod ring.
    const ring = 16 * T + 250 - 1;
    const pl = plan({ B, T, ring, layout: this.layout, slabs: this.slabs !== false });
    const nb = Math.ceil(maxFrames / T);
    const bufs = {};
    // Pure per-block scratch that is fully rewritten before it is read and never bound twice in one dispatch shares one
    // buffer: attention output, MLP hidden, and the three residual-unit hidden layers.
    const POOLED = ['AB', 'F', 'H1', 'H2', 'H3'];
    const pool = gpu.buffer(Math.max(...POOLED.map((k) => pl.sizes[k])) * 4, ST | CD | CS, null, 'mimi.scratch');
    for (const [slab, names] of Object.entries(pl.alias)) { const b = gpu.buffer(Math.max(...names.map((k) => pl.sizes[k])) * 4, ST | CD | CS, null, 'mimi.' + slab); for (const k of names) bufs[k] = b; }
    for (const [k, n] of Object.entries(pl.sizes)) if (!bufs[k]) bufs[k] = POOLED.includes(k) ? pool : gpu.buffer(n * 4, ST | CD | CS, null, 'mimi.' + k);
    bufs.W = this.W;
    // per-block RoPE / position tables (U[0] = p0, then cos/sin per token), 256-aligned slices of one buffer
    const uFloats = 4 + pl.NT * 64, uStride = Math.ceil(uFloats * 4 / 256) * 256;
    const UB = gpu.buffer(nb * uStride, ST | CD, null, 'mimi.U'), u = new Float32Array(nb * uStride / 4);
    for (let i = 0; i < nb; i++) {
      const p0 = i * pl.NT, base = i * uStride / 4;
      u[base] = p0;
      for (let t = 0; t < pl.NT; t++) for (let j = 0; j < 32; j++) {
        const ang = Math.fround(this.freqs[j] * Math.fround(p0 + t));
        u[base + 4 + t * 64 + j] = Math.cos(ang); u[base + 4 + t * 64 + 32 + j] = Math.sin(ang);
      }
    }
    dev.queue.writeBuffer(UB, 0, u);
    const PB = gpu.buffer(nb * 256, UNIFORM | CD, null, 'mimi.blk'), pb = new Uint32Array(nb * 64);
    for (let i = 0; i < nb; i++) pb[i * 64] = i * T;
    dev.queue.writeBuffer(PB, 0, pb);
    const gather = this.pipes.compute(gatherCode(B, T), [['ro', 'rw'], ['ud']], 'mimi.gather');
    const pending = [gather.ready];
    for (const e of pl.ks) { e.entry = this.pipes.compute(e.k.code, 'auto', 'mimi.' + baseName(e.name)); pending.push(e.entry.ready); }
    await Promise.all(pending);
    const bgFor = (e, over = {}, uOff = null) => dev.createBindGroup({ layout: e.entry.pipeline.getBindGroupLayout(0),
      entries: e.k.bindings.map((name, i) => ({ binding: i, resource: name === 'U' ? { buffer: UB, offset: uOff, size: uFloats * 4 } : { buffer: bufs[over[name] ?? e.bind[name]] } })) });
    for (const e of pl.ks) {
      e.usesU = e.k.bindings.includes('U');
      e.bgs = e.usesU ? Array.from({ length: nb }, (_, i) => bgFor(e, {}, i * uStride)) : [bgFor(e)];
      if (e.name === 'up') e.bgAlt = bgFor(e, { PQI: 'PQ1', PQO: 'PQ0' });
    }
    const gatherBgs = Object.fromEntries(Object.entries(sources).map(([n, src]) => [n, dev.createBindGroup({ layout: gather.layouts[0],
      entries: [{ binding: 0, resource: { buffer: src } }, { binding: 1, resource: { buffer: bufs.LAT } }] })]));
    const pGroup = dev.createBindGroup({ layout: gather.layouts[1], entries: [{ binding: 0, resource: { buffer: PB, size: 16 } }] });
    const p = { key, B, T, NT: pl.NT, ring, nb, ks: pl.ks, bufs, UB, PB, gather, gatherBgs, pGroup, blockBytes: pl.sizes.PCM * 4,
      dispatchesPerBlock: pl.ks.length + 1, buildMs: performance.now() - t0, bytes: gpu.bytes - bytes0 };
    this.plans.set(key, p);
    return p;
  }

  /** Zero every streaming state buffer (conv prefixes, quantizer state, KV ring) before a new set of lanes. */
  reset(p, encoder) { for (const b of new Set(Object.values(p.bufs))) if (b !== this.W) encoder.clearBuffer(b); }

  /** Releases a plan's buffers (not the shared weights). */
  free(p) {
    if (!p) return;
    for (const b of new Set([...Object.values(p.bufs), p.UB, p.PB])) if (b !== this.W) this.gpu.free(b);
    this.plans.delete(p.key);
  }

  /** Encodes block i (frames [i*T, (i+1)*T) of every lane) reading latents from sources[src]. */
  encodeBlock(p, pass, i, src) {
    if (i >= p.nb) throw new Error('mimi block ' + i + ' beyond plan (' + p.nb + ')');
    pass.setPipeline(p.gather.pipeline); pass.setBindGroup(0, p.gatherBgs[src]); pass.setBindGroup(1, p.pGroup, [i * 256]);
    pass.dispatchWorkgroups(Math.ceil(p.B * p.T * 32 / 64));
    for (const e of p.ks) {
      pass.setPipeline(e.entry.pipeline);
      pass.setBindGroup(0, e.usesU ? e.bgs[i] : (i & 1) && e.bgAlt ? e.bgAlt : e.bgs[0]);
      pass.dispatchWorkgroups(...e.k.dispatch);
    }
    return p.ks.length + 1;
  }
}
