// Indus Pocket (inaya-v2) autoregressive step on WebGPU: flow_main (int8 weights, static KV cache written in place) +
// flow_one_step (f32), fixed batch B, no ONNX Runtime. Program builder adapted from lab/wgsl-loop/loop.js (E5);
// buffers, pipelines and bind groups come from gpucore. Model-specific.
import { linearKN, rownorm, attend, attendSplit, attnCombine } from './loop-kernels.js';

export const VOICE = 70, DIM = 1024, LAT = 32, H = 16, HD = 64, FD = 512, MODN = 10240;
export const TMAX = 64, MAXS = 280, CAP = VOICE + TMAX + MAXS + 2; // 416 KV slots per lane
const S = 0x80, CD = 0x8, CS = 0x4, UNIFORM = 0x40;

export class PocketLoop {
  /** W: { name: GPUBuffer } loop weights; freqs: RoPE freqs (32); voice[l][kv]: Float32Array [H][70][64] */
  constructor(gpu, pipes, W, freqs, voice) { this.gpu = gpu; this.pipes = pipes; this.W = W; this.freqs = freqs; this.voice = voice; this.programs = new Map(); }

  async program(B, cfg = {}) {
    const key = B + JSON.stringify(cfg);
    if (this.programs.has(key)) return this.programs.get(key);
    const t0 = performance.now(), bytes0 = this.gpu.bytes, gpu = this.gpu, dev = gpu.device, pipes = this.pipes, W = this.W;
    const f = (n, label) => gpu.buffer(n * 4, S | CD | CS, null, label);
    const A = { X: f(B * DIM), Hb: f(B * DIM), Q: f(B * DIM), ATT: f(B * DIM), FF: f(B * 4096), COND: f(B * DIM), YS: f(B * FD), MDL: f(B * MODN),
      XF: f(B * FD), FH: f(B * FD), FH2: f(B * FD), SEQ: f(B * LAT), CH: f(MAXS * B * DIM, 'cond-history'), EH: f(MAXS * B, 'eos-history'), LH: f(MAXS * B * LAT, 'latent-history'),
      NOISE: f(MAXS * B * LAT), REF: f(MAXS * B * LAT, 'teacher-latents'), EMB: f(TMAX * B * DIM), PO: f(B * H * 16 * HD), PML: f(B * H * 16 * 2), LANES: f(B * 4 + 4), ROPE: f(2 * CAP * 32) };
    const KC = [], VC = [];
    for (let l = 0; l < 6; l++) { KC.push(f(B * H * CAP * HD, 'k' + l)); VC.push(f(B * H * CAP * HD, 'v' + l)); }
    // voice prefix into slots [0, 70) of every lane (never overwritten: positions start at 70)
    for (let l = 0; l < 6; l++) for (const [kv, buf] of [[0, KC[l]], [1, VC[l]]]) {
      const v = this.voice[l][kv];
      for (let b = 0; b < B; b++) for (let h = 0; h < H; h++) dev.queue.writeBuffer(buf, ((b * H + h) * CAP) * HD * 4, v, h * VOICE * HD, VOICE * HD);
    }
    // RoPE tables (graph: angle = f32(pos) * freqs (f32), then Cos/Sin)
    const cos = new Float32Array(CAP * 32), sin = new Float32Array(CAP * 32);
    for (let p = 0; p < CAP; p++) for (let i = 0; i < 32; i++) { const a = Math.fround(p * this.freqs[i]); cos[p * 32 + i] = Math.cos(a); sin[p * 32 + i] = Math.sin(a); }
    dev.queue.writeBuffer(A.ROPE, 0, cos); dev.queue.writeBuffer(A.ROPE, CAP * 32 * 4, sin);
    const U = gpu.buffer((TMAX + MAXS) * 256, UNIFORM | CD, null, 'step-uniforms');
    const uLayout = pipes.layout(['ud']);
    const uGroup = dev.createBindGroup({ layout: uLayout, entries: [{ binding: 0, resource: { buffer: U, size: 16 } }] });
    const pending = [];
    const ops = (list, tpl, label, buffers) => {
      const kinds = tpl.bindings.map((k) => (k === 'rw' ? 'rw' : 'ro'));
      const entry = pipes.compute(tpl.code, [kinds, ['ud']], label.replace(/^l\d\./, '').replace(/^f\.r\d\./, 'f.r.'));
      pending.push(entry.ready);
      const bg = dev.createBindGroup({ layout: entry.layouts[0], entries: tpl.names.map((n, i) => {
        const buf = n === 'ctrl' ? A.LANES : buffers[n]; if (!buf) throw new Error(label + ': no buffer for ' + n); return { binding: i, resource: { buffer: buf } }; }) });
      list.push({ entry, bg, wg: tpl.wg, label });
    };
    const T = { qkv: { R: 2, KS: 8 }, out: { R: 2, KS: 8 }, ff1: { R: 4, KS: 4 }, ff2: { R: 2, KS: 8 }, cond: { R: 1, KS: 8 }, ada: { R: 4, KS: 4 }, m0: { R: 1, KS: 8 }, m2: { R: 1, KS: 8 }, fin: { R: 1, KS: 8 }, ...(cfg.tile ?? {}) };
    const g = (o) => linearKN({ B, ...o });
    const wgMem = dev.limits.maxComputeWorkgroupStorageSize;
    const fuse = (K, t) => cfg.lnFuse === true && (B * K + 32 * t.KS * B) * 4 + 64 <= wgMem;
    const main = [];
    for (let l = 0; l < 6; l++) {
      const p = 'l' + l + '.';
      const qkvBufs = { w: W[p + 'in_proj.qkn'], sc: W[p + 'in_proj.s'], out: A.Q, kc: KC[l], vc: VC[l], rope: A.ROPE };
      if (l === 0) {
        ops(main, rownorm({ D: DIM, B, eps: 1e-5, pro: 'embed' }), p + 'ln1+embed', { x: A.X, lw: W[p + 'ln1.w'], lb: W[p + 'ln1.b'], out: A.Hb,
          wi: W['input_linear.w'], bos: W.bos, seq: A.SEQ, tref: A.REF, emb: A.EMB });
        ops(main, g({ K: DIM, N: 3 * DIM, wtype: 'i8', epi: 'qkv', CAP, ...T.qkv }), p + 'qkv+rope+kv', { x: A.Hb, ...qkvBufs });
      } else if (fuse(DIM, T.qkv)) {
        ops(main, g({ K: DIM, N: 3 * DIM, wtype: 'i8', epi: 'qkv', CAP, ...T.qkv, ln: { eps: 1e-5, affine: true } }), p + 'ln1+qkv+rope+kv', { x: A.X, lw: W[p + 'ln1.w'], lb: W[p + 'ln1.b'], ...qkvBufs });
      } else {
        ops(main, rownorm({ D: DIM, B, eps: 1e-5 }), p + 'ln', { x: A.X, lw: W[p + 'ln1.w'], lb: W[p + 'ln1.b'], out: A.Hb });
        ops(main, g({ K: DIM, N: 3 * DIM, wtype: 'i8', epi: 'qkv', CAP, ...T.qkv }), p + 'qkv+rope+kv', { x: A.Hb, ...qkvBufs });
      }
      if ((cfg.attnS ?? 4) > 1) {
        ops(main, attendSplit({ B, CAP, S: cfg.attnS ?? 4, U: cfg.attnU ?? 4 }), p + 'attn.split', { q: A.Q, kc: KC[l], vc: VC[l], po: A.PO, pml: A.PML });
        ops(main, attnCombine({ B, S: cfg.attnS ?? 4 }), p + 'attn.combine', { po: A.PO, pml: A.PML, out: A.ATT });
      } else ops(main, attend({ B, CAP, T: cfg.attnT ?? 64, U: cfg.attnU ?? 8 }), p + 'attn', { q: A.Q, kc: KC[l], vc: VC[l], out: A.ATT });
      ops(main, g({ K: DIM, N: DIM, wtype: 'i8', epi: 'res', ...T.out }), p + 'out_proj+res', { x: A.ATT, w: W[p + 'out_proj.qkn'], sc: W[p + 'out_proj.s'], out: A.X });
      if (fuse(DIM, T.ff1)) ops(main, g({ K: DIM, N: 4096, wtype: 'i8', epi: 'gelu', ...T.ff1, ln: { eps: 1e-5, affine: true } }), p + 'ln2+ff1+gelu', { x: A.X, lw: W[p + 'ln2.w'], lb: W[p + 'ln2.b'], w: W[p + 'linear1.qkn'], sc: W[p + 'linear1.s'], out: A.FF });
      else {
        ops(main, rownorm({ D: DIM, B, eps: 1e-5 }), p + 'ln', { x: A.X, lw: W[p + 'ln2.w'], lb: W[p + 'ln2.b'], out: A.Hb });
        ops(main, g({ K: DIM, N: 4096, wtype: 'i8', epi: 'gelu', ...T.ff1 }), p + 'ff1+gelu', { x: A.Hb, w: W[p + 'linear1.qkn'], sc: W[p + 'linear1.s'], out: A.FF });
      }
      ops(main, g({ K: 4096, N: DIM, wtype: 'i8', epi: 'res', ...T.ff2 }), p + 'ff2+res', { x: A.FF, w: W[p + 'linear2.qkn'], sc: W[p + 'linear2.s'], out: A.X });
    }
    const step = [...main];
    ops(step, rownorm({ D: DIM, B, eps: 1e-5, epi: 'out' }), 'out_norm+eos', { x: A.X, lw: W['out_norm.w'], lb: W['out_norm.b'], out: A.COND, hist: A.CH, ew: W['eos.w'], eb: W['eos.b'], eos: A.EH });
    ops(step, g({ K: DIM, N: FD, wtype: 'f32', epi: 'silu_bc', ...T.cond }), 'f.cond+silu', { x: A.COND, w: W['f.cond.wkn'], bias: W['f.cond.b'], out: A.YS, cst: W['f.tconst'] });
    ops(step, g({ K: FD, N: MODN, wtype: 'f32', epi: 'bias', ...T.ada }), 'f.adaLN(all)', { x: A.YS, w: W['f.ada.wkn'], bias: W['f.ada.b'], out: A.MDL });
    for (let i = 0; i < 6; i++) {
      const p = 'f.r' + i + '.', mod = { MODN, SHOFF: i * 1536, SCOFF: i * 1536 + 512 };
      if (i === 0) {
        ops(step, rownorm({ D: FD, B, eps: 1e-6, pro: 'inproj', epi: 'mod', ...mod }), p + 'inproj+ln+mod', { x: A.XF, lw: W[p + 'ln.w'], lb: W[p + 'ln.b'], out: A.FH, wi: W['f.inp.w'], bi: W['f.inp.b'], noise: A.NOISE, mdl: A.MDL });
        ops(step, g({ K: FD, N: FD, wtype: 'f32', epi: 'silu_b', ...T.m0 }), p + 'mlp0+silu', { x: A.FH, w: W[p + 'm0.wkn'], bias: W[p + 'm0.b'], out: A.FH2 });
      } else if (fuse(FD, T.m0)) {
        ops(step, g({ K: FD, N: FD, wtype: 'f32', epi: 'silu_b', ...T.m0, ln: { eps: 1e-6, affine: true, mod } }), p + 'ln+mod+mlp0+silu', { x: A.XF, lw: W[p + 'ln.w'], lb: W[p + 'ln.b'], mdl: A.MDL, w: W[p + 'm0.wkn'], bias: W[p + 'm0.b'], out: A.FH2 });
      } else {
        ops(step, rownorm({ D: FD, B, eps: 1e-6, epi: 'mod', ...mod }), p + 'ln+mod', { x: A.XF, lw: W[p + 'ln.w'], lb: W[p + 'ln.b'], out: A.FH, mdl: A.MDL });
        ops(step, g({ K: FD, N: FD, wtype: 'f32', epi: 'silu_b', ...T.m0 }), p + 'mlp0+silu', { x: A.FH, w: W[p + 'm0.wkn'], bias: W[p + 'm0.b'], out: A.FH2 });
      }
      ops(step, g({ K: FD, N: FD, wtype: 'f32', epi: 'gate', MODN, GOFF: i * 1536 + 1024, ...T.m2 }), p + 'mlp2+gate+res', { x: A.FH2, w: W[p + 'm2.wkn'], bias: W[p + 'm2.b'], out: A.XF, mdl: A.MDL });
    }
    if (fuse(FD, T.fin)) ops(step, g({ K: FD, N: LAT, wtype: 'f32', epi: 'latent', ...T.fin, ln: { eps: 1e-6, affine: false, mod: { MODN, SHOFF: 9216, SCOFF: 9728 } } }), 'f.final_ln+mod+linear+noise',
      { x: A.XF, mdl: A.MDL, w: W['f.fin.wkn'], bias: W['f.fin.b'], out: A.LH, noise: A.NOISE, seq: A.SEQ });
    else {
      ops(step, rownorm({ D: FD, B, eps: 1e-6, affine: false, epi: 'mod', MODN, SHOFF: 9216, SCOFF: 9728 }), 'f.final_ln+mod', { x: A.XF, out: A.FH, mdl: A.MDL });
      ops(step, g({ K: FD, N: LAT, wtype: 'f32', epi: 'latent', ...T.fin }), 'f.final+noise', { x: A.FH, w: W['f.fin.wkn'], bias: W['f.fin.b'], out: A.LH, noise: A.NOISE, seq: A.SEQ });
    }
    const tc = performance.now();
    await Promise.all(pending);
    const prog = { B, cfg, A, KC, VC, U, uGroup, main, step, compileWaitMs: performance.now() - tc, buildMs: performance.now() - t0, bytes: gpu.bytes - bytes0 };
    this.programs.set(key, prog);
    return prog;
  }

  /** Encodes one step (list = prog.main for a prefill token, prog.step for a decode step) using uniform slot uIndex. */
  encode(pass, prog, list, uIndex) {
    for (const d of list) { pass.setPipeline(d.entry.pipeline); pass.setBindGroup(0, d.bg); pass.setBindGroup(1, prog.uGroup, [uIndex * 256]); pass.dispatchWorkgroups(...d.wg); }
    return list.length;
  }
}

// Philox4x32-10 with Math.imul: the same keyed stream as engine/rng.js (BigInt), bit-exact (checked in E5).
function mulhi(a, b) {
  const a0 = a & 0xffff, a1 = a >>> 16, b0 = b & 0xffff, b1 = b >>> 16;
  const p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  const mid = (p00 >>> 16) + (p01 & 0xffff) + (p10 & 0xffff);
  return (p11 + (p01 >>> 16) + (p10 >>> 16) + Math.floor(mid / 65536)) >>> 0;
}
export function noiseInto(out, off, seed, chunk, step, std) {
  for (let i = 0; i < LAT; i += 2) {
    let a = (i / 2) >>> 0, b = step >>> 0, c = chunk >>> 0, d = 0, k0 = seed >>> 0, k1 = 0;
    for (let r = 0; r < 10; r++) {
      const h0 = mulhi(0xd2511f53, a), l0 = Math.imul(0xd2511f53, a) >>> 0, h1 = mulhi(0xcd9e8d57, c), l1 = Math.imul(0xcd9e8d57, c) >>> 0;
      a = (h1 ^ b ^ k0) >>> 0; b = l1; c = (h0 ^ d ^ k1) >>> 0; d = l0;
      k0 = (k0 + 0x9e3779b9) >>> 0; k1 = (k1 + 0xbb67ae85) >>> 0;
    }
    const radius = Math.sqrt(-2 * Math.log((a + 0.5) / 2 ** 32)) * std, angle = 2 * Math.PI * ((b + 0.5) / 2 ** 32);
    out[off + i] = radius * Math.cos(angle); out[off + i + 1] = radius * Math.sin(angle);
  }
}
