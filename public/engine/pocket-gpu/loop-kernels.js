// Copied unchanged from lab/wgsl-loop/kernels.js (E5) for the indus-pocket-gpu adapter.
// WGSL kernel templates for a batched decode step (B lanes, fixed at compile time).
// Each template is a pure function of shape parameters -> { code, bindings } so an ONNX -> fused-WGSL compiler can emit the
// same kernels from pattern-matched subgraphs. "covers" lists the ONNX ops each template replaces in the inaya-v2 graphs.
// Shared conventions: activations are f32 [B][N] row-major; group(1) binding 0 is the per-step uniform (dynamic offset).
// Reductions use subgroups (Metal simdgroups are contiguous in local_invocation_index, which tid / sgsize relies on).

export const STEP_WGSL = 'struct Step { pos: u32, step: u32, mode: u32, t: u32 }\n@group(1) @binding(0) var<uniform> P: Step;\n';
const HDR = 'enable subgroups;\n' + STEP_WGSL;
const bind = (list) => list.map(([name, kind, type], i) =>
  '@group(0) @binding(' + i + ') var<storage, ' + (kind === 'rw' ? 'read_write' : 'read') + '> ' + name + ': ' + type + ';').join('\n') + '\n';
const lit = (x) => { const s = String(x); return /[.e]/.test(s) ? s : s + '.0'; };

// tanh via exp, clamped: Metal fast-math tanh is not trusted for large |z| (graph: Tanh)
const MATH = 'fn tanh_s(z: f32) -> f32 { let c = clamp(z, -15.0, 15.0); return 1.0 - 2.0 / (exp(2.0 * c) + 1.0); }\n' +
  'fn silu(y: f32) -> f32 { return y * (1.0 / (1.0 + exp(-y))); }\n' +
  'fn gelu_t(v: f32) -> f32 { return 0.5 * (v * (1.0 + tanh_s(0.7978845608028654 * (v + 0.044715 * (v * (v * v)))))); }\n';

// ---------------------------------------------------------------------------------------------------------------
// T1 linear: batched GEMV  y[b][n] = sum_k x[b][k] * W[n][k]  (+ epilogue), one workgroup per R output rows,
// T threads split K in E-element slices; x slices live in registers and are reused across the R rows.
//   wtype 'i8'  covers DequantizeLinear(axis=1) + MatMul (weights int8 [N][K] + scale[N]; dequant per element, exact)
//   wtype 'f32' covers Gemm(transB=1) / MatMul with FP32 weights [N][K]
// epilogues: store | bias | res (Add residual, in place) | gelu (Mul/Add/Tanh decomposition of GELU-tanh)
//   | qkv (reshape/transpose + interleaved RoPE (Cos/Sin/Mul/Sub/Add/Concat) + KV-cache scatter at pos + Q store)
//   | silu_bc (Gemm + Add(const) + Sigmoid*Mul) | silu_b (Gemm + Sigmoid*Mul) | gate (Mul(gate) + Add residual)
//   | latent (Gemm + Add(noise), writes the step's latent to the history and to the next-step input)
// ---------------------------------------------------------------------------------------------------------------
export function linear({ K, N, B, R = 8, T = 128, E, wtype, epi, CAP = 0, MODN = 0, GOFF = 0, deq = 'post', unpack = 'builtin' }) {
  E ??= wtype === 'i8' ? 8 : 4;
  const it = T * E;
  if (K % it) throw new Error('linear: K % (T*E) != 0 for K=' + K);
  if (N % R) throw new Error('linear: N % R');
  const RB = R * B, ITERS = K / it, V = E / 4; // V vec4 per lane per slice
  const words = E / 4, comps = words === 1 ? ['p'] : words === 2 ? ['p.x', 'p.y'] : ['p.x', 'p.y', 'p.z', 'p.w'];
  const wType = wtype === 'i8' ? (words === 1 ? 'array<u32>' : words === 2 ? 'array<vec2<u32>>' : 'array<vec4<u32>>') : 'array<vec4<f32>>';
  const b = [['x', 'read', 'array<vec4<f32>>'], ['w', 'read', wType]];
  if (wtype === 'i8') b.push(['sc', 'read', 'array<f32>']);
  if (['bias', 'silu_bc', 'silu_b', 'gate', 'latent'].includes(epi)) b.push(['bias', 'read', 'array<f32>']);
  b.push(['out', 'rw', 'array<f32>']);
  if (epi === 'qkv') b.push(['kc', 'rw', 'array<f32>'], ['vc', 'rw', 'array<f32>'], ['lanes', 'read', 'array<vec4<u32>>'],
    ['rope', 'read', 'array<f32>']);
  if (epi === 'silu_bc') b.push(['cst', 'read', 'array<f32>']);
  if (epi === 'gate') b.push(['mdl', 'read', 'array<f32>']);
  if (epi === 'latent') b.push(['noise', 'read', 'array<f32>'], ['seq', 'rw', 'array<f32>']);
  let s = HDR + MATH + bind(b);
  s += 'var<workgroup> red: array<f32, ' + (T / 4) * RB + '>;\nvar<workgroup> tot: array<f32, ' + RB + '>;\n';
  if (wtype === 'i8') {
    const raw = unpack === 'builtin' ? 'vec4<f32>(unpack4xI8(p))' : 'vec4<f32>(vec4<i32>(bitcast<i32>(p << 24u), bitcast<i32>(p << 16u), bitcast<i32>(p << 8u), bitcast<i32>(p)) >> vec4<u32>(24u))';
    s += 'fn unpack(p: u32, s: f32) -> vec4<f32> { return ' + (deq === 'exact' ? raw + ' * s' : raw) + '; }\n';
  }
  s += '@compute @workgroup_size(' + T + ')\nfn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) sl: u32, @builtin(subgroup_size) ss: u32) {\n';
  s += '  let row0 = wg.x * ' + R + 'u;\n';
  for (let r = 0; r < R; r++) for (let l = 0; l < B; l++) s += '  var a' + r + '_' + l + ' = 0.0;\n';
  if (wtype === 'i8') for (let r = 0; r < R; r++) s += '  let s' + r + ' = sc[row0 + ' + r + 'u];\n';
  s += '  for (var it = 0u; it < ' + ITERS + 'u; it++) {\n    let k = it * ' + it + 'u + tid * ' + E + 'u;\n';
  for (let l = 0; l < B; l++) for (let v = 0; v < V; v++) s += '    let x' + l + '_' + v + ' = x[(' + l * K + 'u + k) / 4u + ' + v + 'u];\n';
  for (let r = 0; r < R; r++) {
    if (wtype === 'i8') {
      s += '    { let p = w[((row0 + ' + r + 'u) * ' + K + 'u + k) / ' + E + 'u]; ' + comps.map((c, v) => 'let w' + v + ' = unpack(' + c + ', s' + r + ');').join(' ') + '\n';
    } else {
      s += '    { ' + Array.from({ length: V }, (_, v) => 'let w' + v + ' = w[((row0 + ' + r + 'u) * ' + K + 'u + k) / 4u + ' + v + 'u];').join(' ') + '\n';
    }
    for (let l = 0; l < B; l++) s += '      a' + r + '_' + l + ' += ' + Array.from({ length: V }, (_, v) => 'dot(w' + v + ', x' + l + '_' + v + ')').join(' + ') + ';\n';
    s += '    }\n';
  }
  s += '  }\n  let g = tid / ss;\n';
  for (let r = 0; r < R; r++) for (let l = 0; l < B; l++) {
    const i = r * B + l;
    s += '  { let v = subgroupAdd(a' + r + '_' + l + '); if (sl == 0u) { red[g * ' + RB + 'u + ' + i + 'u] = v; } }\n';
  }
  s += '  workgroupBarrier();\n  let nsg = ' + T + 'u / ss;\n';
  const post = wtype === 'i8' && deq !== 'exact' ? ' * sc[row0 + tid / ' + B + 'u]' : '';
  s += '  if (tid < ' + RB + 'u) { var t = 0.0; for (var q = 0u; q < nsg; q++) { t += red[q * ' + RB + 'u + tid]; } tot[tid] = t' + post + '; }\n  workgroupBarrier();\n';
  if (epi === 'qkv') {
    s += '  if (tid < ' + RB / 2 + 'u) {\n    let pr = tid / ' + B + 'u; let b = tid % ' + B + 'u; let n = row0 + 2u * pr;\n';
    s += '    var v0 = tot[(2u * pr) * ' + B + 'u + b]; var v1 = tot[(2u * pr + 1u) * ' + B + 'u + b];\n';
    s += '    let part = n / 1024u; let hd = n % 1024u; let h = hd / 64u; let d = hd % 64u;\n';
    s += '    if (part < 2u) { let ln = lanes[b]; let pe = ln.x + ln.y; let qp = select(P.pos, P.pos - ln.y, P.pos >= pe);\n';
    s += '      let c = rope[qp * 32u + d / 2u]; let sn = rope[' + CAP * 32 + 'u + qp * 32u + d / 2u]; let r0 = v0 * c - v1 * sn; let r1 = v0 * sn + v1 * c; v0 = r0; v1 = r1; }\n';
    s += '    if (part == 0u) { out[b * 1024u + hd] = v0; out[b * 1024u + hd + 1u] = v1; }\n';
    s += '    else { let o = ((b * 16u + h) * ' + CAP + 'u + P.pos) * 64u + d; if (part == 1u) { kc[o] = v0; kc[o + 1u] = v1; } else { vc[o] = v0; vc[o + 1u] = v1; } }\n  }\n}\n';
  } else {
    s += '  if (tid < ' + RB + 'u) {\n    let r = tid / ' + B + 'u; let b = tid % ' + B + 'u; let n = row0 + r; let v = tot[tid]; let o = b * ' + N + 'u + n;\n';
    s += {
      store: '    out[o] = v;\n',
      bias: '    out[o] = v + bias[n];\n',
      res: '    out[o] = out[o] + v;\n',
      gelu: '    out[o] = gelu_t(v);\n',
      silu_bc: '    out[o] = silu((v + bias[n]) + cst[n]);\n',
      silu_b: '    out[o] = silu(v + bias[n]);\n',
      gate: '    out[o] = out[o] + mdl[b * ' + MODN + 'u + ' + GOFF + 'u + n] * (v + bias[n]);\n',
      latent: '    let i = (P.step * ' + B + 'u + b) * ' + N + 'u + n; let y = noise[i] + (v + bias[n]); out[i] = y; seq[o] = y;\n',
    }[epi];
    s += '  }\n}\n';
  }
  return { code: s, bindings: b.map(([, k]) => k), names: b.map(([n]) => n), wg: [N / R, 1, 1] };
}

// ---------------------------------------------------------------------------------------------------------------
// T2 rownorm: one workgroup per lane; two-pass mean/variance over D, then an epilogue.
//   covers LayerNormalization (affine) and the decomposed LayerNorm (ReduceMean/Sub/Mul/ReduceMean/Add/Sqrt/Div)
//   prologue 'embed' : IsNaN/Where(BOS) + MatMul(32 -> D) input projection, teacher/free/prefill input select (Concat/Gather)
//   prologue 'inproj': Gemm(32 -> D) + bias on the step's noise (flow input_proj), result kept as the residual stream
//   epilogue 'affine': *w + b ; 'mod': (affine?) then x*(1+scale)+shift (Slice/Add/Mul/Add adaLN modulate)
//   epilogue 'out'   : affine, writes conditioning (+history) and the EOS logit (Gather last + Gemm N=1)
// ---------------------------------------------------------------------------------------------------------------
export function rownorm({ D, B, eps, pro = 'none', epi = 'affine', affine = true, T = 256, MODN = 0, SHOFF = 0, SCOFF = 0, NL = B, hist = true }) {
  const per = D / T;
  const b = [['x', pro === 'none' ? 'read' : 'rw', 'array<f32>']];
  if (affine) b.push(['lw', 'read', 'array<f32>'], ['lb', 'read', 'array<f32>']);
  b.push(['out', 'rw', 'array<f32>']);
  if (pro === 'embed') b.push(['wi', 'read', 'array<f32>'], ['bos', 'read', 'array<f32>'], ['seq', 'read', 'array<f32>'], ['tref', 'read', 'array<f32>'], ['emb', 'read', 'array<f32>']);
  if (pro === 'inproj') b.push(['wi', 'read', 'array<f32>'], ['bi', 'read', 'array<f32>'], ['noise', 'read', 'array<f32>']);
  if (epi === 'mod') b.push(['mdl', 'read', 'array<f32>']);
  if (epi === 'out') { if (hist) b.push(['hist', 'rw', 'array<f32>']); b.push(['ew', 'read', 'array<f32>'], ['eb', 'read', 'array<f32>'], ['eos', 'rw', 'array<f32>']); }
  b.push(epi === 'out' ? ['ctrl', 'rw', 'array<atomic<u32>>'] : ['ctrl', 'read', 'array<vec4<u32>>']);
  let s = HDR + bind(b) + 'var<workgroup> red: array<f32, ' + T / 4 + '>;\nvar<workgroup> lat: array<f32, 32>;\nvar<workgroup> gate_: u32;\n';
  s += 'fn wsum(v: f32, tid: u32, sl: u32, ss: u32) -> f32 {\n  let t = subgroupAdd(v); if (sl == 0u) { red[tid / ss] = t; }\n  workgroupBarrier();\n  var a = 0.0; for (var q = 0u; q < ' + T + 'u / ss; q++) { a += red[q]; }\n  workgroupBarrier();\n  return a;\n}\n';
  s += '@compute @workgroup_size(' + T + ')\nfn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) sl: u32, @builtin(subgroup_size) ss: u32) {\n';
  s += '  if (tid == 0u) { gate_ = ' + (epi === 'out' ? 'atomicLoad(&ctrl[' + 4 * NL + 'u])' : 'ctrl[' + NL + 'u].x') + '; }\n  if (workgroupUniformLoad(&gate_) >= ' + NL + 'u) { return; }\n';
  s += '  let b = wg.x; let base = b * ' + D + 'u;\n';
  if (pro === 'embed') {
    s += '  if (tid < 32u) { var v = bos[tid]; if (P.step > 0u) { if (P.mode == 1u) { v = tref[((P.step - 1u) * ' + B + 'u + b) * 32u + tid]; } else { v = seq[b * 32u + tid]; } } lat[tid] = v; }\n  workgroupBarrier();\n';
  }
  if (pro === 'inproj') s += '  if (tid < 32u) { lat[tid] = noise[(P.step * ' + B + 'u + b) * 32u + tid]; }\n  workgroupBarrier();\n';
  for (let i = 0; i < per; i++) {
    const idx = 'tid + ' + i * T + 'u';
    if (pro === 'embed') {
      s += '  var v' + i + ' = 0.0;\n  if (P.mode == 2u) { v' + i + ' = emb[(P.t * ' + NL + 'u + b) * ' + D + 'u + ' + idx + ']; } else { for (var k = 0u; k < 32u; k++) { v' + i + ' += lat[k] * wi[(' + idx + ') * 32u + k]; } }\n';
      s += '  x[base + ' + idx + '] = v' + i + ';\n';
    } else if (pro === 'inproj') {
      s += '  var v' + i + ' = 0.0;\n  for (var k = 0u; k < 32u; k++) { v' + i + ' += lat[k] * wi[(' + idx + ') * 32u + k]; }\n  v' + i + ' = v' + i + ' + bi[' + idx + '];\n';
      s += '  x[base + ' + idx + '] = v' + i + ';\n';
    } else s += '  let v' + i + ' = x[base + ' + idx + '];\n';
  }
  s += '  let mean = wsum(' + Array.from({ length: per }, (_, i) => 'v' + i).join(' + ') + ', tid, sl, ss) / ' + lit(D) + ';\n';
  s += '  let var_ = wsum(' + Array.from({ length: per }, (_, i) => '(v' + i + ' - mean) * (v' + i + ' - mean)').join(' + ') + ', tid, sl, ss) / ' + lit(D) + ';\n';
  s += '  let den = sqrt(var_ + ' + lit(eps) + ');\n';
  let dot = [];
  for (let i = 0; i < per; i++) {
    const idx = 'tid + ' + i * T + 'u';
    s += '  var y' + i + ' = (v' + i + ' - mean) / den;\n';
    if (affine) s += '  y' + i + ' = y' + i + ' * lw[' + idx + '] + lb[' + idx + '];\n';
    if (epi === 'mod') s += '  y' + i + ' = y' + i + ' * (mdl[b * ' + MODN + 'u + ' + SCOFF + 'u + ' + idx + '] + 1.0) + mdl[b * ' + MODN + 'u + ' + SHOFF + 'u + ' + idx + '];\n';
    s += '  out[base + ' + idx + '] = y' + i + ';\n';
    if (epi === 'out') { if (hist) s += '  hist[(P.step * ' + B + 'u + b) * ' + D + 'u + ' + idx + '] = y' + i + ';\n'; dot.push('y' + i + ' * ew[' + idx + ']'); }
  }
  if (epi === 'out') {
    s += '  let e = wsum(' + dot.join(' + ') + ', tid, sl, ss);\n  if (tid == 0u) { let ev = e + eb[0]; eos[P.step * ' + B + 'u + b] = ev;\n';
    s += '    if (P.mode == 0u && atomicLoad(&ctrl[4u * b + 3u]) == 0u) { var es = atomicLoad(&ctrl[4u * b + 2u]);\n';
    s += '      if (es == 0u && ev > -4.0) { es = P.step + 1u; atomicStore(&ctrl[4u * b + 2u], es); }\n';
    s += '      if (es != 0u && P.step + 1u >= es + 3u) { atomicStore(&ctrl[4u * b + 3u], P.step + 1u); atomicAdd(&ctrl[' + 4 * B + 'u], 1u); } } }\n';
  }
  s += '}\n';
  return { code: s, bindings: b.map(([, k]) => k), names: b.map(([n]) => n), wg: [B, 1, 1] };
}

// ---------------------------------------------------------------------------------------------------------------
// T3 attend: single-query attention over a static KV cache, one workgroup per (head, lane).
//   covers Transpose + MatMul(q, K^T) + Mul(1/sqrt(d)) + Where(mask: causal & pad slots) + Softmax + MatMul(p, V)
//   + Transpose/Reshape back to [B, H*D]. Reads only slots [0, pos]; pad slots [pad_start, pad_start+pad_len) skipped.
// ---------------------------------------------------------------------------------------------------------------
export function attend({ B, H = 16, D = 64, CAP, T = 128, U = 4, NL = B }) {
  if (D !== 64 || T % 64) throw new Error('attend: D=64, T multiple of 64');
  const G = T / 64;
  const b = [['q', 'read', 'array<vec4<f32>>'], ['kc', 'read', 'array<vec4<f32>>'], ['vc', 'read', 'array<f32>'], ['out', 'rw', 'array<f32>'], ['ctrl', 'read', 'array<vec4<u32>>']];
  let s = HDR + bind(b) + 'var<workgroup> p: array<f32, ' + CAP + '>;\nvar<workgroup> red: array<f32, 16>;\nvar<workgroup> part: array<f32, ' + T + '>;\nvar<workgroup> gate_: u32;\n';
  s += '@compute @workgroup_size(' + T + ')\nfn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) sl: u32, @builtin(subgroup_size) ss: u32) {\n';
  s += '  if (tid == 0u) { gate_ = ctrl[' + NL + 'u].x; }\n  if (workgroupUniformLoad(&gate_) >= ' + NL + 'u) { return; }\n';
  s += '  let h = wg.x; let b = wg.y; let bl = b % ' + NL + 'u; let L = P.pos + b / ' + NL + 'u + 1u; let ln = ctrl[bl]; let ps = ln.x; let pe = ln.x + ln.y;\n';
  s += '  let qb = (b * 1024u + h * 64u) / 4u; let kb = (bl * ' + H + 'u + h) * ' + CAP + 'u;\n';
  for (let i = 0; i < 16; i++) s += '  let q' + i + ' = q[qb + ' + i + 'u];\n';
  s += '  var m = -3.0e38;\n  for (var j = tid; j < L; j += ' + T + 'u) {\n    var sc = -3.0e38;\n    if (j < ps || j >= pe) { let o = (kb + j) * 16u;\n      sc = (' +
    Array.from({ length: 16 }, (_, i) => 'dot(q' + i + ', kc[o + ' + i + 'u])').join(' + ') + ') * 0.125; m = max(m, sc); }\n    p[j] = sc;\n  }\n';
  s += '  { let t = subgroupMax(m); if (sl == 0u) { red[tid / ss] = t; } }\n  workgroupBarrier();\n  var mx = -3.0e38; for (var q2 = 0u; q2 < ' + T + 'u / ss; q2++) { mx = max(mx, red[q2]); }\n  workgroupBarrier();\n';
  s += '  var sum = 0.0;\n  for (var j = tid; j < L; j += ' + T + 'u) { var e = 0.0; if (j < ps || j >= pe) { e = exp(p[j] - mx); } p[j] = e; sum += e; }\n';
  s += '  { let t = subgroupAdd(sum); if (sl == 0u) { red[tid / ss] = t; } }\n  workgroupBarrier();\n  var tot = 0.0; for (var q2 = 0u; q2 < ' + T + 'u / ss; q2++) { tot += red[q2]; }\n';
  // V pass: thread (d, group) walks positions group, group+G, ...; U independent loads per iteration
  s += '  let d = tid % 64u; let grp = tid / 64u; let vb = kb * 64u + d;\n  ' + Array.from({ length: U }, (_, u) => 'var o' + u + ' = 0.0;').join(' ') + '\n  var j = grp;\n';
  s += '  for (; j + ' + (U - 1) * G + 'u < L; j += ' + U * G + 'u) { ' + Array.from({ length: U }, (_, u) => 'let v' + u + ' = vc[vb + (j + ' + u * G + 'u) * 64u];').join(' ') + ' ' +
    Array.from({ length: U }, (_, u) => 'o' + u + ' += p[j + ' + u * G + 'u] * v' + u + ';').join(' ') + ' }\n';
  s += '  for (; j < L; j += ' + G + 'u) { o0 += p[j] * vc[vb + j * 64u]; }\n';
  s += '  part[tid] = ' + Array.from({ length: U }, (_, u) => 'o' + u).join(' + ') + ';\n  workgroupBarrier();\n';
  s += '  if (tid < 64u) { var o = 0.0; for (var g2 = 0u; g2 < ' + G + 'u; g2++) { o += part[g2 * 64u + tid]; } out[b * 1024u + h * 64u + tid] = o / tot; }\n}\n';
  return { code: s, bindings: b.map(([, k]) => k), names: b.map(([n]) => n), wg: [H, B, 1] };
}

// ---------------------------------------------------------------------------------------------------------------
// T1b linearKN: batched GEMV with K-major packed weights kn[k/4][n][4] (int8: one u32 = 4 k of one row; f32: one vec4).
// Threads of a 32-wide group own 32 consecutive rows (coalesced weight loads) and read the SAME x vec4 (broadcast),
// R rows per thread (strided by 32), KS groups split K; partial sums reduced through workgroup memory. No subgroup ops.
// Covers the same ONNX ops / epilogues as linear().
// ---------------------------------------------------------------------------------------------------------------
export function linearKN({ K, N, B, R = 2, KS = 8, wtype, epi, CAP = 0, MODN = 0, GOFF = 0, ln = null, NL = B, PRE = 0 }) {
  const T = 32 * KS, NR = 32 * R, RB = R * B, KB = K / 4;
  if (N % NR) throw new Error('linearKN: N % (32R) for N=' + N);
  if (KB % KS) throw new Error('linearKN: K/4 % KS');
  const PER = KB / KS;
  const b = [['x', 'read', 'array<vec4<f32>>'], ['w', 'read', wtype === 'i8' ? 'array<u32>' : 'array<vec4<f32>>']];
  if (wtype === 'i8') b.push(['sc', 'read', 'array<f32>']);
  if (['bias', 'silu_bc', 'silu_b', 'gate', 'latent'].includes(epi)) b.push(['bias', 'read', 'array<f32>']);
  b.push(['out', 'rw', 'array<f32>']);
  if (epi === 'qkv') b.push(['kc', 'rw', 'array<f32>'], ['vc', 'rw', 'array<f32>'], ['rope', 'read', 'array<f32>']);
  if (epi === 'silu_bc') b.push(['cst', 'read', 'array<f32>']);
  if (epi === 'gate') b.push(['mdl', 'read', 'array<f32>']);
  if (epi === 'latent') b.push(['noise', 'read', 'array<f32>'], ['seq', 'rw', 'array<f32>']);
  if (ln?.affine) b.push(['lw', 'read', 'array<vec4<f32>>'], ['lb', 'read', 'array<vec4<f32>>']);
  if (ln?.mod && epi !== 'gate') b.push(['mdl', 'read', 'array<f32>']);
  b.push(['ctrl', 'read', 'array<vec4<u32>>']);
  const dedup = []; for (const e of b) if (!dedup.some((d) => d[0] === e[0])) dedup.push(e); b.length = 0; b.push(...dedup);
  let s = HDR + MATH + bind(b);
  // red: final K-split reduction; with ln it also holds the normalized x [B][K] (vec4) and the stats tree
  const redN = Math.max(KS * RB * 32, ln ? B * K + T * B : 0);
  s += 'var<workgroup> red: array<f32, ' + redN + '>;\nvar<workgroup> gate_: u32;\n';
  if (ln) s += 'var<workgroup> stat: array<f32, ' + 2 * B + '>;\n';
  if (epi === 'qkv') s += 'var<workgroup> tot: array<f32, ' + RB * 32 + '>;\n';
  s += '@compute @workgroup_size(' + T + ')\nfn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {\n';
  s += '  if (tid == 0u) { gate_ = ctrl[' + NL + 'u].x; }\n  if (workgroupUniformLoad(&gate_) >= ' + NL + 'u) { return; }\n';
  s += '  let lane = tid % 32u; let ks = tid / 32u; let row0 = wg.x * ' + NR + 'u;\n';
  if (ln) {
    if (K % T) throw new Error('linearKN ln: K % T');
    const per = K / T;
    // two-pass mean / variance per lane over K, values held in registers; tree reduction in workgroup memory
    for (let l = 0; l < B; l++) for (let e = 0; e < per; e++) s += '  let v' + l + '_' + e + ' = x[(' + l * K + 'u + tid + ' + e * T + 'u) / 4u][(tid + ' + e * T + 'u) % 4u];\n';
    for (const pass of ['m', 'q']) {
      for (let l = 0; l < B; l++) s += '  red[' + (B * K + l * T) + 'u + tid] = ' + Array.from({ length: per }, (_, e) => pass === 'm' ? 'v' + l + '_' + e : '(v' + l + '_' + e + ' - stat[' + 2 * l + 'u]) * (v' + l + '_' + e + ' - stat[' + 2 * l + 'u])').join(' + ') + ';\n';
      s += '  workgroupBarrier();\n';
      s += '  for (var st = ' + T / 2 + 'u; st > 0u; st = st >> 1u) { if (tid < st) { ' + Array.from({ length: B }, (_, l) => 'red[' + (B * K + l * T) + 'u + tid] += red[' + (B * K + l * T) + 'u + tid + st];').join(' ') + ' } workgroupBarrier(); }\n';
      if (pass === 'm') s += '  if (tid < ' + B + 'u) { stat[2u * tid] = red[' + B * K + 'u + tid * ' + T + 'u] / ' + lit(K) + '; }\n  workgroupBarrier();\n';
      else s += '  if (tid < ' + B + 'u) { stat[2u * tid + 1u] = 1.0 / sqrt(red[' + B * K + 'u + tid * ' + T + 'u] / ' + lit(K) + ' + ' + lit(ln.eps) + '); }\n  workgroupBarrier();\n';
    }
    for (let l = 0; l < B; l++) {
      s += '  { let mu = stat[' + 2 * l + 'u]; let rs = stat[' + (2 * l + 1) + 'u];\n';
      for (let e = 0; e < per; e++) {
        const k = 'tid + ' + e * T + 'u';
        let y = '(v' + l + '_' + e + ' - mu) * rs';
        if (ln.affine) y = y + ' * lw[(' + k + ') / 4u][(' + k + ') % 4u] + lb[(' + k + ') / 4u][(' + k + ') % 4u]';
        if (ln.mod) y = '(' + y + ') * (mdl[' + l * ln.mod.MODN + 'u + ' + ln.mod.SCOFF + 'u + ' + k + '] + 1.0) + mdl[' + l * ln.mod.MODN + 'u + ' + ln.mod.SHOFF + 'u + ' + k + ']';
        s += '    red[' + l * K + 'u + ' + k + '] = ' + y + ';\n';
      }
      s += '  }\n';
    }
    s += '  workgroupBarrier();\n';
  }
  for (let r = 0; r < R; r++) for (let l = 0; l < B; l++) s += '  var a' + r + '_' + l + ' = 0.0;\n';
  s += '  let kb0 = ks * ' + PER + 'u;\n  for (var i = 0u; i < ' + PER + 'u; i++) {\n    let kb = kb0 + i;\n';
  for (let l = 0; l < B; l++) {
    if (!ln) { s += '    let x' + l + ' = x[' + l * KB + 'u + kb];\n'; continue; }
    const o = l * K + ' + kb * 4u';
    s += '    let x' + l + ' = vec4<f32>(red[' + o + '], red[' + o + ' + 1u], red[' + o + ' + 2u], red[' + o + ' + 3u]);\n';
  }
  for (let r = 0; r < R; r++) {
    const idx = 'kb * ' + N + 'u + row0 + ' + r * 32 + 'u + lane';
    s += '    { let w' + r + ' = ' + (wtype === 'i8' ? 'vec4<f32>(unpack4xI8(w[' + idx + ']))' : 'w[' + idx + ']') + ';\n';
    for (let l = 0; l < B; l++) s += '      a' + r + '_' + l + ' += dot(w' + r + ', x' + l + ');\n';
    s += '    }\n';
  }
  s += '  }\n';
  if (ln) s += '  workgroupBarrier();\n';
  for (let r = 0; r < R; r++) for (let l = 0; l < B; l++) s += '  red[(ks * ' + RB + 'u + ' + (r * B + l) + 'u) * 32u + lane] = a' + r + '_' + l + ';\n';
  s += '  workgroupBarrier();\n';
  s += '  for (var o = tid; o < ' + RB * 32 + 'u; o += ' + T + 'u) {\n    let i = o / 32u; let ln = o % 32u; let r = i / ' + B + 'u; let b = i % ' + B + 'u; let n = row0 + r * 32u + ln;\n';
  s += '    var v = 0.0; for (var q = 0u; q < ' + KS + 'u; q++) { v += red[(q * ' + RB + 'u + i) * 32u + ln]; }\n';
  if (wtype === 'i8') s += '    v = v * sc[n];\n';
  s += '    let ob = b * ' + N + 'u + n;\n';
  s += {
    qkv: '    tot[o] = v;\n',
    store: '    out[ob] = v;\n',
    bias: '    out[ob] = v + bias[n];\n',
    res: '    out[ob] = out[ob] + v;\n',
    gelu: '    out[ob] = gelu_t(v);\n',
    silu_bc: '    out[ob] = silu((v + bias[n]) + cst[n]);\n',
    silu_b: '    out[ob] = silu(v + bias[n]);\n',
    gate: '    out[ob] = out[ob] + mdl[b * ' + MODN + 'u + ' + GOFF + 'u + n] * (v + bias[n]);\n',
    latent: '    let li = (P.step * ' + B + 'u + b) * ' + N + 'u + n; let y = noise[li] + (v + bias[n]); out[li] = y; seq[ob] = y;\n',
  }[epi];
  s += '  }\n';
  if (epi === 'qkv') {
    s += '  workgroupBarrier();\n  for (var o = tid; o < ' + RB * 16 + 'u; o += ' + T + 'u) {\n';
    s += '    let i = o / 16u; let ln = 2u * (o % 16u); let r = i / ' + B + 'u; let b = i % ' + B + 'u; let n = row0 + r * 32u + ln;\n';
    s += '    var v0 = tot[i * 32u + ln]; var v1 = tot[i * 32u + ln + 1u];\n';
    s += '    let part = n / 1024u; let hd = n % 1024u; let h = hd / 64u; let d = hd % 64u;\n';
    s += '    let bl = b % ' + NL + 'u; let pp = P.pos + b / ' + NL + 'u;\n';
    s += '    if (part < 2u) { let lnr = ctrl[bl]; let pe = lnr.x + lnr.y; let qp = select(pp, pp - lnr.y, pp >= pe);\n';
    s += '      let c = rope[qp * 32u + d / 2u]; let sn = rope[' + CAP * 32 + 'u + qp * 32u + d / 2u]; let r0 = v0 * c - v1 * sn; let r1 = v0 * sn + v1 * c; v0 = r0; v1 = r1; }\n';
    s += '    if (part == 0u) { out[b * 1024u + hd] = v0; out[b * 1024u + hd + 1u] = v1; }\n';
    s += '    else { let oo = ((bl * 16u + h) * ' + (CAP - PRE) + 'u + pp' + (PRE ? ' - ' + PRE + 'u' : '') + ') * 64u + d; if (part == 1u) { kc[oo] = v0; kc[oo + 1u] = v1; } else { vc[oo] = v0; vc[oo + 1u] = v1; } }\n  }\n';
  }
  s += '}\n';
  return { code: s, bindings: b.map(([, k]) => k), names: b.map(([n]) => n), wg: [N / NR, 1, 1] };
}

// ---------------------------------------------------------------------------------------------------------------
// T3b attendSplit + T3c attnCombine: split-KV decode attention (flash-decoding). Grid (H, B, S): each workgroup scores
// one slice of the valid positions and writes (max m, sum l, unnormalized o[64]); attnCombine rescales and merges the
// S partials per (lane, head). Same ONNX coverage as attend(); only the summation order differs.
// ---------------------------------------------------------------------------------------------------------------
// PRE > 0: slots [0, PRE) (the voice prefix, identical in every lane) are read from pk/pv [H][PRE][64] shared by all lanes;
// the lane caches kc/vc hold slots [PRE, CAP). Same values and the same summation order as PRE = 0.
export function attendSplit({ B, H = 16, CAP, S = 4, T = 64, U = 4, NL = B, PRE = 0 }) {
  if (T !== 64) throw new Error('attendSplit: T=64');
  const b = [['q', 'read', 'array<vec4<f32>>'], ['kc', 'read', 'array<vec4<f32>>'], ['vc', 'read', 'array<f32>'], ['po', 'rw', 'array<f32>'], ['pml', 'rw', 'array<vec2<f32>>'], ['ctrl', 'read', 'array<vec4<u32>>']];
  if (PRE) b.push(['pk', 'read', 'array<vec4<f32>>'], ['pv', 'read', 'array<f32>']);
  let s = HDR + bind(b) + 'var<workgroup> p: array<f32, ' + Math.ceil(CAP / S) + '>;\nvar<workgroup> red: array<f32, 16>;\nvar<workgroup> gate_: u32;\n';
  if (PRE) s += 'fn vat(j: u32, vb: u32, pvb: u32) -> f32 { if (j < ' + PRE + 'u) { return pv[pvb + j * 64u]; } return vc[vb + (j - ' + PRE + 'u) * 64u]; }\n';
  s += '@compute @workgroup_size(64)\nfn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(subgroup_invocation_id) sl: u32, @builtin(subgroup_size) ss: u32) {\n';
  s += '  if (tid == 0u) { gate_ = ctrl[' + NL + 'u].x; }\n  if (workgroupUniformLoad(&gate_) >= ' + NL + 'u) { return; }\n';
  s += '  let h = wg.x; let b = wg.y; let bl = b % ' + NL + 'u; let sp = wg.z; let L = P.pos + b / ' + NL + 'u + 1u; let ln = ctrl[bl]; let ps = ln.x; let pe = ln.x + ln.y;\n';
  s += '  let ch = (L + ' + (S - 1) + 'u) / ' + S + 'u; let j0 = sp * ch; let j1 = min(L, j0 + ch);\n';
  s += '  let qb = (b * 1024u + h * 64u) / 4u; let kb = (bl * ' + H + 'u + h) * ' + (CAP - PRE) + 'u;\n';
  for (let i = 0; i < 16; i++) s += '  let q' + i + ' = q[qb + ' + i + 'u];\n';
  const dots = (buf) => '(' + Array.from({ length: 16 }, (_, i) => 'dot(q' + i + ', ' + buf + '[o + ' + i + 'u])').join(' + ') + ')';
  s += '  var m = -3.0e38;\n  for (var j = j0 + tid; j < j1; j += 64u) {\n    var sc = -3.0e38;\n    if (j < ps || j >= pe) { ' +
    (PRE ? 'var dd = 0.0; if (j < ' + PRE + 'u) { let o = (h * ' + PRE + 'u + j) * 16u; dd = ' + dots('pk') + '; } else { let o = (kb + j - ' + PRE + 'u) * 16u; dd = ' + dots('kc') + '; }\n      sc = dd * 0.125;'
      : 'let o = (kb + j) * 16u;\n      sc = ' + dots('kc') + ' * 0.125;') + ' m = max(m, sc); }\n    p[j - j0] = sc;\n  }\n';
  s += '  { let t = subgroupMax(m); if (sl == 0u) { red[tid / ss] = t; } }\n  workgroupBarrier();\n  var mx = -3.0e38; for (var q2 = 0u; q2 < 64u / ss; q2++) { mx = max(mx, red[q2]); }\n  workgroupBarrier();\n';
  s += '  var sum = 0.0;\n  for (var j = j0 + tid; j < j1; j += 64u) { var e = 0.0; if ((j < ps || j >= pe) && mx > -1.0e38) { e = exp(p[j - j0] - mx); } p[j - j0] = e; sum += e; }\n';
  s += '  { let t = subgroupAdd(sum); if (sl == 0u) { red[tid / ss] = t; } }\n  workgroupBarrier();\n  var tot = 0.0; for (var q2 = 0u; q2 < 64u / ss; q2++) { tot += red[q2]; }\n';
  const ld = (jx) => (PRE ? 'vat(' + jx + ', vb, pvb)' : 'vc[vb + (' + jx + ') * 64u]');
  s += '  let vb = kb * 64u + tid; ' + (PRE ? 'let pvb = h * ' + PRE * 64 + 'u + tid; ' : '') + Array.from({ length: U }, (_, u) => 'var o' + u + ' = 0.0;').join(' ') + '\n  var j = j0;\n';
  s += '  for (; j + ' + (U - 1) + 'u < j1; j += ' + U + 'u) { ' + Array.from({ length: U }, (_, u) => 'let v' + u + ' = ' + ld('j + ' + u + 'u') + ';').join(' ') + ' ' +
    Array.from({ length: U }, (_, u) => 'o' + u + ' += p[j + ' + u + 'u - j0] * v' + u + ';').join(' ') + ' }\n';
  s += '  for (; j < j1; j++) { o0 += p[j - j0] * ' + ld('j') + '; }\n';
  s += '  let slot = (b * ' + H + 'u + h) * ' + S + 'u + sp;\n  po[slot * 64u + tid] = ' + Array.from({ length: U }, (_, u) => 'o' + u).join(' + ') + ';\n';
  s += '  if (tid == 0u) { pml[slot] = vec2<f32>(mx, tot); }\n}\n';
  return { code: s, bindings: b.map(([, k]) => k), names: b.map(([n]) => n), wg: [H, B, S] };
}

export function attnCombine({ B, H = 16, S = 4, NL = B }) {
  const b = [['po', 'read', 'array<f32>'], ['pml', 'read', 'array<vec2<f32>>'], ['out', 'rw', 'array<f32>'], ['ctrl', 'read', 'array<vec4<u32>>']];
  let s = HDR + bind(b) + 'var<workgroup> gate_: u32;\n';
  s += '@compute @workgroup_size(64)\nfn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {\n';
  s += '  if (tid == 0u) { gate_ = ctrl[' + NL + 'u].x; }\n  if (workgroupUniformLoad(&gate_) >= ' + NL + 'u) { return; }\n';
  s += '  let h = wg.x; let b = wg.y; let base = (b * ' + H + 'u + h) * ' + S + 'u;\n  var M = -3.0e38;\n';
  for (let i = 0; i < S; i++) s += '  let ml' + i + ' = pml[base + ' + i + 'u]; M = max(M, ml' + i + '.x);\n';
  for (let i = 0; i < S; i++) s += '  let f' + i + ' = select(0.0, exp(ml' + i + '.x - M), ml' + i + '.y > 0.0);\n';
  s += '  let den = ' + Array.from({ length: S }, (_, i) => 'f' + i + ' * ml' + i + '.y').join(' + ') + ';\n';
  s += '  out[b * 1024u + h * 64u + tid] = (' + Array.from({ length: S }, (_, i) => 'f' + i + ' * po[(base + ' + i + 'u) * 64u + tid]').join(' + ') + ') / den;\n}\n';
  return { code: s, bindings: b.map(([, k]) => k), names: b.map(([n]) => n), wg: [H, B, 1] };
}
