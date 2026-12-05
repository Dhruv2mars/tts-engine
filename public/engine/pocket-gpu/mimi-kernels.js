// Copied unchanged from lab/wgsl-mimi/kernels.js (E7) for the indus-pocket-gpu adapter.
// Reusable WGSL templates with shape parameters (intended as the conv / polyphase / matmul templates of an
// ONNX -> fused-WGSL compiler). Every template returns { code, dispatch: [x,y,z], bindings: [...names] }.
// Conventions: one weights blob W (f32 or f16), activations in plain storage buffers. A GEMM is
// Y[m, n] = sum_k A[m, k] * B[k, n] with A = weights [M][K] row-major (conv: [Cout][Cin*KW]; linear: W^T),
// B gathered by a template-provided loadB(z, k, n) (implicit im2col for convs, so no im2col buffer),
// and an emit(m, n, z, v, vPartner) epilogue (bias, ELU, residual, depth-to-space, RoPE, GELU, layer-scale).

export const NEG = '-3.0e38';
export const eluExpr = (v) => 'select(exp(' + v + ') - 1.0, ' + v + ', ' + v + ' > 0.0)';
const ceil = (a, b) => Math.ceil(a / b);

// ---------------- GEMM (generic) ----------------
// o: { M, N, K, Z, aOff, bLoad (WGSL body returning f32; has z,k,n), bOrder: 'n'|'k' (fast axis in memory for B),
//      emit (WGSL body), extra (extra binding decls), bindings (names after W,X), variant, dt, pair }
// variant: { kind: 'naive' } | { kind: 'tiled', TM, TN, TK, RM } (RN fixed to 4 = vec4 along n)
export function gemm(o) {
  const v = o.variant, f16 = o.dt === 'f16';
  const T = f16 ? 'f16' : 'f32';
  const head = (f16 ? 'enable f16;\n' : '') +
    '@group(0) @binding(0) var<storage, read> W: array<' + T + '>;\n' +
    '@group(0) @binding(1) var<storage, read> X: array<' + T + '>;\n' + (o.extra ?? '') +
    'const M = ' + o.M + 'u; const N = ' + o.N + 'u; const K = ' + o.K + 'u; const AOFF = ' + o.aOff + 'u;\n' +
    'fn loadB(z: u32, k: u32, n: u32) -> f32 { ' + o.bLoad + ' }\n' +
    'fn emit(m: u32, n: u32, z: u32, v: f32, vp: f32) { ' + o.emit + ' }\n';
  const bindings = ['W', 'X', ...(o.bindings ?? [])];
  if (v.kind === 'naive') {
    const RMn = o.pair ? 2 : 1;
    const code = head + 'const RMN = ' + RMn + 'u;\n' + `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x; let m = gid.y * RMN; let z = gid.z;
  if (n >= N) { return; }
  var a0 = 0.0; var a1 = 0.0;
  for (var k = 0u; k < K; k++) {
    let b = loadB(z, k, n);
    a0 = fma(f32(W[AOFF + m * K + k]), b, a0);
    if (RMN == 2u) { a1 = fma(f32(W[AOFF + (m + 1u) * K + k]), b, a1); }
  }
  emit(m, n, z, a0, a1);
  if (RMN == 2u) { emit(m + 1u, n, z, a1, a0); }
}`;
    return { code, bindings, dispatch: [ceil(o.N, 64), o.M / RMn, o.Z] };
  }
  if (v.kind === 'sgmat') {
    // Apple simdgroup-matrix path (Chromium experimental subgroup matrices, f32 8x8x8). 128 threads = 4 subgroups of 32,
    // each owning a 32x32 quadrant of the 64x64 tile (16 accumulators). Results go through workgroup memory so the same
    // emit() epilogue (bias, ELU, residual, depth-to-space, RoPE pairs) applies unchanged.
    const TM = 64, TN = 64, TK = v.TK ?? 16, L = v.layoutSyntax ?? 'tmpl';
    const ld = (kind, ptr, off, major) => L === 'tmpl'
      ? 'subgroupMatrixLoad<subgroup_matrix_' + kind + '<f32, 8, 8>, ' + major + '>(&' + ptr + ', ' + off + ', TK)'
      : 'subgroupMatrixLoad<subgroup_matrix_' + kind + '<f32, 8, 8>>(&' + ptr + ', ' + off + ', ' + (major === 'col_major') + ', TK)';
    const st = (off, val) => L === 'tmpl' ? 'subgroupMatrixStore<row_major>(&Cs, ' + off + ', ' + val + ', TN);' : 'subgroupMatrixStore(&Cs, ' + off + ', ' + val + ', false, TN);';
    let body = '';
    for (let i = 0; i < 4; i++) body += '      let a' + i + ' = ' + ld('left', 'As', '(qm + ' + (8 * i) + 'u) * TK + kk', 'row_major') + ';\n';
    for (let j = 0; j < 4; j++) body += '      let b' + j + ' = ' + ld('right', 'Bs', '(qn + ' + (8 * j) + 'u) * TK + kk', 'col_major') + ';\n';
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) body += '      c' + i + j + ' = subgroupMatrixMultiplyAccumulate(a' + i + ', b' + j + ', c' + i + j + ');\n';
    let decl = '', store = '';
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
      decl += '  var c' + i + j + ': subgroup_matrix_result<f32, 8, 8>;\n';
      store += '  ' + st('(qm + ' + (8 * i) + 'u) * TN + qn + ' + (8 * j) + 'u', 'c' + i + j) + '\n';
    }
    const code = 'enable chromium_experimental_subgroup_matrix;\ndiagnostic(off, chromium.subgroup_matrix_uniformity);\n' + head +
      'const TM = ' + TM + 'u; const TN = ' + TN + 'u; const TK = ' + TK + 'u;\n' + `
var<workgroup> As: array<f32, ${TM * TK}>;
var<workgroup> Bs: array<f32, ${TN * TK}>;
var<workgroup> Cs: array<f32, ${TM * TN}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let m0 = wid.y * TM; let n0 = wid.x * TN; let z = wid.z;
  let sg = li / 32u; let qm = (sg / 2u) * 32u; let qn = (sg % 2u) * 32u;
${decl}
  for (var k0 = 0u; k0 < K; k0 += TK) {
    for (var i = li; i < TM * TK; i += 128u) {
      let kk = i % TK; let mm = i / TK; let gm = m0 + mm; let gk = k0 + kk;
      var a = 0.0;
      if (gm < M && gk < K) { a = f32(W[AOFF + gm * K + gk]); }
      As[mm * TK + kk] = a;
    }
    for (var i = li; i < TN * TK; i += 128u) {
      ${o.bOrder === 'k' ? 'let kk = i % TK; let nn = i / TK;' : 'let nn = i % TN; let kk = i / TN;'}
      let gn = n0 + nn; let gk = k0 + kk;
      var b = 0.0;
      if (gn < N && gk < K) { b = loadB(z, gk, gn); }
      Bs[nn * TK + kk] = b;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < TK; kk += 8u) {
${body}    }
    workgroupBarrier();
  }
${store}  workgroupBarrier();
  for (var i = li; i < TM * TN; i += 128u) {
    let mm = i / TN; let nn = i % TN; let m = m0 + mm; let n = n0 + nn;
    if (m < M && n < N) { emit(m, n, z, Cs[mm * TN + nn], Cs[(mm ^ 1u) * TN + nn]); }
  }
}`;
    return { code, bindings, dispatch: [ceil(o.N, TN), ceil(o.M, TM), o.Z] };
  }
  const { TM, TN, TK, RM } = v;
  const NT = (TN / 4) * (TM / RM);
  // B tile: each thread writes whole vec4s (a per-component write into a shared vec4 is a read-modify-write race on Metal)
  const bIdx = o.bOrder === 'k' ? 'let kk = i % TK; let n4 = i / TK;' : 'let n4 = i % (TN / 4u); let kk = i / (TN / 4u);';
  const code = head + 'const TM = ' + TM + 'u; const TN = ' + TN + 'u; const TK = ' + TK + 'u; const RM = ' + RM + 'u; const NT = ' + NT + 'u;\n' + `
var<workgroup> As: array<f32, ${TM * TK}>;
var<workgroup> Bs: array<vec4<f32>, ${TK * TN / 4}>;
@compute @workgroup_size(${TN / 4}, ${TM / RM})
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let m0 = wid.y * TM; let n0 = wid.x * TN; let z = wid.z;
  var acc: array<vec4<f32>, RM>;
  for (var k0 = 0u; k0 < K; k0 += TK) {
    for (var i = li; i < TM * TK; i += NT) {
      let kk = i % TK; let mm = i / TK; let gm = m0 + mm; let gk = k0 + kk;
      var a = 0.0;
      if (gm < M && gk < K) { a = f32(W[AOFF + gm * K + gk]); }
      As[kk * TM + mm] = a;
    }
    for (var i = li; i < TK * TN / 4u; i += NT) {
      ${bIdx}
      let gn = n0 + n4 * 4u; let gk = k0 + kk;
      var b = vec4<f32>(0.0);
      if (gk < K) { for (var c = 0u; c < 4u; c++) { if (gn + c < N) { b[c] = loadB(z, gk, gn + c); } } }
      Bs[kk * (TN / 4u) + n4] = b;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < TK; kk++) {
      let b = Bs[kk * (TN / 4u) + lid.x];
      for (var r = 0u; r < RM; r++) {
        acc[r] = fma(vec4<f32>(As[kk * TM + lid.y * RM + r]), b, acc[r]);
      }
    }
    workgroupBarrier();
  }
  for (var r = 0u; r < RM; r++) {
    let m = m0 + lid.y * RM + r;
    for (var c = 0u; c < 4u; c++) {
      let n = n0 + lid.x * 4u + c;
      if (m < M && n < N) { emit(m, n, z, acc[r][c], acc[r ^ 1u][c]); }
    }
  }
}`;
  return { code, bindings, dispatch: [ceil(o.N, TN), ceil(o.M, TM), o.Z] };
}

// ---------------- Conv1d on a prefixed channels-first buffer (implicit GEMM) ----------------
// X: [B][Cin][P + T] (P = KW-1 previous samples = the streaming state), Y: [B][C][PY + T*S] (PY = consumer's prefix).
// S > 1 = polyphase ConvTranspose: Cout = C*S (channel co*S + r = phase r) and the store interleaves (depth-to-space).
// eluIn: ELU on load; res: residual R [B][Cout][res.P + T] added before eluOut.
export function conv1d({ B, Cin, Cout, KW, T, S = 1, PY = 0, eluIn = false, eluOut = false, res = null, wOff, bOff, variant, dt = 'f32' }) {
  const LX = T + KW - 1, C = Cout / S, LY = PY + T * S;
  const bLoad = 'let ci = k / ' + KW + 'u; let kk = k % ' + KW + 'u; let v = f32(X[(z * ' + Cin + 'u + ci) * ' + LX + 'u + n + kk]); return ' + (eluIn ? eluExpr('v') : 'v') + ';';
  const T_ = dt === 'f16' ? 'f16' : 'f32';
  let emit;
  if (S > 1) emit = 'let co = m / ' + S + 'u; let r = m % ' + S + 'u; let y = v + f32(W[' + bOff + 'u + co]);' +
    ' Y[(z * ' + C + 'u + co) * ' + LY + 'u + ' + PY + 'u + n * ' + S + 'u + r] = ' + T_ + '(' + (eluOut ? eluExpr('y') : 'y') + ');';
  else emit = 'var y = v + f32(W[' + bOff + 'u + m]);' + (res ? ' y = y + f32(R[(z * ' + Cout + 'u + m) * ' + (res.P + T) + 'u + ' + res.P + 'u + n]);' : '') +
    ' Y[(z * ' + Cout + 'u + m) * ' + LY + 'u + ' + PY + 'u + n] = ' + T_ + '(' + (eluOut ? eluExpr('y') : 'y') + ');';
  const extra = '@group(0) @binding(2) var<storage, read_write> Y: array<' + T_ + '>;\n' + (res ? '@group(0) @binding(3) var<storage, read> R: array<' + T_ + '>;\n' : '');
  return gemm({ M: Cout, N: T, K: Cin * KW, Z: B, aOff: wOff, bLoad, bOrder: 'n', emit, extra, bindings: ['Y', ...(res ? ['R'] : [])], variant, dt, pair: false });
}

// ---------------- Linear on tokens [rows][K] (channels-last) ----------------
// kind: 'qkv' (RoPE + exact power-of-two q scale; writes Q | K ring | V ring), 'gelu', 'resid' (Y += ls*v in place),
// 'resid_cf' (Y channels-first with prefix PY = R + ls*v; hands the transformer output straight to the conv stack)
export function linear({ rows, K, M, wOff, kind, NT, B, H = 8, D = 64, ring, qScale = 0.125, lsOff, PY = 0, variant }) {
  const bLoad = 'return X[n * ' + K + 'u + k];';
  let emit, extra = '@group(0) @binding(2) var<storage, read_write> Y: array<f32>;\n', bindings = ['Y'], pair = false;
  if (kind === 'qkv') {
    pair = true;
    extra += '@group(0) @binding(3) var<storage, read> U: array<f32>;\n';
    bindings.push('U');
    const QN = B * H * NT * D, KN = B * H * ring * D;
    emit = `let which = m / ${H * D}u; let h = (m % ${H * D}u) / ${D}u; let d = m % ${D}u;
      let b = n / ${NT}u; let t = n % ${NT}u; let p0 = u32(U[0]);
      if (which == 2u) { Y[${QN + KN}u + ((b * ${H}u + h) * ${ring}u + (p0 + t) % ${ring}u) * ${D}u + d] = v; return; }
      let c = U[4u + t * ${D}u + d / 2u]; let s = U[4u + t * ${D}u + ${D / 2}u + d / 2u];
      var o = 0.0;
      if ((d & 1u) == 0u) { o = v * c - vp * s; } else { o = vp * s + v * c; }
      if (which == 0u) { Y[((b * ${H}u + h) * ${NT}u + t) * ${D}u + d] = o * ${qScale}; }
      else { Y[${QN}u + ((b * ${H}u + h) * ${ring}u + (p0 + t) % ${ring}u) * ${D}u + d] = o; }`;
  } else if (kind === 'gelu') {
    emit = 'let u = clamp(0.7978845608028654 * (v + 0.044715 * (v * (v * v))), -15.0, 15.0); Y[n * ' + M + 'u + m] = 0.5 * (v * (1.0 + tanh(u)));';
  } else if (kind === 'resid') {
    emit = 'Y[n * ' + M + 'u + m] = Y[n * ' + M + 'u + m] + W[' + lsOff + 'u + m] * v;';
  } else if (kind === 'resid_cf') {
    extra += '@group(0) @binding(3) var<storage, read> R: array<f32>;\n';
    bindings.push('R');
    emit = 'let b = n / ' + NT + 'u; let t = n % ' + NT + 'u; Y[(b * ' + M + 'u + m) * ' + (PY + NT) + 'u + ' + PY + 'u + t] = R[n * ' + M + 'u + m] + W[' + lsOff + 'u + m] * v;';
  } else throw new Error('linear kind ' + kind);
  return gemm({ M, N: rows, K, Z: 1, aOff: wOff, bLoad, bOrder: 'k', emit, extra, bindings, variant, pair });
}

// ---------------- LayerNorm over C-wide token rows (one 64-thread workgroup per row) ----------------
export function layerNorm({ rows, C = 512, gOff, bOff, eps = 1e-5 }) {
  const PER = C / 64;
  const code = `
@group(0) @binding(0) var<storage, read> W: array<f32>;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
var<workgroup> red: array<f32, 64>;
fn reduce(li: u32, v: f32) -> f32 {
  red[li] = v; workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) { if (li < s) { red[li] = red[li] + red[li + s]; } workgroupBarrier(); }
  let r = red[0]; workgroupBarrier(); return r;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let row = wid.x + wid.y * 65535u;
  var x: array<f32, ${PER}>; var s = 0.0;
  let ok = row < ${rows}u;
  if (ok) { for (var i = 0u; i < ${PER}u; i++) { x[i] = X[row * ${C}u + li + i * 64u]; s += x[i]; } }
  let mean = reduce(li, s) / ${C}.0;
  var q = 0.0;
  for (var i = 0u; i < ${PER}u; i++) { let d = x[i] - mean; q += d * d; }
  let rstd = inverseSqrt(reduce(li, q) / ${C}.0 + ${eps});
  if (ok) { for (var i = 0u; i < ${PER}u; i++) { let c = li + i * 64u; Y[row * ${C}u + c] = (x[i] - mean) * rstd * W[${gOff}u + c] + W[${bOff}u + c]; } }
}`;
  return { code, bindings: ['W', 'X', 'Y'], dispatch: [Math.min(rows, 65535), ceil(rows, 65535), 1] };
}

// ---------------- Causal attention with a capped context over a ring KV cache ----------------
// QKV = Q [B][H][NT][D] (pre-scaled) | K ring [B][H][ring][D] | V ring. Query t has absolute position p0 + t (U[0] = p0)
// and sees keys at positions (p - ctx, p]. Output A: tokens [B*NT][H*D]. QB queries per 64-thread workgroup; only the
// <= ctx-1+QB keys in the window are touched (the ONNX graph computes the full N x L score matrix and masks it).
export function attention({ B, NT, H = 8, D = 64, ring, ctx = 250, QB = 8 }) {
  const NK = ctx - 1 + QB, TPR = 64 / QB, DPT = D / TPR, QN = B * H * NT * D, KN = B * H * ring * D;
  if (ring < NT + ctx - 1) throw new Error('ring too small');
  const code = `
@group(0) @binding(0) var<storage, read> QKV: array<f32>;
@group(0) @binding(1) var<storage, read_write> A: array<f32>;
@group(0) @binding(2) var<storage, read> U: array<f32>;
const QB = ${QB}u; const NK = ${NK}u; const TPR = ${TPR}u; const DPT = ${DPT}u; const NT = ${NT}u; const RING = ${ring}u; const CTX = ${ctx}u;
var<workgroup> Qs: array<vec4<f32>, ${QB * D / 4}>;
var<workgroup> S: array<f32, ${QB * NK}>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let t0 = wid.x * QB; let h = wid.y; let b = wid.z; let bh = b * ${H}u + h;
  let p0 = u32(U[0]);
  for (var i = li; i < QB * ${D / 4}u; i += 64u) {
    let q = i / ${D / 4}u; let c = i % ${D / 4}u; var v = vec4<f32>(0.0);
    if (t0 + q < NT) { let o = (bh * NT + t0 + q) * ${D}u + c * 4u; v = vec4<f32>(QKV[o], QKV[o + 1u], QKV[o + 2u], QKV[o + 3u]); }
    Qs[i] = v;
  }
  let P0 = p0 + t0;
  let jmin = select(0u, P0 + 1u - CTX, P0 + 1u >= CTX);
  let qlast = min(t0 + QB, NT) - 1u;
  let nk = p0 + qlast - jmin + 1u;
  workgroupBarrier();
  for (var j = li; j < nk; j += 64u) {
    let pos = jmin + j;
    let kb = ${QN}u + (bh * RING + pos % RING) * ${D}u;
    var kr: array<vec4<f32>, ${D / 4}>;
    for (var c = 0u; c < ${D / 4}u; c++) { kr[c] = vec4<f32>(QKV[kb + 4u * c], QKV[kb + 4u * c + 1u], QKV[kb + 4u * c + 2u], QKV[kb + 4u * c + 3u]); }
    for (var q = 0u; q < QB; q++) {
      let P = P0 + q; var s = ${NEG};
      if (pos <= P && P - pos < CTX && t0 + q < NT) {
        var acc = 0.0;
        for (var c = 0u; c < ${D / 4}u; c++) { acc += dot(Qs[q * ${D / 4}u + c], kr[c]); }
        s = acc;
      }
      S[q * NK + j] = s;
    }
  }
  workgroupBarrier();
  let q = li / TPR; let l = li % TPR;
  var mx = ${NEG};
  for (var j = l; j < nk; j += TPR) { mx = max(mx, S[q * NK + j]); }
  red[li] = mx; workgroupBarrier();
  for (var s = TPR / 2u; s > 0u; s = s >> 1u) { if (l < s) { red[li] = max(red[li], red[li + s]); } workgroupBarrier(); }
  mx = red[q * TPR]; workgroupBarrier();
  var sum = 0.0;
  for (var j = l; j < nk; j += TPR) { let e = exp(S[q * NK + j] - mx); S[q * NK + j] = e; sum += e; }
  red[li] = sum; workgroupBarrier();
  for (var s = TPR / 2u; s > 0u; s = s >> 1u) { if (l < s) { red[li] = red[li] + red[li + s]; } workgroupBarrier(); }
  sum = red[q * TPR]; workgroupBarrier();
  let d0 = l * DPT;
  var acc: array<vec4<f32>, ${DPT / 4}>;
  for (var j = 0u; j < nk; j++) {
    let p = S[q * NK + j];
    let vb = ${QN + KN}u + (bh * RING + (jmin + j) % RING) * ${D}u + d0;
    for (var c = 0u; c < ${DPT / 4}u; c++) { acc[c] = fma(vec4<f32>(p), vec4<f32>(QKV[vb + 4u * c], QKV[vb + 4u * c + 1u], QKV[vb + 4u * c + 2u], QKV[vb + 4u * c + 3u]), acc[c]); }
  }
  if (t0 + q < NT) {
    let o = (b * NT + t0 + q) * ${H * D}u + h * ${D}u + d0;
    let inv = 1.0 / sum;
    for (var c = 0u; c < ${DPT / 4}u; c++) { for (var e = 0u; e < 4u; e++) { A[o + 4u * c + e] = acc[c][e] * inv; } }
  }
}`;
  return { code, bindings: ['QKV', 'A', 'U'], dispatch: [ceil(NT, QB), H, B] };
}

// ---------------- latent -> denorm -> quantizer 1x1 conv -> depthwise polyphase upsample (x S) -> tokens ----------------
// LAT [B][T][L]; PQI/PQO [B][C] = the previous frame's quantizer output (streaming state, ping-pong buffers).
export function latentUp({ B, T, C = 512, L = 32, S = 16, stdOff, meanOff, qOff, upOff }) {
  const code = `
@group(0) @binding(0) var<storage, read> W: array<f32>;
@group(0) @binding(1) var<storage, read> LAT: array<f32>;
@group(0) @binding(2) var<storage, read_write> Z: array<f32>;
@group(0) @binding(3) var<storage, read> PQI: array<f32>;
@group(0) @binding(4) var<storage, read_write> PQO: array<f32>;
fn qv(b: u32, u: u32, c: u32) -> f32 {
  var a = 0.0;
  for (var i = 0u; i < ${L}u; i++) { a = fma(W[${qOff}u + c * ${L}u + i], LAT[(b * ${T}u + u) * ${L}u + i] * W[${stdOff}u + i] + W[${meanOff}u + i], a); }
  return a;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x; let u = gid.y; let b = gid.z;
  if (c >= ${C}u) { return; }
  let qu = qv(b, u, c);
  var qp = PQI[b * ${C}u + c];
  if (u > 0u) { qp = qv(b, u - 1u, c); }
  for (var r = 0u; r < ${S}u; r++) {
    Z[(b * ${T * S}u + u * ${S}u + r) * ${C}u + c] = qu * W[${upOff}u + c * ${2 * S}u + r] + qp * W[${upOff}u + c * ${2 * S}u + ${S}u + r];
  }
  if (u == ${T - 1}u) { PQO[b * ${C}u + c] = qu; }
}`;
  return { code, bindings: ['W', 'LAT', 'Z', 'PQI', 'PQO'], dispatch: [ceil(C, 64), T, B] };
}

// ---------------- streaming state: copy the last P samples of every row into its prefix ----------------
/** Streaming conv state kept outside the activation buffer, so activations can share memory by liveness.
 *  dir 'save': TAIL[row][p] = BUF[row][T + p] (last P columns); 'load': BUF[row][p] = TAIL[row][p]. Same values as tailCopy. */
export function tailIO({ rows, P, T, dir }) {
  const groups = ceil(rows * P, 64);
  const code = `
@group(0) @binding(0) var<storage, read_write> ${dir === 'save' ? 'TAIL' : 'BUF'}: array<f32>;
@group(0) @binding(1) var<storage, read> ${dir === 'save' ? 'BUF' : 'TAIL'}: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * ${Math.min(groups, 65535) * 64}u;
  if (i >= ${rows * P}u) { return; }
  let row = i / ${P}u; let p = i % ${P}u;
  ${dir === 'save' ? `TAIL[i] = BUF[row * ${P + T}u + ${T}u + p];` : `BUF[row * ${P + T}u + p] = TAIL[i];`}
}`;
  return { code, bindings: dir === 'save' ? ['TAIL', 'BUF'] : ['BUF', 'TAIL'], dispatch: [Math.min(groups, 65535), ceil(groups, 65535), 1] };
}

export function tailCopy({ rows, P, T }) {
  const groups = ceil(rows * P, 64);
  const code = `
@group(0) @binding(0) var<storage, read_write> BUF: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * ${Math.min(groups, 65535) * 64}u;
  if (i >= ${rows * P}u) { return; }
  let row = i / ${P}u; let p = i % ${P}u;
  BUF[row * ${P + T}u + p] = BUF[row * ${P + T}u + ${T}u + p];
}`;
  return { code, bindings: ['BUF'], dispatch: [Math.min(groups, 65535), ceil(groups, 65535), 1] };
}
