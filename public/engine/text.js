// Text front-end pieces shared by browser worker and native Node bench.
// No dependencies: SentencePiece .model parser + BPE encoder, safetensors reader, chunker, RNG.

const td = new TextDecoder();

// --- minimal protobuf reader for sentencepiece ModelProto { repeated SentencePiece pieces = 1 } ---
function readVarint(b, p) {
  let v = 0, s = 0, c;
  do { c = b[p.i++]; v += (c & 0x7f) * 2 ** s; s += 7; } while (c & 0x80);
  return v;
}
function* fields(b, start, end) {
  const p = { i: start };
  while (p.i < end) {
    const tag = readVarint(b, p), f = Math.floor(tag / 8), wt = tag & 7;
    if (wt === 0) yield [f, wt, readVarint(b, p)];
    else if (wt === 1) { yield [f, wt, p.i]; p.i += 8; }
    else if (wt === 5) { yield [f, wt, p.i]; p.i += 4; }
    else if (wt === 2) { const n = readVarint(b, p); yield [f, wt, p.i, p.i + n]; p.i += n; }
    else throw new Error('protobuf wire type ' + wt);
  }
}

export class SentencePieceBPE {
  constructor(modelBytes) {
    const b = modelBytes instanceof Uint8Array ? modelBytes : new Uint8Array(modelBytes);
    const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
    this.pieces = []; this.index = new Map(); this.unk = 0;
    for (const [f, wt, s, e] of fields(b, 0, b.length)) {
      if (f !== 1 || wt !== 2) continue;
      let piece = '', score = 0, type = 1;
      for (const [f2, wt2, s2, e2] of fields(b, s, e)) {
        if (f2 === 1) piece = td.decode(b.subarray(s2, e2));
        else if (f2 === 2) score = dv.getFloat32(s2, true);
        else if (f2 === 3) type = s2;
      }
      const id = this.pieces.length;
      this.pieces.push(piece);
      if (type === 2) this.unk = id;
      if (type === 1 || type === 4) this.index.set(piece, { id, score });
    }
  }
  normalize(text) {
    // nmt_nfkc + remove_extra_whitespaces + add_dummy_prefix + escape_whitespaces
    const t = text.normalize('NFKC').replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f​﻿]/g, '')
      .replace(/\s+/g, ' ').trim();
    return t ? '▁' + t.replace(/ /g, '▁') : '';
  }
  encodePieces(text) {
    let sym = Array.from(this.normalize(text));
    for (;;) {
      let best = -1, bestScore = -Infinity;
      for (let i = 0; i + 1 < sym.length; i++) {
        const m = this.index.get(sym[i] + sym[i + 1]);
        if (m && m.score > bestScore) { bestScore = m.score; best = i; }
      }
      if (best < 0) break;
      sym.splice(best, 2, sym[best] + sym[best + 1]);
    }
    return sym;
  }
  encode(text) {
    return this.encodePieces(text).map((s) => this.index.get(s)?.id ?? this.unk);
  }
}

export function readSafetensors(bytes) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const n = Number(dv.getBigUint64(0, true));
  const header = JSON.parse(td.decode(b.subarray(8, 8 + n)));
  const out = {};
  for (const [k, v] of Object.entries(header)) {
    if (k === '__metadata__') continue;
    const [s, e] = v.data_offsets;
    const raw = b.slice(8 + n + s, 8 + n + e); // copy => aligned
    out[k] = { dtype: v.dtype, shape: v.shape, data: v.dtype === 'F32' ? new Float32Array(raw.buffer) : raw };
  }
  return out;
}

// Deterministic Gaussian source (mulberry32 + Box-Muller) so the same text+voice+seed gives the same file.
export function gaussian(seed) {
  let a = seed >>> 0, spare = null;
  const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    let x, y, r; do { x = 2 * u() - 1; y = 2 * u() - 1; r = x * x + y * y; } while (r >= 1 || r === 0);
    const m = Math.sqrt((-2 * Math.log(r)) / r); spare = y * m; return x * m;
  };
}

// Split into sentences, then pack words so each chunk stays within maxTokens.
export function chunkText(text, countTokens, maxTokens) {
  const sentences = text.replace(/\s+/g, ' ').trim().match(/[^.!?।\n]+[.!?।]*\s*/g) || [];
  const chunks = [];
  let cur = '';
  const push = () => { if (cur.trim()) chunks.push(cur.trim()); cur = ''; };
  for (const s of sentences) {
    if (countTokens((cur + ' ' + s).trim()) <= maxTokens) { cur = (cur + ' ' + s).trim(); continue; }
    push();
    if (countTokens(s) <= maxTokens) { cur = s.trim(); continue; }
    for (const w of s.trim().split(' ')) {
      if (countTokens(w) > maxTokens) throw new Error('word too long for one chunk: ' + w.slice(0, 40));
      if (countTokens((cur + ' ' + w).trim()) > maxTokens) push();
      cur = (cur + ' ' + w).trim();
    }
    push();
  }
  push();
  return chunks;
}

export const hasDigits = (t) => /[0-9०-९]/.test(t);
export const scriptStats = (t) => ({
  devanagari: (t.match(/[ऀ-ॿ]/g) || []).length,
  latin: (t.match(/[A-Za-z]/g) || []).length,
});
