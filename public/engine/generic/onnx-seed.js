// @ts-check
// Seeding ONNX graphs that sample noise inside the graph (RandomNormal[Like] / RandomUniform[Like], e.g. VITS / MMS-TTS).
// Without a "seed" attribute ONNX Runtime seeds those kernels from the clock, so the same text gives different audio on
// every run. withSeed() rewrites the ModelProto so every such top-level node carries seed = base + i; a session created
// from those bytes produces the same noise sequence each time, so one fresh session per request makes output a pure
// function of (text, seed). Minimal protobuf rewrite: only the touched nodes and their enclosing lengths change.
const RANDOM = new Set(['RandomNormal', 'RandomNormalLike', 'RandomUniform', 'RandomUniformLike']);

/** @param {Uint8Array} b @param {number} p @returns {[number, number]} */
function varint(b, p) { let x = 0, s = 0, c; do { c = b[p++]; x += (c & 0x7f) * 2 ** s; s += 7; } while (c & 0x80); return [x, p]; }
/** @param {number} n */
function enc(n) { const out = []; do { let c = n % 128; n = Math.floor(n / 128); if (n) c |= 0x80; out.push(c); } while (n); return out; }

/** @param {Uint8Array} b @param {number} start @param {number} end */
function* fields(b, start, end) {
  let p = start;
  while (p < end) {
    const s = p; let k; [k, p] = varint(b, p);
    const f = Math.floor(k / 8), w = k & 7;
    if (w === 0) { [, p] = varint(b, p); yield { f, w, s, d: p, e: p }; }
    else if (w === 2) { let l; [l, p] = varint(b, p); yield { f, w, s, d: p, e: p + l }; p += l; }
    else if (w === 5) { p += 4; yield { f, w, s, d: p - 4, e: p }; }
    else if (w === 1) { p += 8; yield { f, w, s, d: p - 8, e: p }; }
    else throw new Error('unsupported protobuf wire type ' + w);
  }
}
const text = (/** @type {Uint8Array} */ b, /** @type {number} */ s, /** @type {number} */ e) => new TextDecoder().decode(b.subarray(s, e));

/** Number of top-level random nodes (0 = output does not depend on the clock). @param {Uint8Array} model */
export function randomNodes(model) {
  let n = 0;
  for (const g of fields(model, 0, model.length)) if (g.f === 7 && g.w === 2) for (const nd of fields(model, g.d, g.e)) if (nd.f === 1 && nd.w === 2) {
    for (const x of fields(model, nd.d, nd.e)) if (x.f === 4 && RANDOM.has(text(model, x.d, x.e))) n++;
  }
  return n;
}

/** A copy of the model with seed attributes set on its top-level random nodes. @param {Uint8Array} model @param {number} seed */
export function withSeed(model, seed) {
  /** @type {(Uint8Array | number[])[]} */ const parts = [];
  let i = 0;
  for (const g of fields(model, 0, model.length)) {
    if (!(g.f === 7 && g.w === 2)) { parts.push(model.subarray(g.s, g.e)); continue; }
    /** @type {(Uint8Array | number[])[]} */ const gp = [];
    for (const nd of fields(model, g.d, g.e)) {
      let isRandom = false;
      if (nd.f === 1 && nd.w === 2) for (const x of fields(model, nd.d, nd.e)) if (x.f === 4 && RANDOM.has(text(model, x.d, x.e))) isRandom = true;
      if (!isRandom) { gp.push(model.subarray(nd.s, nd.e)); continue; }
      /** @type {(Uint8Array | number[])[]} */ const np = [];
      for (const x of fields(model, nd.d, nd.e)) {
        if (x.f === 5 && x.w === 2) { let name = ''; for (const a of fields(model, x.d, x.e)) if (a.f === 1) name = text(model, a.d, a.e); if (name === 'seed') continue; }
        np.push(model.subarray(x.s, x.e));
      }
      const f = new Uint8Array(4); new DataView(f.buffer).setFloat32(0, (seed + i++) % 16777216, true); // exact in float32
      const attr = [0x0a, 4, 0x73, 0x65, 0x65, 0x64, 0x15, ...f, 0xa0, 0x01, 0x01]; // name "seed", f, type FLOAT
      np.push([0x2a, ...enc(attr.length), ...attr]);
      const body = concat(np);
      gp.push([0x0a, ...enc(body.length)], body);
    }
    const body = concat(gp);
    parts.push([0x3a, ...enc(body.length)], body);
  }
  return concat(parts);
}

/** @param {(Uint8Array | number[])[]} parts */
function concat(parts) {
  let n = 0; for (const p of parts) n += p.length;
  const out = new Uint8Array(n); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
