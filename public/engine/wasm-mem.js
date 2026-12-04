// @ts-check
// WASM heap accounting for this worker: records every WebAssembly.Memory created here (by JS, e.g. Emscripten pthread
// builds such as ONNX Runtime, or exported by an instance, e.g. single-threaded Emscripten modules such as espeak-ng).
// Import before any WASM module loads. wasmHeapBytes() = current size of all of them.
const W = /** @type {any} */ (WebAssembly);
/** @type {Set<WeakRef<WebAssembly.Memory>>} */
const mems = new Set();
/** @type {WeakSet<WebAssembly.Memory>} */
const seen = new WeakSet();
/** @param {any} m */
const track = (m) => { if (m instanceof W.Memory && !seen.has(m)) { seen.add(m); mems.add(new WeakRef(m)); } };
/** @param {any} r */
const fromInstance = (r) => { const inst = r?.instance ?? r; for (const v of Object.values(inst?.exports ?? {})) track(v); return r; };

if (!W.__ttsMemTracked) {
  W.__ttsMemTracked = true;
  W.Memory = new Proxy(W.Memory, { construct(t, args, nt) { const m = Reflect.construct(t, args, nt); track(m); return m; } });
  W.Instance = new Proxy(W.Instance, { construct(t, args, nt) { const i = Reflect.construct(t, args, nt); fromInstance(i); for (const v of Object.values(args[1] ?? {})) for (const x of Object.values(/** @type {any} */ (v) ?? {})) track(x); return i; } });
  const inst = W.instantiate, stream = W.instantiateStreaming;
  /** @param {any[]} a */
  const importsOf = (a) => { for (const v of Object.values(a[1] ?? {})) for (const x of Object.values(/** @type {any} */ (v) ?? {})) track(x); };
  W.instantiate = function (/** @type {any[]} */ ...a) { importsOf(a); return inst.apply(this, a).then(fromInstance); };
  if (stream) W.instantiateStreaming = function (/** @type {any[]} */ ...a) { importsOf(a); return stream.apply(this, a).then(fromInstance); };
}

export function wasmHeapBytes() {
  let n = 0;
  for (const r of mems) { const m = r.deref(); if (!m) { mems.delete(r); continue; } n += m.buffer.byteLength; }
  return n;
}
