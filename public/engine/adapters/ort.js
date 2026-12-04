// @ts-check
// Shared by adapters that run ONNX graphs: loads the vendored onnxruntime-web (WASM backend only) from this origin.
/** @param {{ baseUrl: string, threads: number, crossOriginIsolated: boolean }} ctx @param {{ binary?: boolean }} [o] */
export async function initOrt(ctx, o = {}) {
  const wasmPaths = new URL('vendor/ort/', ctx.baseUrl).href, ortUrl = wasmPaths + 'ort.wasm.min.mjs';
  const ort = await import(ortUrl);
  ort.env.wasm.wasmPaths = wasmPaths;
  ort.env.wasm.numThreads = ctx.crossOriginIsolated ? ctx.threads : 1;
  ort.env.wasm.proxy = false;
  let wasmBinary;
  if (o.binary) { // fetched once and shared with helper workers (no second download or cache read)
    const r = await fetch(wasmPaths + 'ort-wasm-simd-threaded.wasm');
    if (!r.ok) throw new Error('ONNX Runtime wasm: HTTP ' + r.status);
    ort.env.wasm.wasmBinary = wasmBinary = new Uint8Array(await r.arrayBuffer());
  }
  return { ort, ortUrl, wasmPaths, wasmBinary, sessionOptions: { executionProviders: ['wasm'], graphOptimizationLevel: 'all' } };
}

/** Releases every ONNX Runtime session passed (ignores nulls and errors). @param {any[]} sessions */
export async function release(...sessions) { for (const s of sessions) { try { await s?.release?.(); } catch { /* already gone */ } } }
