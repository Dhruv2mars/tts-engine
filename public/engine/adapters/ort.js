// @ts-check
// Shared by adapters that run ONNX graphs: loads the vendored onnxruntime-web (WASM backend only) from this origin.
/** @param {{ baseUrl: string, threads: number, crossOriginIsolated: boolean }} ctx */
export async function initOrt(ctx) {
  const wasmPaths = new URL('vendor/ort/', ctx.baseUrl).href;
  const ort = await import(wasmPaths + 'ort.wasm.min.mjs');
  ort.env.wasm.wasmPaths = wasmPaths;
  ort.env.wasm.numThreads = ctx.crossOriginIsolated ? ctx.threads : 1;
  ort.env.wasm.proxy = false;
  return { ort, sessionOptions: { executionProviders: ['wasm'], graphOptimizationLevel: 'all' } };
}

/** Releases every ONNX Runtime session passed (ignores nulls and errors). @param {any[]} sessions */
export async function release(...sessions) { for (const s of sessions) { try { await s?.release?.(); } catch { /* already gone */ } } }
