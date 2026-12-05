# Requests to the host owner (P3-A) from the footprint work

**Status (P3-F, 5 Dec): all six are in the product.** 1: `releaseAfterMs` (default 5000, per model through
`speak`/`load_model`, 0 = keep), `Resources.loaded[].state` `'released'`, `timings.reload` + `timings.loadMs`; also on
`pagehide`. 2: `dispose()` in the gpu adapter. 3: `TierFiles.rows()` + `lut: 'rows'` in the recipe. 4: `TierFiles` chunks
1 MiB. 5: `mimiBlock: 8` default in the wasm adapter (passed to `synth`, where the engine reads it). 6: `resources()` never
starts a worker; released models are listed with 0 bytes. Measured in the product: `docs/footprint.md`, "Product".

Each request is what the engine side needs from `public/host/**`, `public/engine/host-worker.js` or `public/engine/adapters/**`
to reach the measured footprint in the product. Numbers come from `bench/footprint/results.jsonl` (lab page: `bench/footprint/lab/`)
and are summarised in `docs/footprint.md`.

## 1. Release a model a few seconds after its last request (biggest lever: loaded-idle)

The host already has `idleUnloadMs` (default 60000) that terminates the model's worker. That is the right mechanism. Please:

- Default it to **5000 ms** (agents call `speak()` in bursts; between bursts the page should cost nothing). Measured on the
  lab page with the same engines: loaded-idle drops from about +400 to +560 MiB (GPU tier) to the page-open level (+0 to +5 MiB
  above about:blank), idle CPU to 0, and the worker plus GPU device are gone within about 1 s.
- Re-load on the next `speak()` is the cost: about 130 to 230 ms on the GPU tier with a warm shader cache (OPFS read about
  60 to 100 ms, upload about 10 ms, shader compile about 40 ms); the warm 30 s-script time of back-to-back requests is unchanged.
  Report it as `timings.loadMs` (or similar) on the `SpeakResult` of the request that paid it, so agents can see it.
- Keep `0 = never unload` for callers who want the old behaviour.
- The idle timer must be the only timer: no polling while idle (none seen in host.js today; keep it that way).

## 2. Call the engine's `dispose()` on unload (GPU tier)

`PocketGpuEngine` now has `dispose()` (frees every GPU buffer, closes the LUT reader, destroys the device). In
`adapters/indus-pocket.js`, `unload()` should call `e.dispose()` instead of only `e.gpu?.device.destroy()`.

## 3. Token-embedding rows straight from storage (GPU tier, -16 MiB host memory for the model's lifetime)

`PocketGpuEngine.init({ source, opts: { lut: 'rows' } })` reads the 16.4 MB `text-lut.bin` row by row at request time
(4 KiB per token, about 200 rows per request) instead of holding it on the host. It needs one more method on `TierFiles`:

```js
/** Opens a file for random-access reads that outlive init. read(offset, dest: ArrayBufferView) must be synchronous
 *  (a FileSystemSyncAccessHandle in the worker); close() releases it. */
async rows(path) -> { read(offset, dest), close() }
```

With OPFS this is `createSyncAccessHandle()` on the shard that holds the file (the LUT is a single 15.6 MiB shard, below the
24 MiB shard size, so one handle covers it; a multi-shard version would map offset to shard). Then pass `lut: 'rows'` in the
gpu tier's `options` in the registry (or default it in the adapter). Without `rows`, the engine falls back to the old path.

## 4. Stream shards in chunks of at most 1 MiB (GPU tier)

`TierFiles.chunks()` reads 16 MiB at a time. The lab measured the GPU tier with 1 MiB chunks through the engine's staging
ring (4 x 1 MiB). 16 MiB chunks were not measured; they add up to one 16 MiB buffer per in-flight read during load only.

## 5. WASM tier: pass `mimiBlock: 8`

The Mimi decoder at 8 frames per call: loaded-idle -16%, peak -6%, warm time +1 to +3%, PCM SNR 158.7 dB against the default
(same stop frames). One decoder worker or ORT arena off did not pay (see `docs/footprint.md`). The release policy (request 1)
is the lever that matters on this tier: 1366 to 29 MiB idle, reload about 1 s.

## 6. `resources()` while released

After release there is no worker; `resources().loaded` should list nothing (or the model with `state: 'released'`) and
`memory.gpuBytes` should be 0. Please do not spawn a worker just to answer `resources()`.
