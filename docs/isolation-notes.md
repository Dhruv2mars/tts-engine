# Cross-origin isolation and Hugging Face downloads (P3-A, engine host)

Decision (deploy/build.mjs reads the first header line below):

    Cross-Origin-Opener-Policy: same-origin
    Cross-Origin-Embedder-Policy: require-corp

## Finding

Models download straight from Hugging Face on a cross-origin isolated page with `require-corp`. `credentialless` is not
needed.

- The host fetches with `fetch(url, { credentials: 'omit', referrerPolicy: 'no-referrer', cache: 'no-store' })`. A
  cross-origin `fetch()` is a CORS request, and COEP `require-corp` accepts any response that passes the CORS check. CORP
  headers only matter for no-cors loads (`<img>`, `<script>` without crossorigin, etc.), which the host never makes.
- Hugging Face answers CORS on every hop (checked 2026-12-05 with curl and in headless Helium 158):
  - `https://huggingface.co/api/models/<id>[/revision/<rev>]?blobs=true`: `access-control-allow-origin: <origin>`.
  - `https://huggingface.co/<id>/resolve/<sha>/<path>` for LFS/Xet files: `302` to `https://us.aws.cdn.hf.co/xet-bridge-us/...`
    (signed URL), with `access-control-allow-origin: <origin>` on the 302 and `access-control-allow-origin: *` plus
    `access-control-expose-headers: *` on the CDN's `200`/`206`.
  - small (non-LFS) files: `307` to `/api/resolve-cache/models/<id>/<sha>/<path>` on huggingface.co, CORS on both.
  - datasets (`/datasets/<id>/resolve/...`, used for the SpeechT5 speaker embedding): same as models.
- Resume uses `Range: bytes=<n>-`, a CORS-safelisted request header (single range), so no preflight; the CDN answers
  `206` with `Content-Range`. Verified in the browser: `bun tools/selftest.mjs --resume` killed an MMS download at 12.5 MB
  and the next install resumed from 12.5 MB, fetching only the remaining 25.8 MB.
- Measured in headless Helium with the dev server's headers (COOP same-origin, COEP require-corp, CORP same-origin):
  Kokoro (95 MB), MMS (38 MB), SpeechT5 (178 MB), Supertonic 3 (401 MB) and the Indus Pocket originals all installed
  from Hugging Face; `crossOriginIsolated === true`, WASM threads on.
- Helium quirk (test harness only): a fresh headless profile reloads its first tab about 2 s after start if a cross-site
  request is in flight. tools/lib/browser.mjs waits 3 s after launch. Not seen in normal use.

## What P3-B (Vite dev server, frontend) needs

- Dev and preview servers: send `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`
  on every response (HTML, JS, workers, WASM), and serve `public/` unchanged (workers and WASM load by URL).
- If you add a Content-Security-Policy, `connect-src` must allow `https://huggingface.co` and the CDN it redirects to:
  `https://*.hf.co` (today `us.aws.cdn.hf.co`; Hugging Face has also used `cdn-lfs*.hf.co` and `cas-bridge.xethub.hf.co`).
  `worker-src 'self' blob:` (the generic loader and ONNX Runtime start blob/module workers), `script-src 'self' 'wasm-unsafe-eval'`.
- Run `bun run vendor` (`bun tools/vendor.mjs`) before `vite build` and before the dev server: it copies ONNX Runtime,
  Transformers.js from node_modules and eSpeak NG from `tools/espeak/dist/` (+ its source) into `public/vendor/` (git-ignored). Please wire it into the
  `build`/`dev` scripts (e.g. `"vendor": "bun tools/vendor.mjs"`, `"prebuild": "bun run vendor"`). It needs the
  devDependencies `onnxruntime-web` and `@huggingface/transformers` (added to package.json); `@echogarden/espeak-ng-emscripten`
  is now only the reference for `tools/espeak/parity.mjs`.
- `bun tools/pack.mjs` regenerates `public/recipes/index.json` and the `packs`/`lock` sections of the recipes (run it after
  changing a recipe or an adapter's imports). `--check` verifies without writing (needs network for the Hub lock check;
  `--offline` skips it).
- `public/registry.json` is gone: recipes (`public/recipes/*.json` + `public/recipes/index.json`) replace it. Nothing in
  `src/` should read it; use `createHost()` from `public/host/host.js` (export and path unchanged) and `listModels()` /
  `resolve()`.
- `createHost(options)`: `recipesUrl`, `packBaseUrl`, `idleUnloadMs` (default 5000 since P3-C's request, 0 disables), `threads`, `tiers`,
  `storage`, `serviceWorker`, `agentMemoryTimeoutMs`, `verifyOnLoad`, `downloadConcurrency`. The host registers
  `/sw.js` (offline shell) unless `serviceWorker: false`; if the Vite app wants its own service worker, pass false and
  keep sw.js's rule: never cache `/packs/*` or Hugging Face responses (OPFS holds them).
- ModelInfo carries one extra field beyond the contract: `tierNote` (string, optional) when a tier fell back (e.g. pack
  unreachable) or no tier runs. State events say the same in `detail`.

## What P3-D (Cloudflare) needs

- Same two headers on every HTML/JS/WASM response (`deploy/config.json` `coep: require-corp` matches).
- Publish `artifacts/packs/**` at `/packs/*` (not `/models/*` any more). Shards are content-addressed:
  `/packs/<pack-id>/<sha256>` with no extension; serve as `application/octet-stream`,
  `Cache-Control: public, max-age=31536000, immutable`, `Cross-Origin-Resource-Policy: same-origin` (same-origin fetch).
  Range support is optional (the host resumes with ranges when the server honours them, else restarts the file).
  Every shard is <= 24 MiB. Today: `indus-pocket-gpu-a705f9cd7438` (169.5 MB, 10 shards) and `indus-pocket-wasm-60f433ed7380`
  (172.9 MB, 9 shards). `bun tools/pack.mjs` deletes pack directories no recipe uses, so publish the directory as is.
  `artifacts/` is git-ignored: the shards are built by `bun tools/pack.mjs --models=<prototype models/ dir>` (or
  `PACK_MODELS`) on a machine that has the pack sources; the recipes pin every shard's sha256, so a rebuild is checked by
  `bun tools/pack.mjs --check` and the browser rejects any shard that does not match.
- The app no longer serves any model file: `artifacts/<model>/` directories and `/models/*` routes can go
  (`wrangler.jsonc` `run_worker_first: ["/models/*"]` -> `["/packs/*"]` if the Worker still handles shards).
  `deploy/validation/probe.js` still mentions `registry.json`.
- Pack base URL lives in one place: `public/recipes/index.json` `packBase` (written by tools/pack.mjs, constant `PACK_BASE`),
  overridable per page with `createHost({ packBaseUrl })`. Moving packs to a Hugging Face repo later = upload the shards
  there and set `packBase` to `https://huggingface.co/<repo>/resolve/<sha>/`.
- eSpeak NG (Kokoro's phonemizer) is now our own build of the pinned upstream release (`tools/espeak/build.sh`), run in
  its own Worker (`engine/espeak.js`) and served with its GPL source, so `vendor/espeak` is no longer withheld.
  `worker-src 'self'` covers it under a future CSP.

## P3-C footprint requests (bench/footprint/HOST-REQUESTS.md): status

1. Idle release: done. `idleUnloadMs` defaults to 5000; the reload cost shows in `SpeakResult.timings.loadMs`; `0` keeps models
   loaded; the idle timer is the only timer.
2. `dispose()` on unload: done (`adapters/indus-pocket.js` calls `e.dispose()` when the engine has it).
3. Embedding rows from storage: done. `TierFiles.rows(path)` (sync access handles per stored part, offset mapped across
   parts; in-memory fallback on Cache Storage), and the gpu tier's recipe options carry `{ "lut": "rows" }`.
4. Chunk size: `TierFiles.chunks()` now reads 1 MiB at a time (was 16 MiB).
5. WASM tier options: not applied yet; `docs/footprint.md` does not exist yet. Put the options in the recipe tier's
   `options` (`public/recipes/indus-pocket.json`, wasm tier); the adapter passes `ctx.options` to `PocketV2Engine.init` as `opts`.
6. `resources()` while released: it never spawns a worker; `loaded` is empty and `gpuBytes`/`wasmHeapBytes` are 0.
   `agentBytes` (`measureUserAgentSpecificMemory`) took 60 s in headless Helium, so with the default 8 s timeout it is
   usually `null`; pass `agentMemoryTimeoutMs` to wait longer.
