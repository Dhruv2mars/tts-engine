# tts-engine

Text-to-speech that runs entirely in the browser. A model is a Hugging Face repo id (`owner/name` or
`owner/name@revision`): the browser downloads the original files straight from Hugging Face into OPFS, verifies them
against the Hub's hashes, and runs them on WebGPU or WASM. Nothing is inferred on a server, and this app never rehosts
original model files; it serves only code, recipes and accelerated packs (derived files, each shard <= 24 MiB).

The page exposes `window.ttsEngine` (`TtsHost`, see `src/contract.d.ts`), created by `createHost()` in
`public/host/host.js`, and `window.ttsEngineTools` (the agent tools in `src/agent/tools.ts`; `/?ui=0` skips the UI).
`/llms.txt` and `/agents.md` are generated from those tools by the build (`vite.config.ts`), never committed.

## For agents with a shell or an MCP client

Coding agents (Claude Code, Codex, ...) usually have no browser of their own, so `cli/tts-engine.mjs` bridges the gap: it
starts a local headless Chromium-family browser (Helium, Chrome, Chromium, Edge or Brave; `--browser` /
`TTS_ENGINE_BROWSER` to choose), opens the site in it and calls `window.ttsEngineTools` over the DevTools protocol. The
model still runs in that browser on the agent's machine. One file, no dependencies, Bun or Node 22+; the site serves it
as `/cli.mjs` and as an npm tarball `/cli.tgz` (built by `deploy/build.mjs`).

    curl -fsSL https://tts-engine.d2m.workers.dev/cli.mjs -o tts-engine.mjs
    bun tts-engine.mjs speak --model onnx-community/Kokoro-82M-v1.0-ONNX --text "Hello." --seed 7 -o hello.wav
    # -> {"ok":true,"path":".../hello.wav","sha256":"...","durationMs":...,"tier":"...","timings":{...},"bridge":{...}}
    bun tts-engine.mjs list | resolve <repo> | install <repo> | resources | tools | call <tool> '<json>' | status | stop
    npx -y https://tts-engine.d2m.workers.dev/cli.tgz speak ...        # without downloading the file first
    bunx --package https://tts-engine.d2m.workers.dev/cli.tgz tts-engine speak ...

A model whose licence restricts use (Supertonic 3, OpenRAIL-M) needs `--accept-license` (tools: `accept_license: true`)
for its first download; without it the call fails with `license_required` and a summary of the restrictions. The answer
is remembered in the browser profile, shared with the page's own licence panel. Ctrl-C or `--timeout` cancels the call in
the page; a cancelled download resumes on the next call. Many calls belong here (one warm page).

MCP (stdio): `tts-engine mcp` serves the site's tools, read from `ttsEngineTools.list()` at startup; `speak` writes the
file and returns its path, plus an audio content block when it is 1 MB or less.

    claude mcp add tts-engine -- npx -y https://tts-engine.d2m.workers.dev/cli.tgz mcp
    codex mcp add tts-engine -- npx -y https://tts-engine.d2m.workers.dev/cli.tgz mcp

or in `~/.codex/config.toml`:

    [mcp_servers.tts-engine]
    command = "npx"
    args = ["-y", "https://tts-engine.d2m.workers.dev/cli.tgz", "mcp"]
    startup_timeout_sec = 60

The browser profile (models cached in OPFS) is `~/.cache/tts-engine/profile` (`$XDG_CACHE_HOME`, `%LOCALAPPDATA%` on
Windows; `--home` to move it). The browser stays up in the background and exits after 5 idle minutes (`--idle`), so
repeated calls are warm; the MCP server holds it for its session; `--no-daemon` closes it after each call and
`tts-engine stop` closes it now. `--no-gpu` forces the CPU tier (separate profile, `profile-nogpu`). `--url` points it
at another deployment or a local server. Test: `bun cli/test.mjs [baseUrl]` (headless Helium; without a URL it builds
and serves the current tree).

## Quick start

    bun install
    bun run vendor          # bun tools/vendor.mjs: ONNX Runtime, eSpeak NG, Transformers.js -> public/vendor/
    bun tools/pack.mjs      # recipe index -> public/recipes/index.json, Hub lock; with --models=<dir> (or PACK_MODELS)
                            # also rebuilds the accelerated packs -> artifacts/packs/ (git-ignored) from their sources
    bun server.mjs          # dev server (COOP/COEP), until the Vite dev server replaces it
    bun tools/selftest.mjs  # headless Helium: every recipe on every tier, two generic repos, WebGPU on and off
    bun run build           # Vite: the app + public/ + generated /llms.txt, /agents.md -> dist/
    bun bench/agent-e2e/run.mjs   # agent e2e (UI SDK bridge, JS API) on the built site, GPU on and off

## How a repo becomes runnable

`resolve(ref)` reads metadata only (Hub API: files, sizes, sha256, licence; never weights) and answers one of:

| support | when | tiers |
|---|---|---|
| `recipe` | `public/recipes/<name>.json` matches the repo id | as listed: `gpu` (our WebGPU runtime), `stock` (unmodified onnxruntime-web) |
| `generic` | no recipe, and Transformers.js runs the architecture (vits / MMS-TTS, supertonic) from ONNX files | `stock` |
| `unsupported` | gated repo, no ONNX files, unknown architecture, SpeechT5 (Transformers.js 4.3.2 cannot generate with it), music model | none; `unsupportedReason` says what to do |

A repo (or revision) that does not exist, or is private, rejects with an error whose `code` is `unknown_model`.

The active tier is the first one in the recipe the browser supports: WebGPU adapter + device -> `gpu`; else `stock`
(on WASM threads when the page is cross-origin isolated). If a pack is unreachable, install falls back to the next tier and says so (state event
detail and `ModelInfo.tierNote`).

Installed models are pinned to the commit sha they were installed at. A ref without a revision uses the recipe's tested
revision (recipes) or the repo's current commit (generic).

## Adding a model

**Nothing to do** if the repo is an ONNX export Transformers.js can run (`config.json` `model_type` vits or supertonic,
with `onnx/model*.onnx` etc.): `resolve('owner/name')` reports `generic` and it installs and speaks.

**A recipe + an adapter** for anything else (or to add accelerated tiers):

1. `public/recipes/<name>.json`:

   ```json
   {
    "recipe": 1, "name": "my-model", "repo": "owner/name", "revision": "<full commit sha you tested>",
    "title": "My Model", "description": "...", "frontend": "how text becomes model input",
    "languages": ["en"], "voices": [{ "id": "a", "name": "A", "languages": ["en"] }], "sampleRate": 24000,
    "attribution": "extra licence/attribution text, appended to the model card's",
    "adapter": "engine/adapters/my-model.js",
    "tiers": [
     { "tier": "stock", "requires": {}, "hf": ["onnx/model.onnx", "tokenizer.json"], "runtime": ["ort"] }
    ]
   }
   ```

   `hf` lists the repo files the tier reads (repo paths). `runtime` names vendored groups (`ort`, `espeak`,
   `transformers`). `requires` may say `{ "webgpu": true, "webgpuFeatures": [...] }` or `{ "crossOriginIsolated": true }`.
   A tier may add `"pack": "<pack name>"` for derived files (below).
2. `public/engine/adapters/<name>.js` exporting `load(ctx)`; `ctx.files.bytes(path)` / `ctx.files.chunks(path)` read the
   installed files by their repo path. Return `{ sampleRate, speak({ text, voice, seed }) -> { audio: Float32Array, sampleRate },
   unload() }` (see the header of `public/engine/host-worker.js`). Same seed and text must give the same audio.
3. `bun tools/pack.mjs`: pins the Hub metadata of `revision` into the recipe (`lock`: sizes, sha256, licence) so the
   default revision resolves without a Hub call and works offline, and adds the recipe to `public/recipes/index.json`.
4. `bun tools/selftest.mjs --only=<case>` after adding a case to its `CASES` list.

**Accelerated packs.** Derived files (re-exported graphs, repacked weights) are built by `tools/pack.mjs` into
`artifacts/packs/<pack-id>/<sha256>` (content-addressed shards <= 24 MiB; pack-id = name + hash of its shard list) and
described in the recipe's `packs` section. The pack base URL is `packBase` in `public/recipes/index.json` (one place;
`createHost({ packBaseUrl })` overrides it). `stock` never uses packs. A pack records the repo revision it was built from;
other revisions do not get its tiers.

## Storage and memory

- Files stream from the network into OPFS in a worker (`public/host/install-worker.js`), hashed as they arrive (sha256
  for LFS files and pack shards, git blob id for small files); an interrupted download resumes with an HTTP range.
  Blobs are content-addressed, so files shared by tiers or models are stored once. OPFS only: a browser without OPFS
  (or without its sync access handles in workers) gets a clear error.
- One worker per loaded model; `unload()` destroys GPU devices and terminates the worker (WASM heaps go with it).
  A model is released `releaseAfterMs` (default 5 s; per model with `SpeakRequest.releaseAfterMs`) after its last request;
  the next `speak()` reloads it (gpu tier ~0.2 s, reported in `timings.loadMs` with `timings.reload`).
- `resources()`: GPU bytes (every buffer the worker created), WASM heaps, JS heap, storage per model, in milliseconds;
  `resources({ detail: 'full' })` adds `measureUserAgentSpecificMemory` (seconds).
- `install(ref, { signal, onProgress })` is cancellable: the download stops once every caller waiting for it has aborted
  (`speak({ signal })` cancels a download it started), and the next install resumes from the partial files.

## Layout

| path | what |
|---|---|
| `public/host/` | host (`host.js`), Hub client (`hf.js`), store, install worker, sha256 |
| `public/engine/host-worker.js`, `adapters/` | per-model worker and recipe adapters |
| `public/engine/generic/` | generic loader: planner (`plan.js`), Transformers.js adapter, ONNX seeding |
| `public/recipes/` | recipes and the generated index |
| `src/` | page entry (`boot.ts`), agent tools and generated docs (`agent/`), UI (`ui/`), `contract.d.ts` |
| `cli/` | agent bridge CLI / MCP server and its test |
| `bench/agent-e2e/` | agent end-to-end test (`run.mjs`) and idle page footprint (`heap.mjs`) |
| `deploy/` | Cloudflare Worker build, deploy, smoke test (`deploy/NOTES.md`) |
| `tools/` | `vendor.mjs`, `pack.mjs`, `selftest.mjs`, `espeak/` (eSpeak NG build and GPL source) |
| `docs/isolation-notes.md` | COOP/COEP and Hugging Face CORS findings, headers the app needs |
