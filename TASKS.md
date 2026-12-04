# tts-engine — checklist (orchestrator-owned; agents do not edit)

**Owner's plan (4–5 Dec):** a web app anyone can use to install/run any TTS model from Hugging Face, in the browser only; 99% of users are his agents; frontend on Vercel's UI SDK (final), WebMCP as a second standard interface (my choice); efficiency = memory and machine resources while loaded and working, **100x less than today at the same quality and speed**; deployed; a repo and project. Before any more speed work.

**Done =**
1. Live URL: `bun bench/agent-e2e/run.mjs <live-url>` passes on a fresh profile (list models, one `speak` call gives valid audio with matching sha256, unsupported repo gives a useful reason), GPU on and off; a second visit works offline.
2. Any public Hugging Face TTS repo resolves to recipe / generic / unsupported; three featured recipes and two generic repos pass `bun tools/selftest.mjs`.
3. `docs/footprint.md`: before/after resources per model and tier with ratios and the floor arithmetic; quality gate and speed (within 10%) unchanged.

Decisions:
- Repo: Entire `dhruv2mars/tts-engine` (private), local `~/dev/github/tts-engine`, T3 project "tts-engine". Agents never commit; I review and commit.
- Hosting: Cloudflare Worker `tts-engine` (workers.dev). Original weights come from Hugging Face in the browser; the app serves code, recipes, vendored runtimes and derived "accelerated packs" (<= 24 MiB shards).
- One contract: `src/contract.d.ts` (`TtsHost` = `window.ttsEngine`); UI, WebMCP tools, JS API and URL mode are thin callers.
- Tiers per model: `gpu` (our WebGPU runtime), `wasm` (our CPU engine), `stock` (unmodified onnxruntime-web / Transformers.js).

- [x] Repo created, scaffold committed (aabad14), contract for Hugging Face refs (3a1e5ee)
- [ ] P3-A (Opus): host, Hugging Face store (OPFS, sha256, resume, offline), recipes x3, generic loader, packs, self-test
- [ ] P3-B (Opus): Vite + React + UI SDK frontend, UI SDK bridge, WebMCP tools, JS API, headless URL mode, llms.txt, agent e2e
- [ ] P3-C (Opus): footprint harness, baseline, floor arithmetic, reductions toward 100x, docs/footprint.md
- [x] P3-D (Opus): live at https://tts-engine.d2m.workers.dev (interim build: in-progress frontend + Indus Pocket packs), smoke 122/122, verified by me (COOP/COEP/CORP, Referrer-Policy same-origin because Hugging Face 404s requests with a workers.dev Referer, packs 206 ranges + immutable cache). Static assets fit (25 MiB/file, 20k files); only /packs/* runs the Worker (100k req/day free ~ 10k installs/day). `deploy/deploy.sh` ready. Committed c8954a7.
- [ ] Kokoro on the live site: eSpeak NG (GPL-3.0) withheld because the vendored build names no source commit. My decision: build espeak-ng WASM ourselves from a pinned upstream tag with a published build script (exact corresponding source), run it unmodified in its own worker talking by messages; launch after P3-A finishes (touches its adapter and vendor script)
- [ ] Supertonic: packs not served (OpenRAIL-M); stock tier from Hugging Face still works but needs a licence-acceptance step (UI) and an explicit `accept_license` flag for agent calls; fold in at integration
- [ ] Missing ONNX Runtime ThirdPartyNotices file (not in the npm package); fetch from the release tag
- [ ] Integrate, review, commit; final deploy; e2e against the live URL (me)
- [ ] Owner: WebMCP origin-trial token (needs his Google sign-in; steps in deploy/NOTES.md)
- [ ] Later (after the above): speed work resumes (E11 compiled engine, Kokoro through the compiler, live-lane decode)
