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
- [x] P3-A (Opus): host, Hugging Face store (OPFS, sha256, resume, offline), recipes x3, generic loader, packs, self-test
  - verified 5 Dec: my own `bun tools/selftest.mjs --resume` prints "all passed" (7 runnable models x GPU on/off, same sha per seed, unload frees, pack fallback, resume).
- [x] P3-B (Opus): Vite + React + UI SDK frontend, UI SDK bridge, WebMCP tools, JS API, headless URL mode, llms.txt, agent e2e
  - verified 5 Dec: typecheck + build clean; e2e 4 paths x GPU on/off all pass after fixing packs serving under `vite preview` (vite.config.ts). Commit held until P3-A/P3-C land (shared working tree).
- [x] P3-C (Opus): footprint harness, baseline, floor arithmetic, reductions toward 100x, docs/footprint.md
  - result (bench page, not product): idle-loaded GPU 663->7 MiB (95x), WASM 1366->29 MiB (47x) via release 5 s after last request (+137 ms / +1044 ms first call after release); peak 2.0x GPU / 1.1x WASM; energy 1.0x. Floor: weights 146 MiB -> peak 100x impossible at same quality (max ~2.4x, ~3.5x with f16). GPU PCM bit-identical, teacher gate passes. See docs/footprint.md.
- [x] P3-F (Opus): land the 6 host requests (idle release default 5 s, released state, dispose, rows(), 1 MiB chunks, mimiBlock 8), same policy for all tiers, measure the real app (UI, ?ui=0, URL mode), repo aliases, language + tierNote in contract
  - result (real app): loaded-idle 6-38x (GPU ?ui=0 663->18 MiB 38x; WASM 30x; Supertonic 20x; Kokoro 9.8x); page itself costs 9-13 MiB so 100x idle is below the page floor; peak 1.0-1.7x, energy 1.0x (weights/arithmetic floor). Idle CPU <0.4%. Agent paths load no UI code. URL mode back-to-back peaks ~2x -> agents should prefer ?ui=0 / CLI. GPU PCM bit-identical, gate passes, speed within 3%.
  - follow-ups: Kokoro ignores `language` (map to eSpeak voice in kokoro adapter); Supertonic stock peak 913 vs 808 baseline (pre-existing); delete bench/footprint/.tmp seeded profiles (1.2 GB) at the end
- [x] P3-D (Opus): live at https://tts-engine.d2m.workers.dev (interim build: in-progress frontend + Indus Pocket packs), smoke 122/122, verified by me (COOP/COEP/CORP, Referrer-Policy same-origin because Hugging Face 404s requests with a workers.dev Referer, packs 206 ranges + immutable cache). Static assets fit (25 MiB/file, 20k files); only /packs/* runs the Worker (100k req/day free ~ 10k installs/day). `deploy/deploy.sh` ready. Committed c8954a7.
- [x] Kokoro on the live site: eSpeak NG (GPL-3.0) withheld because the vendored build names no source commit. My decision: build espeak-ng WASM ourselves from a pinned upstream tag with a published build script (exact corresponding source), run it unmodified in its own worker talking by messages; launch after P3-A finishes (touches its adapter and vendor script) -> done by P3-E, live after next deploy
- [x] Supertonic: packs not served (OpenRAIL-M); stock tier from Hugging Face still works but needs a licence-acceptance step (UI) and an explicit `accept_license` flag for agent calls; fold in at integration
- [ ] Missing ONNX Runtime ThirdPartyNotices file (not in the npm package); fetch from the release tag (5 Dec: raw.githubusercontent v1.31.1 and main still 404; gap documented in deploy/LICENSES.md)
- [x] Integrate, review, commit; final deploy; e2e against the live URL (me)
- [x] (dropped: WebMCP removed 5 Dec) Owner: WebMCP origin-trial token (needs his Google sign-in; steps in deploy/NOTES.md)
- [ ] Later (after the above): speed work resumes (E11 compiled engine, Kokoro through the compiler, live-lane decode)
- [x] P3-E (Opus): eSpeak NG built from pinned upstream tag, own worker, GPL source served; Kokoro live
  - verified 5 Dec: my parity rerun 24/24 Kokoro strings + raw IPA identical, long text identical; Kokoro sha unchanged per P3-E selftest. espeak-ng 1.52.0 + emsdk 7.0.2, one-line glue patch (separator _), data en+hi 0.9 MB (old 24 MB), worker heap 8 MiB (old ~45 MB).
- [x] Commit the espeak-ng 1.52.0 source tarball (16.9 MB) in the repo and have vendor use it first: GitHub archives can change bytes, and GPL source must stay available
- [x] Cleanup 5 Dec: deleted .tmp/emsdk (1.6 GB) and bench/footprint/.tmp profiles (rebuild/re-seed when needed); drop @echogarden/espeak-ng-emscripten devDependency only if parity tool is dropped (keep for now)
- [x] Integration: canonical repo aliases (e.g. hexgrad/Kokoro-82M -> Kokoro recipe instead of "unsupported"), contract gaps from P3-A (tierNote, language, released state)
- [x] App readiness (5 Dec): live site works for a person (my walkthrough: Indus Pocket installed 173 MB + spoke on GPU, no console errors) but is an older build; Kokoro fails live until next deploy
  - [x] P3-G (Opus): UI ready for people: select row overflow, plain-language timings, download progress + cancel, Supertonic OpenRAIL acceptance (UI), all states at 1280/390 px, bridge e2e
  - [x] P3-H (Opus): agent bridge for shell/MCP agents without a browser: zero-dep CLI + stdio MCP server driving local headless Chromium-family browser, persistent OPFS profile, served at /cli.mjs, documented in llms.txt + README
  - verified P3-H 5 Dec: my `bun cli/test.mjs` 27/27, no leftover browsers; warm CLI Indus 0.25 s, Kokoro 3.7 s (stock tier only -> speed work later)
  - verified P3-G 5 Dec: screenshots checked (spoken 1280, installing 390, licence gate); bundle 159.4 kB gzip (+2.9%); bridge e2e 6/6 GPU on/off per P3-G
  - [x] host fixes from P3-G (after P3-F, small, do myself): install() AbortSignal (UI Cancel reloads page today); resources() default 7-8 s; sw.js caches.match ignoreVary; resolve of a missing repo must fail with unknown_model (returns unsupported + licence unknown); Kokoro size 111.9 vs 95.5 MB; list new UI controls in agents.md
  - [x] fix bench/agent-e2e/run.mjs docs check (done by P3-F): compare against withCliDocs(renderDocs(kind), url) (after P3-F)
  - [x] 5 Dec: full suite green on combined tree; committed 863690a + pushed; deployed (live smoke 170/170, live e2e 8/8 rows); live CLI: Kokoro + Indus Pocket WAVs from a fresh profile (~22 s cold incl. download)
  - [x] P3-I (Opus): abortable install, fast resources(), sw ignoreVary, unknown_model for missing repos, Kokoro size, Kokoro language, accept_license / license_required for agents, docs (prefer CLI/?ui=0 over URL mode)
  - [x] after P3-I: my full suite green (selftest all passed, e2e bridge 10/10 webmcp 14/14 js 18/18 url 15/15 x GPU on/off, cli 30/30, deploy 116/116 + current 170/170); commit, redeploy
  - [x] (superseded) after P3-F/G/H: agent-side accept_license flag; full verification (typecheck, build, selftest, e2e all paths, deploy test); commit; deploy; e2e + CLI against live URL
- [x] Cut pass (5 Dec, Opus subagent): bench/footprint, parity tools, mock host, committed generated docs, Cache Storage fallback, back-compat shims, unused engine options, deploy interim mode, duplicate helpers, URL mode, WebMCP; Indus wasm tier only if stock <= 1.5x wasm. Then my review + full suite.
  - verified 5 Dec: 93 files, +349/-5655; my typecheck, build, deploy test, cli test 30/30 pass; Indus stock 1170 ms vs wasm 1127 ms -> wasm tier cut. Not committed.
  - leftovers: `wasm` Tier value in contract/tools enum, pocket-gpu research paths (teacher forcing, trace, unused opts), pocket-v1 reference/onFrame, stale .gitignore bench patterns
- [ ] Redesign: owner picks ONE model (5 Dec); then single-model app: own-origin weights (no HF), one engine, speak-only tools from one schema, no docs/catalog/store/tiers
