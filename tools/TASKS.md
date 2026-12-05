# P3-A host: Hugging Face source, recipes, packs, generic loader (checklist)

- [x] Hub API shape checked (/api/models/<id>[/revision/<rev>]?blobs=true: siblings with size, lfs.sha256, blobId)
- [x] CORS on resolve redirect + xet CDN target verified (curl); browser check under COEP require-corp: Kokoro install OK
- [x] tools/vendor.mjs (bun run vendor): ORT, espeak, Transformers.js + its plain WASM ORT
- [x] streaming sha256, store (OPFS blobs + Cache fallback), install worker (range resume, verify)
- [x] hf.js (parseRef, repoInfo, licence, hubFile)
- [x] recipes (indus-pocket, kokoro, supertonic) + lock; tools/pack.mjs packs + index; old artifacts removed
- [x] generic planner + Transformers.js adapter
- [x] host.js rewrite
- [x] Indus Pocket gpu / wasm / stock through host
- [x] Supertonic stock
- [x] generic: mms-tts-eng, speecht5, Supertonic-TTS-ONNX
- [x] pack fallback (packs down -> next tier) and resume test
- [x] tools/selftest.mjs full table, WebGPU on and off
- [x] gpu parity vs prototype PCM + 30 s timing under bench lock (rerun after P3-C changes: bit-identical, worst ratio 1.041)
- [x] docs/isolation-notes.md, README "Adding a model", remove public/registry.json
- [x] HOST-REQUESTS.md from P3-C (check before finishing)
- [x] SpeechT5: Transformers.js 4.3.2 generate_speech fails in the browser build -> reported unsupported
- [ ] P3-C request 5 (WASM tier options): waits for docs/footprint.md
