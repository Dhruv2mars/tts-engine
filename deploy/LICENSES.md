# Licence audit: what tts-engine serves

Checked 2026-12-04/05 against the licence texts and model cards (saved copies in `deploy/.research/`, notices in `deploy/notices/`). Machine-readable version for the UI: `public/licenses.json` (served at `/licenses.json`, readable cross-origin). Not legal advice; where something could not be confirmed it says so.

## Decisions

| item | licence | served from this site? | why |
| --- | --- | --- | --- |
| Indus Pocket accelerated packs (`/packs/indus-pocket-*`) | CC BY 4.0 | **yes** | CC BY 4.0 allows sharing adapted material publicly with attribution |
| Kokoro packs (none built yet) | Apache-2.0 | allowed | Apache-2.0 allows redistributing modified files with the licence and change notices |
| Supertonic packs (none built) | OpenRAIL-M | **no** | redistribution requires binding every recipient to the use restrictions; the site has no acceptance step |
| onnxruntime-web 1.31.1 (`/vendor/ort/`) | MIT | **yes** | MIT text served at `/licenses/onnxruntime-web/LICENSE` |
| Transformers.js 4.3.2 (`/vendor/transformers/`, with its own onnxruntime-web dev build) | Apache-2.0 (bundles MIT and Apache-2.0 deps) | **yes** | licence texts served at `/licenses/transformers-js/` |
| eSpeak NG via `@echogarden/espeak-ng-emscripten` 0.3.5 (`/vendor/espeak/`) | GPL-3.0 | **no, withheld** | the exact corresponding source cannot be identified, so the GPL source offer cannot be made |
| Original model files (all three featured models, and any repo a user names) | per model | **no, never** | the browser downloads them from huggingface.co; the site does not rehost them |

## Indus Pocket (served as derived packs)

Chain: Kyutai Pocket TTS (`kyutai/pocket-tts`, card licence `cc-by-4.0`; the repo is gated, so its click-through text could not be read without signing in) -> Indus Labs `Indus-Labs/indus-pocket-tts` @ `39899d3` (card licence `cc-by-4.0`, not gated; its LICENSE.md: weights CC BY 4.0, code MIT, plus "use is also subject to Kyutai's prohibited-use terms") -> Scribe Animator / OHO Tech export `sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8` @ `c97aa33` (card licence `cc-by-4.0`, not gated; NOTICE.txt: "Retain this attribution and the publisher LICENSE.md when redistributing") -> tts-engine packs (re-exported graphs, WebGPU weight repack, int8 storage, 24 MiB shards).

May derived weights be redistributed from a public site? **Yes.** CC BY 4.0 s.2(a)(1) grants the right to "produce, reproduce, and Share Adapted Material"; s.3(a) sets the conditions, which this site meets by:
- crediting the creators and attribution parties (Indus Labs; Kyutai; Scribe Animator / OHO Tech) and linking the source repos (s.3(a)(1)(A)(i), (v));
- keeping their copyright, licence and disclaimer notices: the publisher's LICENSE.md, the exporter's NOTICE.txt and ATTRIBUTION.md are served unchanged at `/licenses/indus-pocket/` (s.3(a)(1)(A)(ii)-(iv));
- stating that the packs are modified and keeping the earlier modification notes (s.3(a)(1)(B)): `/licenses/indus-pocket/README.md` and `licenses.json` `packs[].changes`;
- naming CC BY 4.0 with a link (s.3(a)(1)(C)); a link to a page with this information is a reasonable way to give it for binary shards (s.3(a)(2));
- adding no terms or technical measures that restrict recipients (s.2(a)(5)(B)). Kyutai's prohibited-use list is therefore passed on **as notice**, not as an extra licence condition;
- no endorsement claimed (s.2(a)(1)(B)(i)).

Attribution line (use it in the UI next to the model and in any download): "Indus Pocket TTS by Indus Labs, based on Pocket TTS by Kyutai; ONNX export by Scribe Animator / OHO Tech; licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Accelerated packs modified by tts-engine. No endorsement implied." Plus a link to `/licenses/indus-pocket/README.md`.

## Kokoro 82M (not hosted; packs allowed)

`onnx-community/Kokoro-82M-v1.0-ONNX` @ `1939ad2`, card licence `apache-2.0`; upstream `hexgrad/Kokoro-82M`, Apache-2.0. Original files come from Hugging Face. If P3-A builds Kokoro packs, Apache-2.0 s.4 requires: a copy of the licence (served at `/licenses/kokoro/LICENSE`), prominent notices in modified files that they were changed (state it in the recipe and `/licenses/kokoro/NOTICE.md`), and keeping existing notices (neither repo ships a NOTICE file). The `kokoro` prefix is cleared in `licenses.json`.

## Supertonic 3 (not hosted; packs not allowed)

`Supertone/supertonic-3`, BigScience OpenRAIL-M (text in `deploy/notices/supertonic/LICENSE`). Section 4 lets anyone "host for Third Party remote access ... reproduce and distribute copies of the Model or Derivatives" only if (a) the Attachment A use restrictions are "included as an enforceable provision" in an agreement governing use, with notice to users, (b) recipients get a copy of the licence, (c) modified files carry change notices, (d) notices are retained. This site has no agreement step, so it serves **no Supertonic files or packs**; `build.mjs` withholds any `supertonic*` pack and fails if a recipe still points at one. Users download the originals from Hugging Face under Supertone's licence; the UI should show `licenses.json` `featured[].useRestrictions` and get the user's (or agent's) acceptance before `install` (`requiresAcceptance: true`). To serve packs later: an explicit acceptance (UI checkbox, `acceptLicense: "OpenRAIL-M"` in the JS API and WebMCP tool) plus the LICENSE next to the files, then flip `served` to true.

## onnxruntime-web (served)

MIT, Copyright (c) Microsoft Corporation (header of `ort.wasm.min.mjs`: "Licensed under the MIT License"). Obligation: include the copyright and permission notice; served at `/licenses/onnxruntime-web/LICENSE`. Gap: ONNX Runtime's ThirdPartyNotices.txt (notices for libraries compiled into the WASM) is not in the npm package, and `github.com/microsoft/onnxruntime` returned 404 on 2026-12-04, so it could not be fetched. The files are served exactly as Microsoft publishes them on npm; add the notices file to `deploy/notices/onnxruntime-web/` when the source is reachable.

## Transformers.js (served)

`@huggingface/transformers` 4.3.2, Apache-2.0 (no NOTICE file in the package). Bundles `@huggingface/jinja` (MIT), `@huggingface/tokenizers` (Apache-2.0) and an onnxruntime-web dev build (MIT). All licence texts served at `/licenses/transformers-js/` and `/licenses/onnxruntime-web/`. Files unmodified.

## eSpeak NG (withheld)

`@echogarden/espeak-ng-emscripten` 0.3.5: GPL-3.0, compiled eSpeak NG (`espeak-ng.js` with the WASM embedded, `espeak-ng.data`). Serving it to the public is "conveying object code" (GPL-3.0 s.6), which requires offering the **exact Corresponding Source** (with a third-party server allowed under s.6(d) only if the site keeps clear directions and ensures it stays available). The package's build repo at the published commit `ea36b43` only says "clone Echogarden's fork, branch `fork`"; that branch's history was rewritten in July 2026 (its commits are dated 2026-07-20/22, after the 2025-08-19 release) and the fork has no tags, so the source of this exact build cannot be identified. Second issue: `public/engine/adapters/kokoro.js` imports `espeak-ng.js` into the same module graph as the engine, which under the FSF's reading makes the engine part of a combined GPL work whose whole source would have to be offered under GPL-3.0.

Decision: **left out of the public build** (`deploy/config.json` `withhold`; `licenses.json` `thirdParty[espeak-ng].served = false`). Effect: any tier that needs `/vendor/espeak/` (Kokoro's phonemizer) cannot run on the live site. To enable it: build eSpeak NG to WASM from a pinned commit, serve that commit's source archive (or a fixed URL to it) next to the binary, run it in its own Worker that talks to the engine only by messages, then set `served: true` and remove it from `withhold`. Alternatively, publish the app's source under GPL-3.0.

## Unverified / could not confirm

- Kyutai's gate text on `kyutai/pocket-tts` (needs sign-in). Indus Labs, who had access, released under CC BY 4.0 and states only the prohibited-use terms, which are passed on as notice.
- ONNX Runtime ThirdPartyNotices.txt (source repo unreachable, see above).
