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
| eSpeak NG 1.52.0, own build (`/vendor/espeak/`) | GPL-3.0-or-later | **yes** | built from the pinned upstream tarball by `tools/espeak/build.sh`; the tarball, the one patch and the build script are served next to the binary; runs as a separate program in its own Worker |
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

## eSpeak NG (served, with its source)

eSpeak NG 1.52.0, GPL-3.0-or-later. Built by `tools/espeak/build.sh` from the upstream release tarball (pinned by sha256 `bb4338102ff3b49a81423da8a1a158b420124b055b60fa76cfb4b18677130a23`) with Emscripten 7.0.2; the output is committed in `tools/espeak/dist/` and copied to `/vendor/espeak/` by `bun run vendor`. Two clean builds gave byte-identical files.

- **Separate program.** It is upstream's own Emscripten port (`emscripten/`: `espeakng_glue.cpp`, `pre.js`, `post.js`), built as `espeakng.worker.js` + `.wasm` + `.data`. It runs in its own Web Worker and Kokoro's adapter (`public/engine/espeak.js`) only exchanges messages with it through upstream's protocol (`{ method, args, callback }`): text in, phonemes out. Nothing of ours is linked into it and it is not imported into the engine's module graph. Before, the vendored `@echogarden/espeak-ng-emscripten` build was imported into the engine worker.
- **Modification.** One patch, `tools/espeak/patches/0001-glue-ipa-phoneme-separator.patch` (dated 2026-12-05, with a notice in the patched file): the glue's IPA trace separates phonemes with `_` instead of a space. Upstream's space is ambiguous (eSpeak also writes a space before each word, and some phonemes have empty names, e.g. between the letters of "PM"), so without it Kokoro's phonemes could not match the previous build. The eSpeak NG library is unchanged. Build options (not source changes): WASM instead of asm.js, fixed 8 MiB heap, `-D_POSIX_C_SOURCE=200809L` and `M_PI` (current Emscripten headers clash with eSpeak's compat `<wctype.h>` otherwise), data limited to the English and Hindi dictionaries.
- **Source offer (GPL-3.0 s.6(d)).** Served next to the binary from the same site: `/vendor/espeak/source/espeak-ng-1.52.0.tar.gz` (exact upstream tarball), `/vendor/espeak/source/patches/*.patch`, `/vendor/espeak/source/build.sh`, `/vendor/espeak/source/BUILDINFO.json` (hashes of every built file); licence at `/vendor/espeak/COPYING`; directions at `/licenses/espeak-ng/SOURCE.md`. All readable cross-origin.
- **Enforced.** `deploy/build.mjs` fails if a served eSpeak file differs from `BUILDINFO.json`, the tarball's sha256 differs from the pin, or the patch, build script or licence is missing. `deploy/smoke.mjs` downloads every one of them and checks sha256, headers, and that the worker phonemises in the live page.

Gap: the tarball is GitHub's generated archive of the tag (upstream publishes no source tarball for 1.52.0). Its bytes have been stable, but if GitHub ever regenerates it, `bun run vendor` fails on the sha256 pin; keep the copy in `.tmp/espeak-src/` (or commit it) so the exact file stays available.

## Unverified / could not confirm

- Kyutai's gate text on `kyutai/pocket-tts` (needs sign-in). Indus Labs, who had access, released under CC BY 4.0 and states only the prohibited-use terms, which are passed on as notice.
- ONNX Runtime ThirdPartyNotices.txt (source repo unreachable, see above).
