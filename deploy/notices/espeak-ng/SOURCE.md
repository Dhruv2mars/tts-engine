# eSpeak NG: corresponding source

tts-engine serves eSpeak NG 1.52.0 compiled to WebAssembly by its own build script. It is a separate program: it runs in
its own Web Worker and the app only exchanges messages with it (text in, phonemes out), using the message protocol of
eSpeak NG's own Emscripten port (`emscripten/post.js`).

- Files: /vendor/espeak/espeakng.worker.js, /vendor/espeak/espeakng.worker.wasm, /vendor/espeak/espeakng.worker.data
  (the data package holds the phoneme tables, intonations, the English and Hindi dictionaries and the language definitions)
- Licence: GNU General Public License v3.0 or later. Full text: /vendor/espeak/COPYING

## Source (all served from this site)

| file | what |
| --- | --- |
| /vendor/espeak/source/espeak-ng-1.52.0.tar.gz | upstream release 1.52.0, unmodified: https://github.com/espeak-ng/espeak-ng/archive/refs/tags/1.52.0.tar.gz (sha256 `bb4338102ff3b49a81423da8a1a158b420124b055b60fa76cfb4b18677130a23`); tag https://github.com/espeak-ng/espeak-ng/tree/1.52.0 |
| /vendor/espeak/source/patches/0001-glue-ipa-phoneme-separator.patch | the only change, dated 2026-12-05: in `emscripten/espeakng_glue.cpp` (the Emscripten port's glue) the IPA trace separates phonemes with `_` instead of a space. The eSpeak NG library is not changed. |
| /vendor/espeak/source/build.sh | the complete build script: downloads and checks the tarball, applies the patch, installs the toolchain (Emscripten 7.0.2 through emsdk), compiles the data with a native build, compiles the library and links the worker |
| /vendor/espeak/source/BUILDINFO.json | sha256 and size of every built file, toolchain version, data subset |

To rebuild: put `build.sh` in a directory with `patches/` next to it and run `bash build.sh` (needs bash, curl, cmake, a C
compiler, python3, git; no root). It writes `dist/` next to the script and checks out everything else under `../../.tmp/`
relative to it; to build from the tarball served here instead of downloading it, put it at
`../../.tmp/espeak-src/espeak-ng-1.52.0.tar.gz`. Two clean builds on macOS (arm64) gave byte-identical files.

tts-engine's own code is not part of this program and is not covered by its licence. To ask for a copy of the
corresponding source on a physical medium, use the contact given on the site's main page.
