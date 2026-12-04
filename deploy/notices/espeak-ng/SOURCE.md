# eSpeak NG: corresponding source

tts-engine serves an unmodified build of eSpeak NG compiled to JavaScript/WebAssembly:

- Files: /vendor/espeak/espeak-ng.js, /vendor/espeak/espeak-ng.data
- Package: `@echogarden/espeak-ng-emscripten` version 0.3.5 (npm, published 2025-08-19), https://www.npmjs.com/package/@echogarden/espeak-ng-emscripten
- Licence: GNU General Public License v3.0 (or later, per eSpeak NG). Full text: /vendor/espeak/COPYING

The source code for this build:

1. Build scripts for the package at that version: https://github.com/echogarden-project/espeak-ng-emscripten/tree/ea36b43595facf07f1c5dc487b9f0de3340c1b5e
2. eSpeak NG sources used by those scripts (Echogarden's fork, branch `fork`): https://github.com/echogarden-project/espeak-ng/tree/fork
3. Upstream eSpeak NG: https://github.com/espeak-ng/espeak-ng

Build instructions are in the README of (1). tts-engine made no changes to these files. To ask for a copy of the corresponding source from the operator of this site, use the contact given on the site's main page.
