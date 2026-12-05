#!/bin/bash
# WASM tier after: PCM check of the chosen lever (mimiBlock 8) against the frozen engines, then the full protocol x2,
# kept resident and released 5 s after a request. Run under the bench lock.
cd "$(dirname "$0")"
# A is the current tree with default options: its PCM equals the baseline's (sha 15427fb1... on seed 1051 in base-proto-wasm
# and base-lab-wasm), since the WASM engine change is only an options pass-through.
A="$(cd ../../public/engine && pwd)/" CFG_A='{"tier":"wasm","threads":4}' CFG_B='{"tier":"wasm","threads":4,"engineOpts":{"mimiBlock":8}}' bun ab.mjs > .tmp/ab-wasm-block8.json
S="--target=lab --tier=wasm --threads=4"
for i in 1 2; do
  bun run.mjs $S --label=after-lab-wasm-resident --engine-opts='{"mimiBlock":8}'
  bun run.mjs $S --label=after-lab-wasm-release --engine-opts='{"mimiBlock":8,"policy":{"linger":5000}}'
done
