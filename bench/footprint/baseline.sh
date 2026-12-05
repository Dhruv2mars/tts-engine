#!/bin/bash
# Baseline batch: the engines as they are today. Run under the shared bench lock:
#   (cd $PROTO_APP && bun bench/lock.mjs -- bash $PWD/baseline.sh)
# .tmp/engine-base is a copy of public/engine/ taken before the footprint work (gitignored; recreate it from the commit
# before this work to reproduce the base-lab rows).
cd "$(dirname "$0")"
BASE="$PWD/.tmp/engine-base"
L="--idle=60 --gens=10 --settle=8 --post-idle=20"
for rep in 1 2; do
  bun run.mjs --target=proto --engine=indus-pocket-gpu --backend=webgpu --label=base-proto-gpu $L
  bun run.mjs --target=proto --engine=indus-pocket-v2 --backend=wasm --threads=4 --label=base-proto-wasm $L
  bun run.mjs --target=lab --tier=gpu --engine-dir="$BASE" --label=base-lab-gpu $L
  bun run.mjs --target=lab --tier=wasm --threads=4 --engine-dir="$BASE" --label=base-lab-wasm $L
  bun run.mjs --target=proto --engine=kokoro --backend=wasm --label=base-proto-kokoro --idle=60 --gens=2 --settle=8 --post-idle=20
  bun run.mjs --target=proto --engine=supertonic --backend=wasm --script=en --label=base-proto-supertonic --idle=60 --gens=2 --settle=8 --post-idle=20 --max-min=10
done
