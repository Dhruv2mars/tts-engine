#!/bin/bash
# After batch: the engines in public/engine with the measured levers. Run under the shared bench lock:
#   (cd $PROTO_APP && bun bench/lock.mjs -- bash $PWD/after.sh)
cd "$(dirname "$0")"
L="--idle=60 --gens=10 --settle=8 --post-idle=20"
for rep in 1 2; do
  bun run.mjs --target=lab --tier=gpu --label=after-lab-gpu-resident --engine-opts='{"lut":"rows"}' $L
  bun run.mjs --target=lab --tier=gpu --label=after-lab-gpu-release --engine-opts='{"lut":"rows","policy":{"linger":5000}}' $L
done
bun run.mjs --target=proto --engine=indus-pocket-v2 --backend=wasm --threads=4 --label=base-proto-wasm $L
bash screen-wasm.sh
