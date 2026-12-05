#!/bin/bash
# Product screening (short protocol, one run each): where does the app add memory over the bench page?
# Run under the bench lock: (cd $PROTO_APP && bun bench/lock.mjs -- bash $PWD/screen-product.sh)
cd "$(dirname "$0")"
BEFORE=${BEFORE:-/tmp/p3f/before-dist}; AFTER=${AFTER:-/tmp/p3f/after-dist}
S="--target=host --model=indus --seed=indus --port=8823 --idle=20 --gens=2 --settle=5 --post-idle=10"
for mode in js ui url; do
  bun run.mjs $S --mode=$mode --site=$BEFORE --label=screen-before-gpu-$mode
  bun run.mjs $S --mode=$mode --site=$AFTER --label=screen-after-gpu-$mode
done
