#!/bin/bash
# Product footprint: the real app (Vite build) driven like an agent, same protocol and pass lines as after.sh.
# Modes: js (/?ui=0 + window.ttsEngineTools), ui (/ with the interface mounted), url (one page load per call).
# Run under the shared bench lock:  (cd $PROTO_APP && bun bench/lock.mjs -- bash $PWD/product.sh)
#   AFTER=<build dir> (default /tmp/p3f/after-dist, a frozen copy of dist/); BEFORE=<build of the product at task start>
cd "$(dirname "$0")"
AFTER=${AFTER:-/tmp/p3f/after-dist}; BEFORE=${BEFORE:-/tmp/p3f/before-dist}
L="--idle=60 --gens=10 --settle=8 --post-idle=20 --port=8823"
S="--idle=60 --gens=2 --settle=8 --post-idle=20 --port=8823"   # stock tier: 2 back-to-back generates, as the baselines
run() { bun run.mjs --target=host "$@"; }
CFGS=${CFGS:-"indus:gpu:on:all indus:wasm:off:all supertonic:stock:on:en kokoro:stock:on:all"}
for cfg in $CFGS; do
  cfg=${cfg//:/ }
  set -- $cfg; m=$1; t=$2; g=$3; sc=$4
  P="$L"; [ "$t" = stock ] && P="$S"
  seed=$m-$t
  for rep in 1 2; do
    for mode in ${MODES:-js url ui}; do run --model=$m --gpu=$g --script=$sc --seed=$seed --mode=$mode --site=$AFTER --label=product-$m-$t-$mode $P; done
  done
  [ "${EXTRAS:-1}" = 1 ] || continue
  run --model=$m --gpu=$g --script=$sc --seed=$seed --mode=js --site=$AFTER --engine-opts='{"releaseAfterMs":0}' --label=product-$m-$t-js-resident $P
  for mode in js ui; do run --model=$m --gpu=$g --script=$sc --seed=$seed --mode=$mode --site=$BEFORE --label=product-before-$m-$t-$mode $P; done
done
