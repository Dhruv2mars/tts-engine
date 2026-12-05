#!/bin/bash
# WASM-tier lever screen (short protocol: memory first; timing indicative). Run under the bench lock.
cd "$(dirname "$0")"
S="--idle=15 --gens=3 --settle=8 --post-idle=10 --target=lab --tier=wasm --threads=4"
NA='"sessionOptions":{"enableCpuMemArena":false,"enableMemPattern":false},"mimiSessionOptions":{"enableCpuMemArena":false,"enableMemPattern":false}'
bun run.mjs $S --label=scr-wasm-default
bun run.mjs $S --label=scr-wasm-1dec --engine-opts='{"mimiWorkers":1,"mimiThreads":2}'
bun run.mjs $S --label=scr-wasm-noarena --engine-opts="{$NA}"
bun run.mjs $S --label=scr-wasm-block8 --engine-opts='{"mimiBlock":8}'
bun run.mjs $S --label=scr-wasm-1dec-block8-noarena --engine-opts="{\"mimiWorkers\":1,\"mimiThreads\":2,\"mimiBlock\":8,$NA}"
bun run.mjs $S --label=scr-wasm-static --engine-opts='{"kv":"static"}'
