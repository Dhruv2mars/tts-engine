# Footprint: what the engines cost the machine, before and after

Everything here is measured by `bench/footprint/run.mjs` in headless Helium on an M1 (unified memory), as **MiB above a blank
page in the same browser session**, summed over the whole browser process tree (browser, renderer, GPU, utility processes;
the extension renderer and the tracing utility are excluded because they belong to the browser, not the page). On unified
memory the GPU process's physical footprint includes the WebGPU buffers, so "memory" below is the honest total: CPU heap,
WASM heaps and GPU buffers together. Results are in `bench/footprint/results.jsonl` (one JSON line per run); this table is
`bun bench/footprint/table.mjs`.

## What "resources" means here

| metric | how it is measured |
|---|---|
| memory (MiB) | `proc_pid_rusage` phys_footprint per process (`bench/footprint/lib/tree.c`), sampled every 100 ms, minus the same tree on about:blank |
| GPU buffers (MiB) | the engine's own accounting of live `GPUBuffer` bytes |
| JS heap | CDP `Runtime.getHeapUsage` per target (page + workers) |
| CPU | core-seconds from rusage; idle CPU % = core-seconds / wall over the idle window, page processes plus browser process |
| energy (J per audio-second) | `macmon` package power, minus the lowest of the blank / page-open / installed states, integrated over the generate |
| storage (MiB) | `navigator.storage.estimate()` usage after install |

States: page open; installed (files in OPFS, nothing loaded); loaded and idle 60 s; one 30 s generate (peak and mean); ten
back-to-back generates (peak, mean, growth first-to-last); unload; then 20 s of post-idle. A run is accepted when two runs
agree within about 5% on loaded-idle and peak (observed spread: 1 to 2%). Timing (warm 30 s time, first-call latency) is
taken under the bench lock.

Pages: **prototype app** (`$P/app`, the baseline the owner measured) and the **lab page** (`bench/footprint/lab/`, a bare
page that loads the same engines from `public/engine/` through a worker with OPFS storage, so the engine's own cost is
visible without the app's UI). `base-lab-*` runs use a frozen copy of the engines as they were before this work.

## Before and after

MiB above about:blank, mean of 2 runs each (run-to-run spread 0 to 3% on every memory column except the near-zero released
rows, whose spread is 2 to 4 MiB absolute). "loaded-idle" is the larger of the 60 s idle after load and the 20 s idle after
the ten generates (WASM heaps never shrink, so the post-work level is the honest one). "idle CPU" is the page's process tree
in the post-work idle window. "first-call extra ms" is the reload paid by the first request after a release.
"After" rows run the engines from `public/engine/` on the lab page; the GPU tier passes `lut: 'rows'`, the WASM tier
`mimiBlock: 8`.

| model | tier | page | runs | loaded-idle MiB | peak working MiB | GPU buffers MiB | idle CPU % core | J / audio-s | after unload MiB (vs open) | warm 30 s time s | first-call extra ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Indus Pocket | gpu | prototype app (baseline) | 2 | 663 | 696 | 411 | 0.15 | 0.220 | -1 | 0.72 | 0 |
| Indus Pocket | gpu | lab page, engines as copied (baseline) | 2 | 512 | 536 | 411 | 0.15 | 0.218 | -2 | 0.72 | 0 |
| Indus Pocket | gpu | lab page, after, kept resident | 2 | 327 | 355 | 298 | 0.12 | 0.222 | -7 | 0.72 | 0 |
| Indus Pocket | gpu | lab page, after, released 5 s after a request | 2 | 7 | 386 | 298 | 0.11 | 0.232 | 4 | 0.72 | 137 |
| Indus Pocket | wasm | prototype app (baseline) | 2 | 1366 | 1854 | n/a | 0.47 | 2.452 | 24 | 3.74 | n/a |
| Indus Pocket | wasm | lab page, engines as copied (baseline) | 2 | 1312 | 1768 | n/a | 0.47 | 2.524 | 18 | 3.77 | 0 |
| Indus Pocket | wasm | lab page, after, kept resident | 2 | 1124 | 1675 | n/a | 0.52 | 2.479 | 22 | 3.79 | 0 |
| Indus Pocket | wasm | lab page, after, released 5 s after a request | 2 | 29 | 1695 | n/a | 0.04 | 2.499 | 9 | 3.84 | 1044 |
| Kokoro 82M | wasm (stock ORT) | prototype app (baseline) | 2 | 391 | 489 | n/a | 0.52 | 9.062 | 42 | 15.90 | n/a |
| Supertonic 3 | wasm (stock ORT) | prototype app (baseline, English script) | 2 | 818 | 808 | n/a | 0.34 | 5.762 | 47 | 8.82 | n/a |

Kokoro and Supertonic have no "after" row: their engines are stock ONNX Runtime / transformers.js adapters owned by the host
side. The release policy (host request 1) applies to them unchanged; their after-unload rows (+42 and +47 MiB over page-open,
within 3 s) are what their loaded-idle would become, about 9x and 17x. The product rows below measure them.

### Ratios against the prototype app

| metric | GPU tier, resident | GPU tier, released | WASM tier, resident | WASM tier, released |
|---|---|---|---|---|
| loaded-idle MiB | 663 to 327: **2.0x** | 663 to 7: **95x** | 1366 to 1124: **1.2x** | 1366 to 29: **47x** |
| peak working MiB | 696 to 355: **2.0x** | 696 to 386: **1.8x** | 1854 to 1675: **1.1x** | 1854 to 1695: **1.1x** |
| GPU buffers MiB | 411 to 298: **1.4x** | 298 while working, 0 idle | | |
| idle CPU % of a core | 0.15 to 0.12 | 0.11 | 0.47 to 0.52 | 0.04 |
| J per audio-second | 0.220 to 0.222 (same) | 0.232 (same within noise) | 2.45 to 2.48 (same) | 2.50 (same) |
| after unload, MiB over page-open | -1 to -7 (1 s) | +4 (1 s) | +24 to +22 (3 s) | +9 (1 s) |
| warm 30 s script time | 0.72 s, same | 0.72 s, same | 3.74 to 3.79 s (+1.4%) | 3.84 s (+2.7%) |
| first-call extra | 0 | +137 ms | 0 | +1044 ms |

Pass lines: idle CPU under 1% of a core in every row (the 60 s idle window right after load reads about 1.0 to 1.4%,
nearly all of it the browser process answering the harness's CDP sampling; the renderer alone is under 0.1%); after unload
every row is within 50 MiB of page-open within 3 s. Growth over ten generates: GPU tier 0.4% resident; WASM tier -1.9%
resident, **+3.3% released** (one run +12%): after a reload the ORT decoder heaps start small and grow to their steady size
over the first few requests (baseline: +2.6% to +3%). It is bounded by the peak column, not a leak, but it misses the 2% line.

## Floor arithmetic and the 100x verdict

100x of the baseline means: loaded-idle at most about 6.6 MiB (GPU tier, prototype app 663 MiB) or about 13.5 MiB (WASM tier,
1352 MiB); peak working at most about 7 MiB (GPU) or about 18 MiB (WASM).

**Working memory has a hard floor far above that.** It is set by the model itself, at the shipped precision:

| GPU tier, Indus Pocket | MiB | why it cannot go lower at the same quality and speed |
|---|---|---|
| weights resident on the GPU | 146 | int8 main transformer 75.5 MB, f32 flow head 35.9 MB, f32 Mimi decoder 41.2 MB (the 16.4 MB text LUT now stays in storage) |
| KV cache | about 34 | 48 KiB per position per lane; voice prefix plus up to 6 lanes x 108 positions per request |
| decoder state | 11.7 | Mimi streaming conv tails and attention ring, per lane |
| decoder scratch at peak | about 56 | 6 lanes x 8 frames of live activations after liveness-based aliasing |
| loop activations | under 3 | |
| **GPU floor** | **about 250** | |
| browser + renderer + GPU process overhead for a WebGPU page | about 40 | Dawn wire, command buffers, Metal heaps |
| **working floor** | **about 290** | against 696 MiB baseline peak: **at most about 2.4x**, about 3.5x with f16 flow and decoder weights |

So **100x on working memory is not reachable**: even zero overhead and zero activations would leave the 146 MiB of weights,
21x above the 100x target. Reaching 100x would need a model about 100x smaller, which is a quality change, not a footprint change.

The WASM tier has the same weights in f32 (about 200 MB in the ONNX heaps) and ORT's arenas; its floor is similar in kind.

**Idle memory, idle CPU and post-unload memory can reach 100x**, because they are policy, not physics: a model that is not
running does not need to be in memory. The release policy (worker and GPU device gone a few seconds after the last request,
re-loaded from OPFS on the next one) takes loaded-idle to the page-open level. The price is a re-load on the first request
after a pause (measured below as "first-call extra ms").

**Energy per audio-second** is compute: the same arithmetic on the same hardware at the same speed costs the same joules.
Only less work per audio-second lowers it (smaller model, or lower precision), so 100x is not reachable here either; the
levers below leave it unchanged (within noise), as required by "same performance".

### WASM tier: why resident memory barely moves

Of the 1.1 to 1.3 GiB, almost all is in the renderer: one LM worker and two Mimi decoder workers, each with its own WASM heap
(ONNX Runtime). The decoder heaps grow from about 127 MB each at load to about 316 MB each while working and never shrink
(WebAssembly memory cannot shrink). Levers screened (short protocol, one run each, MiB above blank, warm 30 s time):

| option | loaded-idle | peak | warm 30 s | verdict |
|---|---|---|---|---|
| default | 1285 | 1721 | 3.61 s | |
| one decoder worker (`mimiWorkers: 1, mimiThreads: 2`) | 1198 | 1640 | 4.61 s | fails speed (+28%) |
| ORT arena and memory pattern off | 1291 | 1717 | 3.62 s | no effect |
| decoder block 8 (`mimiBlock: 8`) | 1083 | 1611 | 3.70 s | **kept**: PCM SNR 158.7 dB against default, same stop frames |
| all three | 1021 | 1561 | 4.53 s | fails speed |

The real WASM lever is release: terminating the three workers frees every heap at once (29 MiB left, mostly renderer
allocator slack that drains to 21 MiB in the post-idle window). Reload is about 1 s (ORT session creation for three
sessions), against 3.7 s per 30 s of audio.

## Levers and what each bought

GPU tier (Indus Pocket, WebGPU). All engine changes are bit-identical in PCM on the three frozen scripts (seeds 1051,
2047, 3089: sha256 `0540cc18bfdb0830`, `96d0b9fdae154bed`, `279e61094202eb08`, same as before) with the same stop frames,
and the tier A teacher gate passes (worst relative error 1.9e-4 on eos logits, min PCM SNR 113.9 dB against the teacher).

| lever | where | bought | cost |
|---|---|---|---|
| KV cache sized to the request (voice prefix + 32 text + 128 steps + 8 = 238 positions instead of the full window; a request that would overflow re-runs its group at full size), hidden-state history buffer only when tracing, Mimi attention ring 16T+249 instead of a power of two, one scratch pool for the Mimi AB/F/H1-H3 buffers | `pocket-gpu.js` `capFor`, `pocket-gpu/loop.js`, `loop-kernels.js`, `pocket-gpu/mimi.js` | GPU buffers 430 to 349 MB | none in the frozen scripts (no overflow); +about 460 ms per overflowing group, measured with a forced small cap, still bit-exact |
| Mimi activations in two liveness-aliased slabs; streaming conv tails moved to small per-lane buffers | `pocket-gpu/mimi.js`, `mimi-kernels.js` `tailIO` | 349 to 312 MB (298 MiB) | none measurable (+0 ms) |
| one live program/plan per shape (LRU-1) and `dispose()` | `pocket-gpu.js` | stops growth across lane counts; frees everything on release | none |
| weights uploaded through our own MAP_WRITE staging ring (4 x 1 MiB) instead of `queue.writeBuffer` | `gpucore/weights.js` `StagedWriter` | renderer `gpu/mapped_memory` 24 MiB and GPU-process upload staging about 45 MiB, both held for the model's lifetime | none (load 122 ms) |
| token-embedding LUT read row by row from OPFS at request time | `pocket-gpu.js` `lut:'rows'` | 16 MiB of renderer memory | about 200 x 4 KiB synchronous reads per request (under 1 ms) |
| **release 5 s after the last request** (worker terminated, device destroyed, reload from OPFS on next request) | lab page today; host request 1 | loaded-idle to page-open level | first request after a pause pays about 137 ms |

The prototype app page itself costs about 150 MiB more than the lab page with the same engines (renderer +75, GPU process +78
at loaded idle); that is the app's UI, outside the engine, and does not apply to an agent driving the headless host.

WASM tier: `mimiBlock: 8` (decoder runs 8 frames per call), PCM SNR 158.7 dB against the default on seed 1051 (shas
`6a96cd540bfe6f86` / `5e5973f98bca6788` / `46b3fd17896acdf1`, default `15427fb15c4c93a3` / `5ddbf00932ee522c` /
`134b0d86a5133a1b`), identical chunk frame counts; plus release.

## Verdict per metric

| metric | 100x? | why |
|---|---|---|
| loaded-idle memory | **GPU 95x, WASM 47x** with release; 2.0x / 1.2x resident | release is policy; the residue is page-open noise (GPU) and renderer allocator slack (WASM) |
| peak working memory | **no**: 2.0x GPU, 1.1x WASM | the weights alone are 146 MiB (GPU) / about 200 MB f32 (WASM); floor about 290 MiB on the GPU tier |
| GPU buffers | **no**: 1.4x | weights 146 MiB + KV + decoder state, see floor table |
| idle CPU | already under 1%; 0.04 to 0.12% with release | nothing runs while idle; no timers besides the release timer |
| energy per audio-second | **no**: 1.0x | same arithmetic, same hardware, same speed |
| after unload | already at page-open within 1 to 3 s | |
| storage | not a target | 165 MiB (GPU tier) / 168 MiB (WASM tier) of model files in OPFS |

## Product: the real app, driven like an agent

The rows above run the engines on the lab page. These run the shipped app (`vite build` output, served from `dist/` with
the same COOP/COEP headers) through `bench/footprint/product.sh`: `run.mjs --target=host --site=<build>`, same protocol and
pass lines (60 s idle after load, ten 30 s generates on seeds 1051/2047/3089 for Indus, two for the stock models as in their
baselines, 20 s post-idle, unload), MiB above about:blank. Each config starts from a seeded Helium profile with the model
already in OPFS, so no row measures a download. WASM rows run Helium with `--disable-gpu`. Three modes:

- `/?ui=0` + `window.ttsEngineTools.call` (the JS agent path);
- `/` with the interface mounted (what a person opens);
- URL mode, one page load per call (`/?tool=speak&…`, `delivery=inline`), each call a fresh document in the same tab.

"product at task start" is the build as it was before this work (frozen in `/tmp/p3f/before-dist`); it already unloaded
after 5 s idle (`idleUnloadMs`), but without the released state, per-request policy, page-hide release or URL-mode free.
Kokoro rows use P3-E's Kokoro adapter and recipe as they were in the tree.

| model | tier | page | runs | loaded-idle MiB | peak working MiB | GPU buffers MiB | idle CPU % core | J / audio-s | after unload MiB (vs open) | warm 30 s time s | first-call extra ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Indus Pocket | gpu | prototype app (baseline) | 2 | 663 | 696 | 411 | 0.15 | 0.220 | -1 | 0.72 | 0 |
| Indus Pocket | gpu | product at task start, `/?ui=0` + JS tools | 1 | 17 | 408 | 298 | 0.20 | 0.217 | 3 | 0.73 | 154 |
| Indus Pocket | gpu | product at task start, UI mounted (`/`) | 1 | 43 | 418 | 298 | 1.18 | 0.217 | -5 | 0.74 | 149 |
| Indus Pocket | gpu | product, `/?ui=0` + JS tools, kept resident (releaseAfterMs 0) | 1 | 339 | 392 | 298 | 0.23 | 0.225 | 6 | 0.73 | 0 |
| Indus Pocket | gpu | product, `/?ui=0` + JS tools, released 5 s after a request | 2 | 18 | 401 | 298 | 0.19 | 0.215 | 1 | 0.74 | 182 |
| Indus Pocket | gpu | product, URL mode, released 5 s after a request | 2 | 67 | 558 | 298 | 0.42 | 0.280 | 29 | 0.75 | 130 |
| Indus Pocket | gpu | product, UI mounted (`/`), released 5 s after a request | 2 | 44 | 421 | 298 | 0.36 | 0.221 | -2 | 0.74 | 151 |
| Indus Pocket | wasm | prototype app (baseline) | 2 | 1366 | 1854 | n/a | 0.47 | 2.452 | 24 | 3.74 | n/a |
| Indus Pocket | wasm | product at task start, `/?ui=0` + JS tools | 1 | 58 | 1809 | 0 | 0.03 | 2.572 | 47 | 3.92 | 1081 |
| Indus Pocket | wasm | product at task start, UI mounted (`/`) | 1 | 61 | 1828 | 0 | 1.10 | 2.523 | 13 | 3.78 | 913 |
| Indus Pocket | wasm | product, `/?ui=0` + JS tools, kept resident (releaseAfterMs 0) | 1 | 1142 | 1699 | 0 | 0.20 | 2.788 | 30 | 4.14 | 0 |
| Indus Pocket | wasm | product, `/?ui=0` + JS tools, released 5 s after a request | 2 | 46 | 1702 | 0 | 0.10 | 2.444 | 19 | 3.69 | 899 |
| Indus Pocket | wasm | product, URL mode, released 5 s after a request | 2 | 114 | 3162 | 0 | 0.15 | 2.729 | 81 | 3.78 | 958 |
| Indus Pocket | wasm | product, UI mounted (`/`), released 5 s after a request | 2 | 77 | 1751 | 0 | 0.08 | 2.511 | 11 | 3.73 | 904 |
| Kokoro 82M | stock | prototype app (baseline) | 2 | 391 | 489 | n/a | 0.52 | 9.062 | 42 | 15.90 | n/a |
| Kokoro 82M | stock | product at task start, `/?ui=0` + JS tools | 1 | 34 | 474 | 0 | 0.08 | 9.506 | 9 | 16.10 | 879 |
| Kokoro 82M | stock | product at task start, UI mounted (`/`) | 1 | 58 | 499 | 0 | 0.41 | 9.266 | 4 | 15.99 | 884 |
| Kokoro 82M | stock | product, `/?ui=0` + JS tools, kept resident (releaseAfterMs 0) | 1 | 332 | 429 | 0 | 0.24 | 9.109 | 17 | 15.72 | 0 |
| Kokoro 82M | stock | product, `/?ui=0` + JS tools, released 5 s after a request | 2 | 40 | 494 | 0 | 0.10 | 9.142 | 28 | 15.56 | 875 |
| Kokoro 82M | stock | product, URL mode, released 5 s after a request | 2 | 47 | 752 | 0 | 0.20 | 9.735 | 25 | 16.88 | 853 |
| Kokoro 82M | stock | product, UI mounted (`/`), released 5 s after a request | 2 | 63 | 505 | 0 | 0.10 | 9.327 | 8 | 15.93 | 934 |
| Supertonic 3 | stock | prototype app (baseline) | 2 | 818 | 808 | n/a | 0.34 | 5.762 | 47 | 8.82 | n/a |
| Supertonic 3 | stock | product at task start, `/?ui=0` + JS tools | 1 | 27 | 923 | 0 | 0.10 | 5.766 | 11 | 8.45 | 1006 |
| Supertonic 3 | stock | product at task start, UI mounted (`/`) | 1 | 52 | 927 | 0 | 0.34 | 5.660 | 1 | 8.49 | 1056 |
| Supertonic 3 | stock | product, `/?ui=0` + JS tools, kept resident (releaseAfterMs 0) | 1 | 655 | 756 | 0 | 0.23 | 5.484 | 26 | 8.54 | 0 |
| Supertonic 3 | stock | product, `/?ui=0` + JS tools, released 5 s after a request | 2 | 42 | 913 | 0 | 0.08 | 5.856 | 32 | 8.67 | 1086 |
| Supertonic 3 | stock | product, URL mode, released 5 s after a request | 2 | 44 | 1567 | 0 | 0.14 | 5.914 | 20 | 8.64 | 922 |
| Supertonic 3 | stock | product, UI mounted (`/`), released 5 s after a request | 2 | 59 | 931 | 0 | 0.11 | 5.781 | 7 | 9.27 | 1168 |

| model | tier | mode | loaded-idle: baseline / product (ratio) | peak working (ratio) | idle CPU % core | J / audio-s (ratio) | first-call extra ms |
|---|---|---|---|---|---|---|---|
| Indus Pocket | gpu | `/?ui=0` + JS tools | 663 / 18 (38x) | 696 / 401 (1.7x) | 0.19 | 0.220 / 0.215 (1.0x) | 182 |
| Indus Pocket | gpu | URL mode | 663 / 67 (9.9x) | 696 / 558 (1.2x) | 0.42 | 0.220 / 0.280 (0.8x) | 130 |
| Indus Pocket | gpu | UI mounted (`/`) | 663 / 44 (15x) | 696 / 421 (1.7x) | 0.36 | 0.220 / 0.221 (1.0x) | 151 |
| Indus Pocket | wasm | `/?ui=0` + JS tools | 1366 / 46 (30x) | 1854 / 1702 (1.1x) | 0.10 | 2.452 / 2.444 (1.0x) | 899 |
| Indus Pocket | wasm | URL mode | 1366 / 114 (12x) | 1854 / 3162 (0.6x) | 0.15 | 2.452 / 2.729 (0.9x) | 958 |
| Indus Pocket | wasm | UI mounted (`/`) | 1366 / 77 (18x) | 1854 / 1751 (1.1x) | 0.08 | 2.452 / 2.511 (1.0x) | 904 |
| Kokoro 82M | stock | `/?ui=0` + JS tools | 391 / 40 (9.8x) | 489 / 494 (1.0x) | 0.10 | 9.062 / 9.142 (1.0x) | 875 |
| Kokoro 82M | stock | URL mode | 391 / 47 (8.4x) | 489 / 752 (0.6x) | 0.20 | 9.062 / 9.735 (0.9x) | 853 |
| Kokoro 82M | stock | UI mounted (`/`) | 391 / 63 (6.2x) | 489 / 505 (1.0x) | 0.10 | 9.062 / 9.327 (1.0x) | 934 |
| Supertonic 3 | stock | `/?ui=0` + JS tools | 818 / 42 (20x) | 808 / 913 (0.9x) | 0.08 | 5.762 / 5.856 (1.0x) | 1086 |
| Supertonic 3 | stock | URL mode | 818 / 44 (19x) | 808 / 1567 (0.5x) | 0.14 | 5.762 / 5.914 (1.0x) | 922 |
| Supertonic 3 | stock | UI mounted (`/`) | 818 / 59 (14x) | 808 / 931 (0.9x) | 0.11 | 5.762 / 5.781 (1.0x) | 1168 |

Ratios are against the prototype-app baselines at the top of this file (MiB above blank). GPU PCM is bit-identical to the
product at task start on all three seeds in every mode (sha256 of each generate; `0540cc18…`, `96d0b9fd…`, `279e6109…`),
and the teacher gate (`gate.mjs`) passes. WASM PCM matches the lab `mimiBlock: 8` rows (`6a96cd54…`, `5e5973f9…`,
`46b3fd17…`; 158.7 dB SNR against the default block, same stop frames). Kokoro and Supertonic PCM match the product at task start.
Warm 30 s time (median generate): GPU 710 ms against 690 ms in the prototype (+2.8%; +0.6% against the product at task
start, so the app path, not this change), WASM 3552 ms against 3596 ms (−1.2%).

### Where the app adds memory over the lab page, and what was cut

| finding | effect | change |
|---|---|---|
| Agent paths loaded nothing extra already | `/?ui=0` and URL mode load the 26 KB boot chunk only; React and UI SDK (468 KB) load on `/` alone | UI mount now also waits until the tab is visible (`src/boot.ts`) |
| The UI polled `resources()` every 5 s and re-rendered on every `speaking` event | UI idle CPU 1.18 / 1.10 % core (GPU / WASM, task start) | poll removed, refresh on host events only: **0.36 / 0.08 %** |
| Cached engine files were never refreshed, so an offline page ran stale adapters | correctness (selftest ran the old adapter) | runtime cache refreshes a file whose cached Content-Length differs from `index.json` sizes, without reading the body (reading it pulled the 14.8 MB ORT wasm into the renderer, +40 to +60 MiB idle; caught and fixed before these rows) |
| URL mode: the previous page's model stayed resident while the next page loaded its copy | GPU URL post-idle 63 to 78 MiB, WASM peak about two models | `pagehide` releases every model; speak in URL mode unloads before it reports `done` |
| WASM decoder block 32 | peak 1809 MiB (task start) | `mimiBlock: 8`: **1702 MiB** |
| `resources()` on a released model | would spawn a worker to answer | answers from the host's records, 0 bytes |
| Page open | the app page costs +9 to +13 MiB over a blank page at open (a blank HTML page: +3 to +5) | none left to cut on agent paths: the boot chunk, tool table and service worker |
| Released residue | +14 to +18 MiB renderer allocator slack after the workers end, same in the lab page; +3 to +4 MiB per release/reload cycle, returned by the next GC | not reachable from the page |
| The interface itself | `/` costs +28 MiB renderer and +7 to +9 MiB GPU process at open (130 DOM nodes, 5 MB JS heap; compositor layers and fonts) | none: it is the UI a person asked for; agents should use `/?ui=0` or URL mode |

So in the agent path the app costs about 10 MiB of page plus the same release residue as the lab page: GPU loaded-idle
18 MiB against the lab's 7, WASM 46 against 29.

### URL mode

Every call is a new document, so it pays a model load per call (`first-call extra ms` on every call, which is why its
J / audio-s is higher) and its post-idle includes earlier pages' renderer memory until a GC (67 MiB GPU, 114 MiB WASM).
Its peak is about twice the JS path's when calls come back to back: the old page's worker has been terminated before
`done`, but the OS takes the freed heaps back 1 to 3 s later while the next page is already loading its copy. With a pause
before each call, which any agent's turn adds, it matches the JS path: with a 3 s pause before each call (`urlGapMs`, label `gap3s-*`) the peak is 1597 MiB (WASM) and 1004 MiB (Supertonic), against 3162 / 1567 back to back and
1702 / 913 in the JS path. One of the two WASM URL runs ended 63 MiB over page-open at the 3 s unload mark (the other 9),
the only row outside the 50 MiB line, for the same reason. An agent making many calls should use the JS path.

### 100x verdict, product

| metric | 100x? | product (agent path `/?ui=0`; UI; URL) |
|---|---|---|
| loaded-idle memory | **no**: 38x GPU, 30x WASM, 20x Supertonic, 9.8x Kokoro (UI 15x / 18x / 14x / 6.2x; URL 9.9x / 12x / 19x / 8.4x) | 100x needs at most 6.6 MiB (GPU) to 13.5 MiB (WASM) above blank; opening the app page alone costs 9 to 13 MiB and a blank page 3 to 5, so the floor is the page, not the engine |
| peak working memory | **no**: 1.7x GPU, 1.1x WASM, 1.0x Kokoro, 0.9x Supertonic | model weights (see floor table); Supertonic's product peak (913) is above its prototype baseline (808) and was the same at task start (923): the stock adapter as shipped, not this change |
| GPU buffers | **no**: 1.4x (411 to 298) | weights |
| idle CPU | already under 1%: 0.08 to 0.36 % core in every row | UI went from 1.1 to 1.2 % to 0.08 to 0.36 % (poll removed) |
| energy per audio-second | **no**: 1.0x (URL mode 0.8 to 1.0x, a load per call) | same arithmetic |
| after unload | within 50 MiB of page-open in every row but one WASM URL run (see above) | |
| first call after a release | +130 to 180 ms GPU, +0.9 s WASM, +0.85 to 1.1 s stock | reported as `timings.reload` and `timings.loadMs`; `releaseAfterMs: 0` keeps a model resident (rows "kept resident") |

Load average at row start: 1.5 to 7 for all product rows except one UI GPU run at 30 (its memory matches the other run;
its timing is not used), and 10.4 for the WASM task-start JS row. The kept-resident WASM row ran at 6.6 and reads +12%
slower; its released twins at 3.8 and 7.1 read 3.68 and 3.64 s.

## Requests to the host owner

`bench/footprint/HOST-REQUESTS.md`: release 5 s after the last request and report the reload time (the lever behind the 95x
and 47x rows), call `dispose()` on unload, `TierFiles.rows()` for the LUT, pass `mimiBlock: 8` for the WASM tier, and
answer `resources()` without spawning a worker.

## Not done or not verified

- Kokoro and Supertonic: no engine-level work (host-owned adapters); their product rows measure the release policy.
- Product UI rows were measured before the interface stopped asking `resources()` for `measureUserAgentSpecificMemory`
  (`resources({ agentMemory: false })`, a fix for the Resources readout lagging the idle release); agent-path rows are
  unaffected, UI rows can only get cheaper.
- Product rows are one build each (`/tmp/p3f/after-dist`, `/tmp/p3f/before-dist`); the task-start rows are one run, the
  others two.
- f16 flow/decoder weights (about 3.5x working instead of 2.0x) were not attempted: they change precision and would need the
  teacher gate and tier B.
- The shared-voice-prefix KV (saves about 18 MiB) is implemented but off: Metal reorders the attention sums, so PCM is not
  bit-identical and stop frames moved.
- Chunk size of the host's 16 MiB shard reads versus the lab's 1 MiB was not measured.
- Energy is idle-subtracted package power from macmon on a machine shared with other agents (load average up to 20 in some
  windows); J per audio-second agrees within about 7% between runs.
- WASM growth over ten generates misses the 2% line in the released configuration (see above).

## Reproduce

```sh
cd $P/app   # the bench lock lives here
bun bench/lock.mjs -- bash $R/bench/footprint/baseline.sh
bun bench/lock.mjs -- bash $R/bench/footprint/after.sh
bun bench/lock.mjs -- bash $R/bench/footprint/after-wasm.sh
bun $R/bench/footprint/table.mjs
vite build && cp -R dist /tmp/p3f/after-dist   # product rows: a frozen build
bun bench/lock.mjs -- bash $R/bench/footprint/product.sh
bun $R/bench/footprint/table.mjs --product
```
