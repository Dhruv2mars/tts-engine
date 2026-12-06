# tts-engine — checklist

**Plan (5 Dec, owner):** rebuild tts-engine as a CLI for Madhav's sandbox (Debian, 9 vCPU AMD EPYC with AVX2 + AVX-512,
9.7 GiB RAM, no swap, 15 GB disk, no GPU, no admin). Model: Edge0/Audio8-TTS-Realistic-Air. Goals, in order: best quality
(sound + technical: 44.1 kHz), best speed, best memory/resource efficiency. Language is free ("whatever achieves the goals").
The browser app is superseded (last state: tag `web-app-final`).

**Done =**
1. `tts-engine fetch` downloads the pinned release (sha256-checked) and converts it; `tts-engine speak` writes 44.1 kHz
   speech from text, with and without a cloned voice, for long text too, on Linux x86_64 (static/portable binary).
2. Quality proven against the official PyTorch implementation: teacher-forced logits match (exact mode), greedy decoding
   reproduces the reference codes, codec decode matches the reference waveform; ASR round-trip of the output is right.
3. Speed and memory measured against the official PyTorch CPU path on the same machine (RTF, first-audio latency, peak RSS)
   and documented with honest caveats about the target (no AVX-512 box available to me).

Decisions:
- Rust, no ML framework: own bf16/int8 matvec kernels (NEON, AVX2+FMA, scalar), `gemm` for batched products, own thread
  pool with owner-first work stealing; mmap'd single-file model (`.tte`).
- Only the 4,097 sampleable logits are computed (semantic tokens + EOS), not the 155,776-row vocabulary.
- `--precision exact` (default): release bf16 weights, f32 math = PyTorch f32 to ~1e-3 logits. `fast`: int8 (per-64
  scales); its deviation from f32 is the same size as the official bf16 GPU inference's own (semantic KL 1.1e-3 vs 3.4e-3,
  codebook KL 1.1e-2 vs 1.0e-2), about 2x faster.

- [x] Reference harness: PyTorch dumps (tools/ref/reference.py, teacher.py, compare.py); PyTorch CPU baseline on M1:
  RTF 6.9 (44.9 s generate + 6.2 s decode for 7.4 s audio), peak RSS 4.0 GB
- [x] Model file + converter (safetensors + torch .pth via own pickle reader, weight norm folded)
- [x] DualAR model: prefill (gemm) + decode (matvec), RAS sampling, prompts (plain / reference voice)
  - verified: teacher-forced logits max|diff| 8e-4, 149/149 + 1341/1341 argmax, greedy 149/149 frames identical
- [x] Codec decoder (streaming, exact) + encoder (voice cloning)
  - verified: decode SNR 116.6 dB vs PyTorch, streaming == one-shot, encode 1490/1490 codes identical
- [x] CLI: speak (stdin/file/args, chunking with voice carry-over, streaming WAV), voice add/list/rm, fetch, info, bench
- [x] Perf: AR/codec overlap on separate thread groups; thread split tuning (x86 speed not measurable here: no
  x86 box, Docker amd64 runs under Rosetta/QEMU)
- [x] Linux x86_64 build (static musl), AVX2 parity under `qemu-x86_64 -cpu max`: logits, greedy 149/149, codec 116.5 dB
- [x] Quality: ASR round trip (whisper-cli) on outputs, exact vs fast listening notes
- [x] Remove the browser app from the tree; README for the CLI
- [x] Trail, sol-loop review (4 rounds, GPT-6.2 Sol: approved), merge
- Ideas not done: lossless 12-bit weights (4-bit exponent window + sparse fixups, -25% bytes); AVX-512 kernels (gemm
  already dispatches AVX-512 for the codec)

**Distribution (6 Dec):** make the CLI one command to install for Madhav (Debian x86_64, no root, proxy: Hugging Face
and cargo's index reachable; crates.io API and Playwright CDN blocked) and for Linux x86_64/aarch64 + macOS.
Done = `curl ... | sh` from a clean Linux container installs a working `tts-engine` into ~/.local/bin from the
published release, and CI proves every target installs.

- [x] install.sh: target detection (glibc >= 2.17 -> gnu, else musl), SHA-256 check, HF then GitHub, cargo fallback
- [x] CI workflow: test + build 6 targets, install.sh on Ubuntu x64/arm64, macOS, bare Debian and Alpine; v* tag -> GitHub Release
- [x] scripts/publish-hf.sh: copy a release to huggingface.co/Dhruv2mars/tts-engine; README Install
- [x] Local proof: install.sh from local files in fresh debian/alpine containers (amd64 + arm64), macOS clean HOME,
  broken first mirror skipped, cargo source fallback
- [x] GitHub mirror (github-mirror skill): Entire repo made public (Dhruv approved), github.com/Dhruv2mars/tts-engine,
  settings, enrolled, gate on (failing trail #100 blocked, #99 merged through it)
- [x] Trail #98 reviewed (sol-loop, 4 rounds, GPT-6.2 Sol: approved) and merged; v0.1.0 released on GitHub and HF
- [x] End-to-end from the published URLs: fresh Debian arm64, non-root: HF one-liner, fetch (233 s), speak (3.1 s of
  44.1 kHz audio, RTF 1.8 under Docker on M1); Debian amd64 via HF main and the v0.1.0 tag; macOS via GitHub
  Releases; `cargo install --git` from GitHub
- Not verified: Madhav's own proxy (HF is the host his model downloads already use; GitHub reachability unknown)

**Performance round 2 (6 Dec):** more speed on Madhav's 9-vCPU EPYC (AVX-512) and the M1 without losing quality.
Done = measured gains on both machines, parity checks unchanged (logits/greedy, codec SNR > 100 dB), README recipes.

- [x] Batched lockstep generation (`--batch`, default 4), shared prompt prefix, continuous refill: M1 story RTF 1.10 -> 0.83
- [x] Winograd F(4,7) codec convolutions: 1.5x faster decode, 103.6 dB SNR vs PyTorch; weights built during setup (first audio 2.0 -> 1.1 s)
- [x] AVX-512 + multi-vector AVX2 matvec kernels (shuffle-free bf16/int8): EPYC exact RTF 1.46 -> 1.13; tests pass on both tiers there
- [x] TTE_HUGEPAGES / TTE_PIN switches; pin bug (threads inherited CPU 0) found on the EPYC, fixed, verified in a Linux container
- [x] README: new numbers, env switches, recipes
- [x] Kit3 on the EPYC (pin fix, x86-64-v3/v4/znver4 builds): pinning works (no more one-core collapse); CPU builds
  within noise of generic (story RTF 0.97-1.05), so one generic binary; defaults give story RTF 0.99 and 1.05 (two runs), short 1.15
- [x] Release v0.2.0 (GitHub Release + Hugging Face), installed on the EPYC with the one-liner (tts-engine 0.2.0, AVX-512, bench RTF 1.21, default-settings story RTF 1.19)
- Ideas: avx512_bf16 dot products (vdpbf16ps) for generation, bf16 codec GEMMs, CPU-tier builds picked by install.sh

**Background engine + self-update (6 Dec, owner):** keep the model loaded between requests and unload it after 15 min
without one; the CLI updates itself to the latest release before it runs. Done = repeated `speak` calls served by one
resident process that exits after the idle time, with the same output as a plain run, and an older installed binary
replacing itself from a published release and finishing the command, on macOS and Linux.

- [x] `tts-engine serve` (started by `speak`): caller's stdio + cwd passed over a Unix socket, idle exit
  (TTE_IDLE_MINUTES, default 15), `stop`, restart on another build or TTE_* settings, cancel when the caller goes away
- [x] Self-update (release builds only, TTE_SELF_UPDATE at build time): VERSION from HF then GitHub, SHA256SUMS-checked
  archive, `--version` check, rename over the binary, re-run the command; at most one check a minute; TTE_NO_UPDATE=1
- [x] CI: release binaries built with TTE_SELF_UPDATE, VERSION in the release
- [x] Proof: macOS: daemon audio bit-identical to in-process (same seed), stdin, stdout stream, errors, concurrency,
  cancel, stop, idle exit; 0.2.99 -> 0.3.0 update from a local release server, bad checksum and offline leave the
  binary alone. Linux (debian:12 container, aarch64): same daemon checks, update + engine restart
- [x] Sol r1 fixes: engine exits when its caller goes away (even blocked on the caller's stdin), same-user peer check
  + 0600 socket, caller's umask, inherited descriptors closed, absolute home, GitHub fallback for the release files,
  version probe must exit 0, one store/codec/tokenizer path in run_speak
- [x] Trail #109 reviewed (sol-loop, 5 rounds, GPT-6.2 Sol: blockers/shoulds fixed, one nit declined), merged; v0.3.0 released
- [x] Madhav on 0.3.0 found two sandbox limits: (a) his agent's sandbox forbids AF_UNIX sockets and ends background
  processes after each command, so the engine cannot persist there (each call already frees its memory); 0.3.0 then
  waited 5 s for the engine on every call; (b) ureq took ALL_PROXY (socks5h) and webpki roots, but the sandbox proxy
  is HTTPS_PROXY and re-signs TLS with the CA in SSL_CERT_FILE, so update (and fetch) failed
- [x] 0.3.1: no engine attempt when Unix sockets are forbidden, and no wait once the started engine exits; curl-like
  proxy choice + SSL_CERT_FILE trust. Proof: mitmproxy as a re-signing HTTPS proxy with a dead SOCKS ALL_PROXY: 0.2.99
  updated itself to the real 0.3.0 from Hugging Face, fetch streamed; without SSL_CERT_FILE: UnknownIssuer as expected
- [x] 0.3.1 reviewed (sol-loop, 3 rounds), merged (trail #111), released; on Madhav's machine: speak 2.0 s wall with no
  engine wait (was +5 s), proxy reached, but his proxy takes 4-8 s per HTTPS connection, so the 3 s check timed out and
  each check would add that much to a command
- [x] 0.3.2: VERSION from HF raw/ (no redirect: one connection), 20 s timeout, checks every TTE_UPDATE_MINUTES (default
  15) instead of every minute. Proof: a 0.2.99 build updated itself to the published 0.3.1 via raw/
- [x] 0.3.2 reviewed (sol-loop, 2 rounds: approved), merged (trail #113), released; on Madhav's machine: tts-engine update
  through his proxy ok in 4.4 s (updated false, 0.3.2), speak 2.6 s wall
- [x] 0.3.3: update check once a day by default (owner: releases are rare); TTE_UPDATE_MINUTES still overrides
- [x] Table test for proxy selection + NO_PROXY bypass (`fetch::tests::proxy_routes`): every Sol case from the 0.3.1
  reviews fails on the code it was reported against (8d5573a: 8 routes, 5ae6209: 5, pre-#111 5bec532: 2), passes now
- [ ] 0.3.3 released; Madhav's 0.3.2 picks it up by itself on a normal command (end-to-end proof of self-update)
