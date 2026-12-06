# tts-engine

<sub>Developed on <a href="https://entire.com/et/dhruv2mars/tts-engine">Entire</a>. The GitHub copy is a read-only mirror for CI; open issues and changes on Entire.</sub>

A command-line text-to-speech engine for [Edge0/Audio8-TTS-Realistic-Air](https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air)
(0.6B DualAR model + 44.1 kHz neural codec, 23 languages, zero-shot voice cloning, Apache-2.0), written in Rust for
CPU-only Linux and macOS machines. No Python, PyTorch, ONNX Runtime or GPU.

- **Quality:** the release's own numerics. Default `--precision exact` keeps the bf16 weights and computes in f32,
  like the official PyTorch code on CPU: teacher-forced logits match it to < 1e-3, greedy decoding reproduces its codes
  frame for frame, and the codec reproduces its waveform at 116 dB SNR. Output is 44.1 kHz WAV (16/24-bit PCM or float).
- **Speed:** own SIMD kernels (NEON, AVX2+FMA; AVX-512 GEMM for the codec), a thread pool built for batch-1 decoding,
  only the 4,097 sampleable logits instead of the 155,776-token vocabulary, and the audio codec running on its own
  threads while the next frames are generated. Audio streams out as it is made.
- **Memory:** one memory-mapped model file; only the weights a run needs are paged in (~1.5 GB peak RSS vs 4.0 GB for
  PyTorch); the decoder streams with bounded state regardless of length.

## Install

Linux (x86_64, aarch64) and macOS (Apple silicon, Intel), no root needed:

    curl -fsSL https://huggingface.co/Dhruv2mars/tts-engine/resolve/main/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"   # once per shell, unless ~/.local/bin is already on PATH
    tts-engine fetch                     # downloads 2.6 GB from Hugging Face (pinned revision, sha256-checked),
                                         # converts it to ~/.cache/tts-engine/audio8-realistic-air/model.tte (2.9 GB)
    tts-engine speak "Hello there." -o hello.wav

The script picks the prebuilt binary for the machine (Linux: glibc >= 2.17 build, or the static musl build elsewhere),
checks its SHA-256 and puts it in `~/.local/bin` (printing the PATH line to add if needed). It downloads from Hugging
Face, the host `fetch` needs anyway, then from GitHub Releases; when neither has a fitting binary it builds the release
source with `cargo`. Options are environment variables: `TTS_ENGINE_VERSION=v0.1.0`, `TTS_ENGINE_INSTALL_DIR=...`,
`TTS_ENGINE_LIBC=musl`, `TTS_ENGINE_FROM_SOURCE=1`. The same script is at
`https://github.com/Dhruv2mars/tts-engine/releases/latest/download/install.sh`, and the binaries can be downloaded by
hand from [Hugging Face](https://huggingface.co/Dhruv2mars/tts-engine/tree/main) or
[GitHub Releases](https://github.com/Dhruv2mars/tts-engine/releases) (`tts-engine-<target>.tar.gz`, `SHA256SUMS`).

From source (stable Rust; built with 1.93):

    cargo install --locked --git https://github.com/Dhruv2mars/tts-engine
    # or in a checkout: cargo build --release  ->  target/release/tts-engine

Portable Linux binaries from macOS or Linux (`cargo install cargo-zigbuild`, needs zig):

    cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.17   # any glibc >= 2.17 (recommended)
    cargo zigbuild --release --target x86_64-unknown-linux-musl       # fully static

Model files live in `$TTS_ENGINE_HOME` (default `$XDG_CACHE_HOME/tts-engine` or `~/.cache/tts-engine`). `fetch` needs
~5.5 GB free while converting and deletes the downloads afterwards (`--keep-source` keeps them).

Releases: push a `v*` tag matching `Cargo.toml`'s version; CI builds, tests and installs every target, publishes the
GitHub Release, and `scripts/publish-hf.sh <tag>` copies it to Hugging Face.

## Use

    tts-engine speak "Hello there." -o hello.wav
    tts-engine speak -f chapter.txt -o chapter.wav          # long text: split at sentences, one consistent voice
    echo "Streaming to a player." | tts-engine speak -o - | ffplay -nodisp -autoexit -
    tts-engine voice add anna anna.wav --text "Exact transcript of anna.wav."
    tts-engine speak "Now in Anna's voice." --voice anna -o anna-says.wav
    tts-engine speak "Bonjour !" --voice ref.mp3 --voice-text "Transcript." -o out.wav   # one-off reference (ffmpeg for non-WAV)

Each run prints one JSON line, e.g.
`{"ok":true,"path":"hello.wav","audio_seconds":8.7,"seconds":11.2,"rtf":1.28,"first_audio_ms":1107,...,"peak_rss_mb":1564}`
(on stderr when the audio goes to stdout). Errors exit non-zero with `tts-engine: <reason>`.

| option | default | |
|---|---|---|
| `--precision exact\|fast` | exact | `fast`: int8 weights (per-64 scales), ~2x faster generation; its deviation from f32 is the size of the official bf16 GPU inference's own (see Quality) |
| `--temperature`, `--top-p`, `--top-k` | 0.7, 0.9, 50 | the release's `generation_config.json`; repetition-aware sampling as in the release |
| `--seed N` | random | same seed + same text + same settings = same audio |
| `--greedy` | off | argmax decoding (deterministic, less natural) |
| `--bits 16\|24\|32` | 16 | WAV sample format; 32 = float |
| `--max-chars N` | 300 | longest chunk of text per generation |
| `--threads N`, `--codec-threads N` | all, half | the codec's share decodes audio while the rest generates; 0 = take turns |
| `--batch N` | 4 | long text: up to N chunks generate together, sharing one pass over the weights per frame; 1 = one at a time |

`tts-engine info` prints paths, the CPU kernel in use and the thread count; `tts-engine bench` times a fixed text.

**Background engine.** `speak` runs in a background `tts-engine serve` process that it starts on first use. The process
keeps the model mapped and the codec and tokenizer ready, so later requests skip setup, and it exits after 15 minutes
without a request, which frees all its memory (`TTE_IDLE_MINUTES` changes that; `tts-engine stop` exits it now).
Requests run one at a time. Each one gets the caller's stdin, stdout, stderr and working directory, so output,
streaming, progress and exit codes are the same as a plain run. A new version or different `TTE_*` settings start a
fresh engine. `TTE_SERVE=0` runs each request in its own process, which frees its memory as soon as it ends. Where
a sandbox forbids Unix sockets, or an engine it starts exits before listening, `speak` runs in its own process
at once.

**Updates.** Installed binaries update themselves. Before `speak`, `voice`, `fetch`, `info` or `bench` runs (at most
every `TTE_UPDATE_MINUTES`, default 1440 = once a day, since a check can take seconds through a slow proxy; 0 = every run), the CLI reads the published version from Hugging Face (GitHub Releases as a fallback). When a newer
version exists, it downloads that release's binary for this machine, checks its SHA-256 against the release's
`SHA256SUMS` and that it runs, puts it in place, and runs the same command with it. Offline or failed checks never
stop a command. `TTE_NO_UPDATE=1` turns this off, and `tts-engine update` checks now. Builds from source do not update
themselves. Downloads (`fetch` and updates) use proxies like curl: `https_proxy`, then `all_proxy` (SOCKS proxies
are skipped), and trust the CA file in `SSL_CERT_FILE` on top of the system bundle, for proxies that re-sign TLS.

Environment switches, for tuning and comparisons (the defaults are the measured best):

| variable | effect |
|---|---|
| `TTE_THREADS=N` | default thread count |
| `TTE_ISA=avx2|scalar` | force a lower x86 kernel tier (default: AVX-512 if present, else AVX2) |
| `TTE_WINOGRAD=0` | direct 7-tap codec convolutions instead of Winograd F(4,7) (slower, ~150 MB less memory) |
| `TTE_HUGEPAGES=1` | copy the generation weights into a 2 MiB-aligned, transparent-huge-page mapping (Linux) |
| `TTE_PIN=1` | pin each generation and codec thread to its own CPU (Linux) |
| `TTE_SERVE=0` | no background engine: every `speak` loads the model in its own process |
| `TTE_IDLE_MINUTES=N` | minutes without a request before the background engine exits (default 15) |
| `TTE_NO_UPDATE=1` | no self-update |
| `TTE_UPDATE_MINUTES=N` | minutes between update checks (default 1440 = once a day; 0 = before every command) |

Languages (from the model card): Chinese, Cantonese, English, Japanese, Korean, German, French, Spanish, Italian,
Russian, Portuguese, Dutch, Polish, Arabic, Finnish, Hindi, Indonesian, Malay, Norwegian, Swedish, Thai, Turkish,
Vietnamese. Quality varies by language; see the model card's evaluation.

## How it works

| stage | what runs |
|---|---|
| text | the release tokenizer (Qwen2 BPE) and its chat-style prompt, with an optional reference voice (codec codes + exact transcript) |
| slow AR | 24-layer transformer (896 wide, GQA 14/2) over the prompt (batched, gemm) then one position per audio frame (matvec, weights streamed once per frame) |
| sampling | semantic logits restricted to the 4,096 semantic tokens + EOS (only those rows are computed), legacy top-k/top-p, temperature, repetition-aware resampling |
| fast AR | 4-layer transformer, 10 positions per frame, predicts codebooks 1-9 |
| codec | causal decoder (window-128 transformer, ConvNeXt upsampling, snake-activated conv-transpose blocks), streamed in 8-frame batches with exact state carry-over; 2048 samples per frame at 44.1 kHz |

Code: `src/model.rs` (DualAR), `src/generate.rs` (prompts, sampling, batched generation), `src/codec/` (codec), `src/kernels.rs` (SIMD),
`src/pool.rs` (threads), `src/store.rs` (model file, converter, torch checkpoint reader), `src/cli.rs`, `src/serve.rs` (background
engine), `src/update.rs` (self-update).

## Quality and performance evidence

Reference: the official PyTorch implementation (transformers 4.57.3, torch 2.8.0) on CPU in f32; scripts in `tools/ref/`.

| check | result |
|---|---|
| teacher-forced semantic logits, 149 frames | max abs diff 8e-4, argmax 149/149, KL ~1e-10 |
| teacher-forced codebook logits, 1,341 decisions | max abs diff 9e-4, argmax 1341/1341 |
| greedy decoding from the same prompt | 149/149 frames identical to PyTorch (60/60 with a cloned-voice prompt) |
| prompts (plain and cloned-voice) | token-for-token identical to the release processor |
| x86 AVX2 kernels (static musl build under `qemu-x86_64 -cpu max`) | same logits (max diff 6.6e-4), greedy 149/149 identical, codec 116.5 dB SNR |
| x86 AVX-512 and AVX2 multi-vector kernels on a 9-vCPU EPYC | unit tests vs f64 reference pass on both tiers |
| batched generation (`--batch`) | each chunk keeps its own seed-derived RNG and cache; single-chunk output is bit-identical to unbatched |
| codec decode of those codes | 103.6 dB SNR vs PyTorch with Winograd F(4,7) convolutions (116.6 dB direct, `TTE_WINOGRAD=0`); streamed decode within 3e-5 of one-shot |
| codec encode (voice cloning) | 1490/1490 codes identical |
| whisper-small round trip | English (plain, cloned voice, 35 s two-chunk story), French and Hindi transcribe correctly |

Sampling-distribution drift from PyTorch f32 (mean KL, top-50, T = 0.7), to choose `--precision`:

| | semantic | codebooks |
|---|---|---|
| ours, exact | 7e-11 | 2e-10 |
| ours, fast (int8) | 1.1e-3 | 1.1e-2 |
| official PyTorch in bf16 (how the model card was evaluated) | 3.4e-3 | 1.0e-2 |

Speed, `tts-engine bench` text (8.7 s of English speech) and a 7-chunk story (46 s of speech, `--max-chars 120`):

| machine | run | wall time | real-time factor | first audio | peak RSS |
|---|---|---|---|---|---|
| Apple M1 (4P+4E) | official PyTorch, CPU f32, 8 threads | 51.1 s for 7.4 s | 6.9 | | 4.0 GB |
| Apple M1 | exact, 8 threads (4 codec) | 9.6 s | 1.10 | 1.06 s | 1.71 GB |
| Apple M1 | story, exact, `--batch 1` | 50.9 s | 1.10 | 1.0 s | 1.75 GB |
| Apple M1 | story, exact, `--batch 4` (default) | 38.4 s | **0.83** | 1.0 s | 1.81 GB |
| EPYC, 9 vCPU, AVX-512 | exact, 9 threads (4 codec) | 9.9 s | 1.13 | 1.9 s | 1.76 GB |
| EPYC | fast, 9 threads (4 codec) | 9.9 s | 1.14 | 1.8 s | 1.75 GB |
| EPYC | story, exact, defaults (`--batch 4`, 4 codec), two runs | 45.7 s / 48.5 s | **0.99 / 1.05** | 1.7-1.8 s | 1.85 GB |
| EPYC | story, fast, `--batch 1`, 3 codec | 50.5 s | 1.09 | 2.0 s | 1.81 GB |

On the EPYC the AVX-512 kernels took exact mode from RTF 1.46 to 1.13 (the previous AVX2-only build); `fast` no longer
wins there, so keep the default `exact`. Generation streams ~1.9 GB of weights per frame and is bandwidth-bound on one
stream; `--batch` shares each pass over the weights between chunks, after which the codec (compute-bound, ~0.5 s per audio
second on the M1 with Winograd) sets the pace of long text.

Measured on the EPYC and left out of the defaults: CPU-specific builds (`-C target-cpu=x86-64-v3`, `x86-64-v4`,
`znver4`) land within run-to-run noise of the generic build (story RTF 0.97-1.05), so one generic x86_64 binary
ships. `TTE_HUGEPAGES=1 TTE_PIN=1` sped the short text up (RTF 1.15 -> 1.10 in that run; an earlier run of the same defaults
measured 1.13, the table above) but `TTE_PIN=1` slowed the long story
(0.99 -> 1.12), so both stay opt-in.

Recipes:

- Long text: keep `--batch 4` (default). With few cores, give the codec more: `--codec-threads` about half the threads.
- Latency-sensitive short text: defaults; streaming (`-o -`) starts playback at first audio (~1-2 s).
- Linux, quiet machine: try `TTE_HUGEPAGES=1` and `TTE_PIN=1` and keep them only if they help on text like yours
  (time a representative `speak`, not just `bench`: pinning helped short text and slowed long text on the EPYC).

## Licence

Code: Apache-2.0. The model (downloaded by `fetch`, not part of this repository) is Apache-2.0 by Edge0; its LICENSE and
NOTICE are copied next to the converted model.
