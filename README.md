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

`tts-engine info` prints paths, the CPU kernel in use and the thread count; `tts-engine bench` times a fixed text.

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

Code: `src/model.rs` (DualAR), `src/generate.rs` (prompts, sampling), `src/codec.rs` (codec), `src/kernels.rs` (SIMD),
`src/pool.rs` (threads), `src/store.rs` (model file, converter, torch checkpoint reader), `src/cli.rs`.

## Quality and performance evidence

Reference: the official PyTorch implementation (transformers 4.57.3, torch 2.8.0) on CPU in f32; scripts in `tools/ref/`.

| check | result |
|---|---|
| teacher-forced semantic logits, 149 frames | max abs diff 8e-4, argmax 149/149, KL ~1e-10 |
| teacher-forced codebook logits, 1,341 decisions | max abs diff 9e-4, argmax 1341/1341 |
| greedy decoding from the same prompt | 149/149 frames identical to PyTorch (60/60 with a cloned-voice prompt) |
| prompts (plain and cloned-voice) | token-for-token identical to the release processor |
| x86 AVX2 kernels (static musl build under `qemu-x86_64 -cpu max`) | same logits (max diff 6.6e-4), greedy 149/149 identical, codec 116.5 dB SNR |
| codec decode of those codes | 116.6 dB SNR vs PyTorch; streaming == one-shot |
| codec encode (voice cloning) | 1490/1490 codes identical |
| whisper-small round trip | English (plain, cloned voice, 35 s two-chunk story), French and Hindi transcribe correctly |

Sampling-distribution drift from PyTorch f32 (mean KL, top-50, T = 0.7), to choose `--precision`:

| | semantic | codebooks |
|---|---|---|
| ours, exact | 7e-11 | 2e-10 |
| ours, fast (int8) | 1.1e-3 | 1.1e-2 |
| official PyTorch in bf16 (how the model card was evaluated) | 3.4e-3 | 1.0e-2 |

Speed on an Apple M1 (4 performance + 4 efficiency cores), `tts-engine bench` text (8.7 s of English speech), best of two
runs with other apps using ~2 cores:

| | wall time | real-time factor | peak RSS |
|---|---|---|---|
| official PyTorch, CPU f32, 8 threads | 51.1 s for 7.4 s | 6.9 | 4.0 GB |
| tts-engine exact, 4 threads, codec in turn | 13.5 s | 1.55 | 1.56 GB |
| tts-engine exact, 4 threads (2 codec) | 11.3 s | 1.29 | 1.52 GB |
| tts-engine exact, 8 threads (4 codec) | 11.2 s | 1.28 | 1.56 GB |
| tts-engine fast, 8 threads (4 codec) | 12.4 s | 1.44 | 1.19 GB |

`fast` halves the weight bytes per frame, but on the M1 the codec, not generation, sets the pace once the two overlap;
on a quieter run it reached RTF 1.20 at 4 threads. Its gain is largest where generation is the bottleneck.

Generation is memory-bandwidth-bound (exact streams ~1.9 GB of weights per 46 ms audio frame; M1 sustains ~52 GB/s);
the codec is compute-bound (~143 GFLOP per audio second). On a machine with more bandwidth and equal cores (e.g. a
9-vCPU EPYC) both run faster; `tts-engine bench` measures it, and `--codec-threads` tunes the split.

## Licence

Code: Apache-2.0. The model (downloaded by `fetch`, not part of this repository) is Apache-2.0 by Edge0; its LICENSE and
NOTICE are copied next to the converted model.
