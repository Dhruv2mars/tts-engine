# Kokoro-82M as served by tts-engine

- Model: Kokoro-82M v1.0 by **hexgrad** — https://huggingface.co/hexgrad/Kokoro-82M (architecture: StyleTTS 2 by Li et al., ISTFTNet)
- ONNX export and voice files: **onnx-community** — https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX (revision 1939ad2a8e416c0acfeecc08a694d14ef25f2231)
- Licence: Apache License 2.0 (full text in LICENSE next to this file). Neither upstream repository ships a NOTICE file.

## Changes made by tts-engine
`model_quantized.onnx`, `tokenizer.json` and the voice files `voices/*.bin` are unmodified. Each file is split into byte shards of at most 24 MiB for hosting and reassembled byte-for-byte in your browser. The sha256 of `model_quantized.onnx` and the voice files was checked against the upstream repository on 2026-12-04.

## Phonemizer
Text is turned into phonemes by eSpeak NG 1.52.0 (GPL-3.0-or-later), compiled to WebAssembly by tts-engine's build script and run as a separate program in its own Web Worker. It is served from /vendor/espeak/ with its licence (/vendor/espeak/COPYING) and its complete source (/vendor/espeak/source/); details: /licenses/espeak-ng/SOURCE.md.
