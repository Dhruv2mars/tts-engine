# Indus Pocket TTS (Inaya) as served by tts-engine

- Model: Indus Pocket TTS by **Indus Labs** — https://huggingface.co/Indus-Labs/indus-pocket-tts (revision 39899d3c1dcda47a7ef167cd222419feb86abeb9)
- Base model: Pocket TTS by **Kyutai** — https://huggingface.co/kyutai/pocket-tts
- ONNX export: **Scribe Animator / OHO Tech** — https://huggingface.co/sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8 (revision c97aa3318cda8c1578cd4c38e96ac75d3c57094d)
- Licence of the model weights, voice state and tokenizer: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/ (legal code: https://creativecommons.org/licenses/by/4.0/legalcode.en)

## Changes made by tts-engine
- The `wasm` tier uses ONNX graphs re-exported by tts-engine from the same weights (a batch axis added throughout, multi-frame Mimi decoder; the INT8 main-model weights are byte-identical to the Scribe export), with the publisher's tokenizer and Inaya voice state unchanged.
- All files are split into byte shards of at most 24 MiB for hosting and reassembled unchanged in your browser.
- The `gpu` tier repacks the same weights into WebGPU buffer layouts (`loop.bin`, `mimi.bin`, `text-lut.bin`) with INT8 weight storage. No new training, finetuning or voice cloning.

## Use terms passed on as notice
The publisher states that use is subject to Kyutai's prohibited-use terms: no voice impersonation or cloning without explicit, lawful consent; no fraud, deceptive calls, misinformation, or presenting generated audio as genuine recordings of real people or events; no unlawful, harmful, harassing or privacy-invasive content. Tell listeners they are hearing a machine where the law requires it.

No endorsement by Indus Labs, Kyutai or Scribe Animator / OHO Tech is implied. The models are provided as-is, without warranties (CC BY 4.0 §5). The publisher's licence text, the converter's notice and attribution file are kept unchanged next to this file: LICENSE.md, NOTICE.txt, ATTRIBUTION.md.
