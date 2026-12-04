// Source of truth for tools/pack.mjs: which source files each model tier fetches at run time, plus registry metadata.
// Adding a model: add an entry here (or straight to public/registry.json) and an adapter at public/engine/adapters/<id>.js.
export const SHARD_BYTES = 24 * 1024 * 1024; // every fetched file is at most this (static hosting limits, WebGPU binding limit)

const ORT = ['vendor/ort/ort.wasm.min.mjs', 'vendor/ort/ort-wasm-simd-threaded.mjs', 'vendor/ort/ort-wasm-simd-threaded.wasm'];

/** Runtime files (not model weights) copied into public/vendor/ by pack.mjs: [source relative to $P/app/node_modules, dest under public/] */
export const VENDOR = [
  ['onnxruntime-web/dist/ort.wasm.min.mjs', 'vendor/ort/ort.wasm.min.mjs'],
  ['onnxruntime-web/dist/ort-wasm-simd-threaded.mjs', 'vendor/ort/ort-wasm-simd-threaded.mjs'],
  ['onnxruntime-web/dist/ort-wasm-simd-threaded.wasm', 'vendor/ort/ort-wasm-simd-threaded.wasm'],
  ['@echogarden/espeak-ng-emscripten/espeak-ng.js', 'vendor/espeak/espeak-ng.js'],
  ['@echogarden/espeak-ng-emscripten/espeak-ng.data', 'vendor/espeak/espeak-ng.data'],
  ['@echogarden/espeak-ng-emscripten/COPYING', 'vendor/espeak/COPYING'],
];

const INAYA = ['inaya/bundle.json', 'inaya/tokenizer.model', 'inaya/inaya.safetensors'];

export const MODELS = [
  {
    id: 'indus-pocket',
    name: 'Indus Pocket TTS (Inaya)',
    description: 'Hindi and Hinglish speech, one voice (Inaya). Six-layer Pocket TTS finetune; 24 kHz.',
    languages: ['hi', 'en'],
    voices: [{ id: 'inaya', name: 'Inaya', languages: ['hi', 'en'] }],
    sampleRate: 24000,
    license: {
      name: 'CC BY 4.0', url: 'https://creativecommons.org/licenses/by/4.0/',
      attribution: 'Indus Pocket TTS by Indus Labs (Indus-Labs/indus-pocket-tts, rev 39899d3), based on Kyutai Pocket TTS. ' +
        'ONNX export sanjuoo7/indus-pocket-tts-hindi-onnx-inaya-weight8 (Scribe Animator / OHO Tech). ' +
        'Repacked by tts-engine (WebGPU weight packs, int8 weights); no new training. No endorsement implied.',
    },
    adapter: 'engine/adapters/indus-pocket.js',
    tiers: {
      gpu: {
        requires: { webgpu: true, webgpuFeatures: ['subgroups'] },
        runtime: [],
        // [source under $P/models, name in the tier]
        files: ['loop.json', 'loop.bin', 'text-lut.bin', 'mimi.json', 'mimi.bin', 'tokenizer.model', 'inaya.safetensors', 'bundle.json'].map((f) => ['inaya-gpu/' + f, f]),
      },
      wasm: {
        requires: { crossOriginIsolated: true },
        runtime: ORT,
        files: [...INAYA.map((f) => [f, f.split('/')[1]]),
          ['inaya-v2/text_conditioner.onnx', 'text_conditioner.onnx'], ['inaya-v2/flow_main_weight_int8.onnx', 'flow_main_weight_int8.onnx'],
          ['inaya-v2/flow_one_step.onnx', 'flow_one_step.onnx'], ['inaya-v2/mimi_decoder.onnx', 'mimi_decoder.onnx']],
      },
    },
  },
  {
    id: 'supertonic',
    name: 'Supertonic 3',
    description: 'Fast flow-matching TTS without a phonemizer; four voices (F1, F2, M1, M2). English and Hindi in this build; 44.1 kHz.',
    languages: ['en', 'hi'],
    voices: ['F1', 'F2', 'M1', 'M2'].map((id) => ({ id, name: id, languages: ['en', 'hi'] })),
    sampleRate: 44100,
    license: {
      name: 'OpenRAIL-M', url: 'https://huggingface.co/Supertone/supertonic-3',
      attribution: 'Supertonic 3 by Supertone Inc. (Supertone/supertonic-3), BigScience Open RAIL-M licence with its use-based restrictions. ' +
        'Driver ported from supertone-inc/supertonic (MIT).',
    },
    adapter: 'engine/adapters/supertonic.js',
    tiers: {
      stock: {
        requires: {},
        runtime: ORT,
        files: [...['tts.json', 'unicode_indexer.json', 'duration_predictor.onnx', 'text_encoder.onnx', 'vector_estimator.onnx', 'vocoder.onnx'].map((f) => ['supertonic/onnx/' + f, f]),
          ...['F1', 'F2', 'M1', 'M2'].map((v) => ['supertonic/voice_styles/' + v + '.json', 'voice_styles/' + v + '.json'])],
      },
    },
  },
  {
    id: 'kokoro',
    name: 'Kokoro 82M',
    description: 'Kokoro-82M v1.0 (8-bit quantized) with the espeak-ng phonemizer; Hindi and US-English voices, Hinglish by script runs; 24 kHz.',
    languages: ['hi', 'en'],
    voices: [
      { id: 'hf_alpha', name: 'Alpha (hi, female)', languages: ['hi', 'en'] }, { id: 'hf_beta', name: 'Beta (hi, female)', languages: ['hi', 'en'] },
      { id: 'hm_omega', name: 'Omega (hi, male)', languages: ['hi', 'en'] }, { id: 'hm_psi', name: 'Psi (hi, male)', languages: ['hi', 'en'] },
      { id: 'af_heart', name: 'Heart (en-US, female)', languages: ['en'] }, { id: 'af_bella', name: 'Bella (en-US, female)', languages: ['en'] },
    ],
    sampleRate: 24000,
    license: {
      name: 'Apache-2.0', url: 'https://www.apache.org/licenses/LICENSE-2.0',
      attribution: 'Kokoro-82M by hexgrad, ONNX export onnx-community/Kokoro-82M-v1.0-ONNX (Apache-2.0). ' +
        'Phonemizer: eSpeak NG (GPL-3.0) via @echogarden/espeak-ng-emscripten, served unmodified from /vendor/espeak/ with its licence.',
    },
    adapter: 'engine/adapters/kokoro.js',
    tiers: {
      stock: {
        requires: {},
        runtime: [...ORT, 'vendor/espeak/espeak-ng.js', 'vendor/espeak/espeak-ng.data'],
        files: [['kokoro/onnx/model_quantized.onnx', 'model_quantized.onnx'], ['kokoro/tokenizer.json', 'tokenizer.json'],
          ...['hf_alpha', 'hf_beta', 'hm_omega', 'hm_psi', 'af_heart', 'af_bella'].map((v) => ['kokoro/voices/' + v + '.bin', 'voices/' + v + '.bin'])],
      },
    },
  },
];
