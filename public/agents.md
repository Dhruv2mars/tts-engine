# tts-engine: agent guide

> Text-to-speech that runs entirely in the browser tab: models download once into local storage, inference runs on WebGPU or WASM threads, no server sees the text. Built for AI agents; humans can use the same page.

## How to call it

Open the site root (`/`) in a Chromium browser, then use any one of these. All four run the same handlers and return the same JSON.

1. **WebMCP** (browser exposes `document.modelContext`; Chrome 149+ origin trial or `chrome://flags/#enable-webmcp-testing` / `--enable-features=WebMCP`): the page registers the tools below on load.
2. **JavaScript**: `await window.ttsEngineTools.call(name, args)` returns the tool result. `window.ttsEngineTools.ready` resolves when the engine is up; `window.ttsEngine` is the raw host (`src/contract.d.ts`).
3. **URL mode**: `/?tool=<name>&<arg>=<value>...` runs one tool on load. Wait for `document.documentElement.dataset.toolState` to be `done` or `error`, then read the JSON in `<script type="application/json" id="tool-result">`. Integer args are parsed from the query string.
4. **Clicking**: `#model`, `#voice`, `#format` (selects), `#text`, `#speak`; wait for `#status[data-state="done"]` (or `error`, reason in `data-detail`); read `#result` attributes `data-sha256`, `data-bytes`, `data-duration-ms`, `data-filename`; click `#download` to save the file.

Every result has `ok`. On failure it is `{"ok": false, "error": {"code", "message", "hint"?, "valid"?}}`; `valid` lists accepted values (model ids, voice ids, enum values). Codes: `invalid_input`, `unknown_tool`, `unknown_model`, `unknown_voice`, `no_supported_tier`, `aborted`, `host_error`.

## Tools

### list_models

List the text-to-speech models this page can run in the browser, with voices, languages, download size, licence, and whether each is installed (cached locally) and loaded (in memory). Call this to choose a model and voice id for speak. Never downloads anything.

Input schema:

```json
{
  "type": "object",
  "properties": {},
  "additionalProperties": false
}
```

Example (JavaScript):

```js
await window.ttsEngineTools.call("list_models", {})
```

Same call in URL mode: `/?tool=list_models`

Result (values illustrative; the full output schema is registered with WebMCP and in `ttsEngineTools.list()`):

```json
{
  "ok": true,
  "models": [
    {
      "id": "indus-pocket",
      "name": "Indus Pocket TTS",
      "languages": [
        "hi",
        "en"
      ],
      "voices": [
        {
          "id": "inaya",
          "name": "Inaya",
          "languages": [
            "hi",
            "en"
          ]
        }
      ],
      "defaultVoice": "inaya",
      "sampleRate": 24000,
      "license": {
        "name": "CC BY 4.0",
        "url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "..."
      },
      "tiers": [
        "gpu",
        "wasm"
      ],
      "activeTier": "gpu",
      "downloadBytes": 123456789,
      "installed": false,
      "loaded": false
    }
  ]
}
```

### install_model

Download a model's files for this browser's tier into local storage and verify them. Idempotent and resumable. Optional: speak installs on demand; call this only to pre-fetch. First install downloads 100-200 MB.

Input schema:

```json
{
  "type": "object",
  "properties": {
    "model": {
      "type": "string",
      "minLength": 1,
      "description": "Model id from list_models, e.g. \"indus-pocket\"."
    }
  },
  "required": [
    "model"
  ],
  "additionalProperties": false
}
```

Example (JavaScript):

```js
await window.ttsEngineTools.call("install_model", {"model":"indus-pocket"})
```

Same call in URL mode: `/?tool=install_model&model=indus-pocket`

Result (values illustrative; the full output schema is registered with WebMCP and in `ttsEngineTools.list()`):

```json
{
  "ok": true,
  "model": "indus-pocket",
  "tier": "gpu",
  "downloadBytes": 123456789,
  "storageBytes": 123456789,
  "alreadyInstalled": false,
  "ms": 8123,
  "progress": [
    {
      "phase": "download",
      "loadedBytes": 0,
      "totalBytes": 123456789,
      "atMs": 3
    },
    {
      "phase": "done",
      "loadedBytes": 123456789,
      "totalBytes": 123456789,
      "atMs": 8120
    }
  ]
}
```

### speak

Synthesize speech from text entirely in this browser and return the encoded audio. One call is enough: the model is downloaded (first use only, 100-200 MB, then cached) and loaded on demand. Long text is fine (chunked internally). Delivery: "inline" puts base64 audio in the result (default when the audio is under 1 MB); "download" saves a file named <model>-<voice>-<sha256[0:12]>.<ext> to the browser's download folder and returns the filename (default for larger audio); "url" returns a blob: URL usable inside this page only. Always returns sha256 of the audio bytes so a saved file can be verified. Same text + seed + voice + format on the same tier gives byte-identical audio.

Input schema:

```json
{
  "type": "object",
  "properties": {
    "model": {
      "type": "string",
      "minLength": 1,
      "description": "Model id from list_models, e.g. \"indus-pocket\"."
    },
    "text": {
      "type": "string",
      "minLength": 1,
      "maxLength": 20000,
      "description": "Text to speak, in a language the model lists. Up to 20000 characters."
    },
    "voice": {
      "type": "string",
      "description": "Voice id from list_models for this model. Default: the model's first voice."
    },
    "format": {
      "type": "string",
      "enum": [
        "wav",
        "opus",
        "pcm"
      ],
      "default": "wav",
      "description": "wav = 16-bit PCM WAV; opus = Ogg Opus (much smaller); pcm = raw samples, no header."
    },
    "seed": {
      "type": "integer",
      "minimum": 0,
      "maximum": 4294967295,
      "description": "Fixes sampling noise for reproducible output."
    },
    "delivery": {
      "type": "string",
      "enum": [
        "inline",
        "download",
        "url"
      ],
      "description": "How to return the audio. Default: inline if the audio is under 1 MB, else download."
    }
  },
  "required": [
    "model",
    "text"
  ],
  "additionalProperties": false
}
```

Example (JavaScript):

```js
await window.ttsEngineTools.call("speak", {"model":"indus-pocket","text":"Namaste! Your order has shipped.","voice":"inaya","format":"opus","seed":7,"delivery":"download"})
```

Same call in URL mode: `/?tool=speak&model=indus-pocket&text=Namaste%21+Your+order+has+shipped.&voice=inaya&format=opus&seed=7&delivery=download`

Result (values illustrative; the full output schema is registered with WebMCP and in `ttsEngineTools.list()`):

```json
{
  "ok": true,
  "model": "indus-pocket",
  "voice": "inaya",
  "format": "opus",
  "mimeType": "audio/ogg; codecs=opus",
  "delivery": "download",
  "filename": "indus-pocket-inaya-3f2a9c01b7de.opus",
  "sha256": "3f2a9c01b7de...",
  "bytes": 18342,
  "durationMs": 2480,
  "sampleRate": 24000,
  "tier": "gpu",
  "timings": {
    "totalMs": 610,
    "firstAudioMs": 240,
    "loadMs": 0,
    "callMs": 640
  }
}
```

### get_resources

Report what the engine is costing the machine now: WebGPU and thread support, GPU bytes, WASM heap bytes, local storage per model, which models are loaded and on which tier, and whether a generation is running.

Input schema:

```json
{
  "type": "object",
  "properties": {},
  "additionalProperties": false
}
```

Example (JavaScript):

```js
await window.ttsEngineTools.call("get_resources", {})
```

Same call in URL mode: `/?tool=get_resources`

Result (values illustrative; the full output schema is registered with WebMCP and in `ttsEngineTools.list()`):

```json
{
  "ok": true,
  "resources": {
    "backend": {
      "webgpu": true,
      "adapter": "apple m1",
      "crossOriginIsolated": true,
      "threads": 4
    },
    "memory": {
      "gpuBytes": 412000000,
      "wasmHeapBytes": 67108864,
      "jsHeapBytes": 21000000,
      "agentBytes": null
    },
    "storage": {
      "usedBytes": 123456789,
      "quotaBytes": 60000000000,
      "perModel": {
        "indus-pocket": 123456789
      }
    },
    "loaded": [
      {
        "model": "indus-pocket",
        "tier": "gpu",
        "gpuBytes": 412000000,
        "wasmHeapBytes": 0,
        "idleMs": 1200
      }
    ],
    "busy": false
  }
}
```

### unload_model

Free all memory held for a model (GPU buffers, WASM heaps, workers). Files stay installed, so the next speak reloads it without downloading. Omit model to unload everything.

Input schema:

```json
{
  "type": "object",
  "properties": {
    "model": {
      "type": "string",
      "minLength": 1,
      "description": "Model id to unload. Omit to unload all models."
    }
  },
  "additionalProperties": false
}
```

Example (JavaScript):

```js
await window.ttsEngineTools.call("unload_model", {"model":"indus-pocket"})
```

Same call in URL mode: `/?tool=unload_model&model=indus-pocket`

Result (values illustrative; the full output schema is registered with WebMCP and in `ttsEngineTools.list()`):

```json
{
  "ok": true,
  "unloaded": [
    "indus-pocket"
  ],
  "freed": {
    "gpuBytes": 412000000,
    "wasmHeapBytes": 0
  },
  "resources": {
    "...": "as get_resources"
  }
}
```

### uninstall_model

Unload a model and delete its downloaded files from local storage. The next speak with it downloads 100-200 MB again.

Input schema:

```json
{
  "type": "object",
  "properties": {
    "model": {
      "type": "string",
      "minLength": 1,
      "description": "Model id from list_models, e.g. \"indus-pocket\"."
    }
  },
  "required": [
    "model"
  ],
  "additionalProperties": false
}
```

Example (JavaScript):

```js
await window.ttsEngineTools.call("uninstall_model", {"model":"indus-pocket"})
```

Same call in URL mode: `/?tool=uninstall_model&model=indus-pocket`

Result (values illustrative; the full output schema is registered with WebMCP and in `ttsEngineTools.list()`):

```json
{
  "ok": true,
  "model": "indus-pocket",
  "freedStorageBytes": 123456789,
  "storageUsedBytes": 0
}
```

## Limits

- First use of a model downloads it (about 100-200 MB) and caches it in the origin's storage; later calls in the same browser profile start from the cache. A fresh profile pays the download again.
- Tier: `gpu` needs WebGPU; without a GPU the slower CPU tier (`wasm` on WASM threads, or `stock` onnxruntime-web) is used. Check `activeTier` in list_models and `tier` in the speak result. A model with `activeTier: null` cannot run in this browser.
- One generation at a time; concurrent speak calls queue.
- Text up to 20000 characters per call; longer input is chunked internally.
- Inline audio (base64) is the default only below 1000000 encoded bytes; above that the default is `download`. Pass `format: "opus"` for about 10x smaller files.
- `delivery: "download"` saves into the browser's download directory. Browsers may ask the user to allow a site's second automatic download; headless automation (Playwright/CDP `Browser.setDownloadBehavior`) is not affected.
- `delivery: "url"` returns a `blob:` URL that only this page can fetch, until it is closed.

## Verify a downloaded file

The speak result's `sha256` is the SHA-256 of the exact audio bytes, and the filename embeds its first 12 hex digits:

```sh
shasum -a 256 indus-pocket-inaya-3f2a9c01b7de.opus   # macOS
sha256sum indus-pocket-inaya-3f2a9c01b7de.opus      # Linux
# the printed hash must equal the result's sha256
```

For inline audio, base64-decode `base64` and hash the bytes the same way. `bytes` is the byte length.

## Licences

Each model's licence and required attribution are in `list_models` (`license.name`, `license.url`, `license.attribution`). Generated audio is subject to the model's licence.
