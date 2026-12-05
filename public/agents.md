# tts-engine

> Text-to-speech that runs entirely in the browser tab. Name any model by its Hugging Face repo id; the browser downloads it from Hugging Face once, caches it, and runs it on WebGPU or WASM. No server sees the text or the audio. Built for AI agents; people use the same page.

## From a shell or an MCP client (no browser access needed)

Coding agents with a shell (Claude Code, Codex and the like) but no WebMCP browser: use the bridge CLI. It starts a local headless Chromium-family browser (Helium, Chrome, Chromium, Edge or Brave), opens this site in it and calls the same tools, so the model still runs on your machine (WebGPU, else WASM). It writes the audio to a file and prints JSON. One file, no dependencies; needs Bun or Node 22+.

```sh
curl -fsSL https://tts-engine.d2m.workers.dev/cli.mjs -o tts-engine.mjs
bun tts-engine.mjs speak --model onnx-community/Kokoro-82M-v1.0-ONNX --text "Your order has shipped." --voice af_heart --seed 7 -o order.wav
echo "Text from stdin." | bun tts-engine.mjs speak --model onnx-community/Kokoro-82M-v1.0-ONNX -o out.wav
# node tts-engine.mjs ... works too; or without keeping a file:
npx -y https://tts-engine.d2m.workers.dev/cli.tgz speak ...
bunx --package https://tts-engine.d2m.workers.dev/cli.tgz tts-engine speak ...
```

speak prints `{"ok": true, "path", "sha256", "bytes", "durationMs", "sampleRate", "tier", "model", "voice", "format", "timings", "bridge"}` and exits 0; a tool error prints the same `{"ok": false, "error"}` as the tools below and exits 1. Flags map to the speak arguments (`--voice`, `--seed`, `--format wav|opus|pcm`, `--language`, `--accept-license` for a model whose licence restricts use, see `license_required` below); `-o` takes a file, a directory, or `-` for stdout. Other commands: `list`, `resolve <repo>`, `install <repo>`, `resources`, `tools` (the tool schemas), `call <tool> '<json>'`, `status`, `stop`. Options: `--browser <path>` (or TTS_ENGINE_BROWSER), `--url <site>`, `--no-gpu`, `--no-daemon`, `--idle <minutes>`, `--home <cache dir>`, `--timeout <seconds>`. Ctrl-C or `--timeout` cancels the call in the page as well; a cancelled download keeps what it fetched, and the next call resumes it.

Models stay cached in a browser profile under `~/.cache/tts-engine` (`%LOCALAPPDATA%\tts-engine` on Windows). The browser keeps running in the background and exits after 5 idle minutes, so repeated calls skip its start (a warm call costs the generation plus about 50 ms from the CLI, 15 ms over MCP); `--no-daemon` closes it after each call. This is the way to make many calls: one warm page, instead of a new page per call as in URL mode (which peaks at about 2x memory back to back).

**MCP server (stdio):** `tts-engine mcp` serves the tools below, read from the page at startup. `speak` takes `output` (file or directory) instead of `delivery`, writes the file, and returns its path, an audio content block when the file is 1 MB or less, and a `resource_link`. `notifications/cancelled` cancels a call in the page (a download keeps what it fetched).

```sh
# Claude Code
claude mcp add tts-engine -- npx -y https://tts-engine.d2m.workers.dev/cli.tgz mcp
# Codex
codex mcp add tts-engine -- npx -y https://tts-engine.d2m.workers.dev/cli.tgz mcp
```

Or in a config file (Claude Code `.mcp.json`, Codex `~/.codex/config.toml`):

```json
{
  "mcpServers": {
    "tts-engine": {
      "command": "npx",
      "args": [
        "-y",
        "https://tts-engine.d2m.workers.dev/cli.tgz",
        "mcp"
      ]
    }
  }
}
```

```toml
[mcp_servers.tts-engine]
command = "npx"
args = ["-y", "https://tts-engine.d2m.workers.dev/cli.tgz", "mcp"]
startup_timeout_sec = 60
```

## How to call it

Open the site root in a Chromium browser. Every interface below runs the same handlers and returns the same JSON for the same call.

1. **WebMCP** (when the browser has `document.modelContext`: Chrome 149+ with the WebMCP origin trial, `chrome://flags/#enable-webmcp-testing`, or the `--enable-features=WebMCP` switch): the page registers the tools below on load as `list_models`, `resolve_model`, `install_model`, `load_model`, `speak`, `get_resources`, `unload_model`, `uninstall_model`.
2. **JavaScript** (always available): open `/?ui=0` (the page without its interface, lighter) or `/`, then `await window.ttsEngineTools.call(name, args)` returns the tool result. `await window.ttsEngineTools.ready` waits for the engine; `window.ttsEngineTools.list()` returns the tool definitions with input and output JSON Schemas; `window.ttsEngine` is the raw engine host.
3. **URL mode** (no JavaScript access needed, fastest for a single call): open `/?tool=<name>&<arg>=<value>…`. The page runs that one tool without loading the interface, sets `document.documentElement.dataset.toolState` to `running`, then `done` or `error`, and writes the JSON result into `<script type="application/json" id="tool-result">`. Number and boolean (`true`/`false`) arguments are parsed from the query string. With `delivery=download` the audio file lands in the browser's download folder.
4. **UI SDK agent bridge** (operates the visible interface semantically): `window.uiAgent` has `snapshot()`, `act({ steps })` and `query({ text, within })`, and the same three are registered over WebMCP as `snapshot`, `act`, `query` when the browser supports it. See "Operating the interface" below.

Fallback order for an agent: WebMCP tools if listed, else `window.ttsEngineTools.call` if you can run page JavaScript, else URL mode.

**Many calls:** an agent that makes more than a few calls should keep one page and call it repeatedly: the shell/MCP bridge (it holds one `/?ui=0` page in a background browser), or `window.ttsEngineTools.call` on one `/?ui=0` tab. Not URL mode: every URL-mode call is a new page that loads the model again, and back-to-back calls peak at about 2x the memory of one call, because the next page loads its copy while the previous page is still being torn down (measured in docs/footprint.md of the source).

Every result has `ok`. On failure: `{"ok": false, "error": {"code", "message", "hint"?, "valid"?}}`. `valid` lists accepted values (runnable model ids, voice ids, enum values). Codes: `invalid_input`, `unknown_tool`, `unknown_model` (repo not found), `unsupported_model` (repo exists but this app cannot run it; message says why), `unknown_voice`, `no_supported_tier`, `license_required` (the licence restricts use: read it, then pass `accept_license: true`), `aborted` (cancelled), `host_error`.

**Cancelling.** `window.ttsEngineTools.call(name, args, { signal })` takes an `AbortSignal`, and WebMCP tools honour the signal the browser passes to `execute`: aborting stops the generation, and the download if this call started it, and the call returns `aborted`. The MCP server (`tts-engine mcp`) does the same on `notifications/cancelled`, and the CLI on Ctrl-C or `--timeout`. A URL-mode call cannot be cancelled except by closing its page. Nothing is lost: downloaded and partly downloaded files stay in local storage, and the next `install_model`, `load_model` or `speak` of that model resumes the download.

**Licences with use restrictions.** Some models (e.g. Supertonic 3, OpenRAIL-M) may only be used under the restrictions their licence lists. Their first download (`install_model`, `load_model` or `speak`) needs `accept_license: true` (CLI: `--accept-license`); without it the call fails with `license_required`, whose message summarises the restrictions and links the licence. `resolve_model` and `list_models` show such a model with `licenseAcceptance: "required"` (or `"accepted"`). The acceptance is remembered in this browser profile and shared with the page's own "Accept licence and continue" button. Accept only if you, and the person you act for, agree to the licence.

## Tools

### list_models

List the featured text-to-speech models and every model installed in this browser, with voices, languages, licence, download size, the tier this browser will use, and whether each is installed (cached) and loaded (in memory). Never downloads model files. Any other Hugging Face repo can be tried with resolve_model.

Input schema:

```json
{
  "type": "object",
  "properties": {},
  "additionalProperties": false
}
```

Example:

```js
await window.ttsEngineTools.call("list_models", {})
```

Same call in URL mode: `/?tool=list_models`

Result (values illustrative):

```json
{
  "ok": true,
  "models": [
    {
      "id": "onnx-community/Kokoro-82M-v1.0-ONNX",
      "name": "Kokoro 82M",
      "description": "82M-parameter English TTS.",
      "source": {
        "repo": "onnx-community/Kokoro-82M-v1.0-ONNX",
        "revision": "main",
        "url": "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX"
      },
      "support": "recipe",
      "runnable": true,
      "languages": [
        "en"
      ],
      "voices": [
        {
          "id": "af_heart",
          "name": "Heart",
          "languages": [
            "en"
          ]
        }
      ],
      "defaultVoice": "af_heart",
      "sampleRate": 24000,
      "license": {
        "name": "Apache-2.0",
        "url": "https://www.apache.org/licenses/LICENSE-2.0",
        "attribution": "Kokoro by hexgrad."
      },
      "tiers": [
        "gpu",
        "stock"
      ],
      "activeTier": "gpu",
      "downloadBytes": 92000000,
      "installed": false,
      "loaded": false
    }
  ]
}
```

Output schema:

```json
{
  "type": "object",
  "description": "ok true: models are present. ok false: only error is present.",
  "properties": {
    "ok": {
      "type": "boolean"
    },
    "models": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "id": {
            "type": "string",
            "description": "Canonical repo id; pass it back as model."
          },
          "name": {
            "type": "string"
          },
          "description": {
            "type": "string"
          },
          "source": {
            "type": "object",
            "properties": {
              "repo": {
                "type": "string"
              },
              "revision": {
                "type": "string"
              },
              "url": {
                "type": "string"
              }
            }
          },
          "support": {
            "type": "string",
            "enum": [
              "recipe",
              "generic",
              "unsupported"
            ],
            "description": "recipe: curated, may use accelerated tiers. generic: stock ONNX loader. unsupported: cannot run."
          },
          "runnable": {
            "type": "boolean",
            "description": "true when speak will work in this browser."
          },
          "unsupportedReason": {
            "type": "string",
            "description": "Why it cannot run (only when support is unsupported)."
          },
          "languages": {
            "type": "array",
            "items": {
              "type": "string"
            },
            "description": "BCP 47 codes."
          },
          "voices": {
            "type": "array",
            "items": {
              "type": "object",
              "properties": {
                "id": {
                  "type": "string"
                },
                "name": {
                  "type": "string"
                },
                "languages": {
                  "type": "array",
                  "items": {
                    "type": "string"
                  }
                }
              }
            }
          },
          "defaultVoice": {
            "type": [
              "string",
              "null"
            ]
          },
          "sampleRate": {
            "type": "integer"
          },
          "license": {
            "type": "object",
            "properties": {
              "name": {
                "type": "string"
              },
              "url": {
                "type": "string"
              },
              "attribution": {
                "type": "string"
              }
            }
          },
          "tiers": {
            "type": "array",
            "items": {
              "type": "string",
              "enum": [
                "gpu",
                "wasm",
                "stock"
              ]
            }
          },
          "activeTier": {
            "type": [
              "string",
              "null"
            ],
            "description": "Tier this browser will use; null when none works here."
          },
          "downloadBytes": {
            "type": "integer",
            "description": "Bytes the first use downloads from Hugging Face (cached after)."
          },
          "installed": {
            "type": "boolean"
          },
          "loaded": {
            "type": "boolean"
          },
          "tierNote": {
            "type": "string",
            "description": "Why activeTier is not the best tier this session (e.g. a pack was unreachable and it fell back)."
          },
          "resolvedFrom": {
            "type": "string",
            "description": "The ref you passed, when it named another repo this app maps to id (e.g. a PyTorch-only original to its ONNX export)."
          },
          "aliasNote": {
            "type": "string",
            "description": "Why resolvedFrom maps to id."
          },
          "licenseAcceptance": {
            "type": "string",
            "enum": [
              "required",
              "accepted"
            ],
            "description": "Present when the licence restricts use (e.g. OpenRAIL-M): required means the first download needs accept_license: true; accepted means this browser has accepted it."
          }
        }
      }
    },
    "error": {
      "type": "object",
      "description": "Present only when ok is false.",
      "properties": {
        "code": {
          "type": "string",
          "description": "invalid_input | unknown_tool | unknown_model | unsupported_model | unknown_voice | no_supported_tier | license_required | aborted | host_error"
        },
        "message": {
          "type": "string",
          "description": "What went wrong, in one sentence."
        },
        "hint": {
          "type": "string",
          "description": "What to change before retrying."
        },
        "valid": {
          "type": "array",
          "description": "Accepted values, e.g. runnable model ids or voice ids."
        }
      },
      "required": [
        "code",
        "message"
      ]
    }
  },
  "required": [
    "ok"
  ]
}
```

### resolve_model

Look up any Hugging Face repo (metadata only, no weights): whether this app can run it and on which tier, its voices, licence and download size. A repo it cannot run returns runnable false with unsupportedReason. A repo that does not exist returns error unknown_model.

Input schema:

```json
{
  "type": "object",
  "properties": {
    "model": {
      "type": "string",
      "minLength": 1,
      "description": "Hugging Face repo id \"owner/name\" (optionally \"owner/name@revision\") or a https://huggingface.co/owner/name URL. list_models gives featured ids, e.g. \"onnx-community/Kokoro-82M-v1.0-ONNX\"."
    }
  },
  "required": [
    "model"
  ],
  "additionalProperties": false
}
```

Example:

```js
await window.ttsEngineTools.call("resolve_model", {"model":"https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX"})
```

Same call in URL mode: `/?tool=resolve_model&model=https%3A%2F%2Fhuggingface.co%2Fonnx-community%2FKokoro-82M-v1.0-ONNX`

Result (values illustrative):

```json
{
  "ok": true,
  "model": {
    "id": "onnx-community/Kokoro-82M-v1.0-ONNX",
    "name": "Kokoro 82M",
    "description": "82M-parameter English TTS.",
    "source": {
      "repo": "onnx-community/Kokoro-82M-v1.0-ONNX",
      "revision": "main",
      "url": "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX"
    },
    "support": "recipe",
    "runnable": true,
    "languages": [
      "en"
    ],
    "voices": [
      {
        "id": "af_heart",
        "name": "Heart",
        "languages": [
          "en"
        ]
      }
    ],
    "defaultVoice": "af_heart",
    "sampleRate": 24000,
    "license": {
      "name": "Apache-2.0",
      "url": "https://www.apache.org/licenses/LICENSE-2.0",
      "attribution": "Kokoro by hexgrad."
    },
    "tiers": [
      "gpu",
      "stock"
    ],
    "activeTier": "gpu",
    "downloadBytes": 92000000,
    "installed": false,
    "loaded": false
  }
}
```

Output schema:

```json
{
  "type": "object",
  "description": "ok true: model are present. ok false: only error is present.",
  "properties": {
    "ok": {
      "type": "boolean"
    },
    "model": {
      "type": "object",
      "properties": {
        "id": {
          "type": "string",
          "description": "Canonical repo id; pass it back as model."
        },
        "name": {
          "type": "string"
        },
        "description": {
          "type": "string"
        },
        "source": {
          "type": "object",
          "properties": {
            "repo": {
              "type": "string"
            },
            "revision": {
              "type": "string"
            },
            "url": {
              "type": "string"
            }
          }
        },
        "support": {
          "type": "string",
          "enum": [
            "recipe",
            "generic",
            "unsupported"
          ],
          "description": "recipe: curated, may use accelerated tiers. generic: stock ONNX loader. unsupported: cannot run."
        },
        "runnable": {
          "type": "boolean",
          "description": "true when speak will work in this browser."
        },
        "unsupportedReason": {
          "type": "string",
          "description": "Why it cannot run (only when support is unsupported)."
        },
        "languages": {
          "type": "array",
          "items": {
            "type": "string"
          },
          "description": "BCP 47 codes."
        },
        "voices": {
          "type": "array",
          "items": {
            "type": "object",
            "properties": {
              "id": {
                "type": "string"
              },
              "name": {
                "type": "string"
              },
              "languages": {
                "type": "array",
                "items": {
                  "type": "string"
                }
              }
            }
          }
        },
        "defaultVoice": {
          "type": [
            "string",
            "null"
          ]
        },
        "sampleRate": {
          "type": "integer"
        },
        "license": {
          "type": "object",
          "properties": {
            "name": {
              "type": "string"
            },
            "url": {
              "type": "string"
            },
            "attribution": {
              "type": "string"
            }
          }
        },
        "tiers": {
          "type": "array",
          "items": {
            "type": "string",
            "enum": [
              "gpu",
              "wasm",
              "stock"
            ]
          }
        },
        "activeTier": {
          "type": [
            "string",
            "null"
          ],
          "description": "Tier this browser will use; null when none works here."
        },
        "downloadBytes": {
          "type": "integer",
          "description": "Bytes the first use downloads from Hugging Face (cached after)."
        },
        "installed": {
          "type": "boolean"
        },
        "loaded": {
          "type": "boolean"
        },
        "tierNote": {
          "type": "string",
          "description": "Why activeTier is not the best tier this session (e.g. a pack was unreachable and it fell back)."
        },
        "resolvedFrom": {
          "type": "string",
          "description": "The ref you passed, when it named another repo this app maps to id (e.g. a PyTorch-only original to its ONNX export)."
        },
        "aliasNote": {
          "type": "string",
          "description": "Why resolvedFrom maps to id."
        },
        "licenseAcceptance": {
          "type": "string",
          "enum": [
            "required",
            "accepted"
          ],
          "description": "Present when the licence restricts use (e.g. OpenRAIL-M): required means the first download needs accept_license: true; accepted means this browser has accepted it."
        }
      }
    },
    "error": {
      "type": "object",
      "description": "Present only when ok is false.",
      "properties": {
        "code": {
          "type": "string",
          "description": "invalid_input | unknown_tool | unknown_model | unsupported_model | unknown_voice | no_supported_tier | license_required | aborted | host_error"
        },
        "message": {
          "type": "string",
          "description": "What went wrong, in one sentence."
        },
        "hint": {
          "type": "string",
          "description": "What to change before retrying."
        },
        "valid": {
          "type": "array",
          "description": "Accepted values, e.g. runnable model ids or voice ids."
        }
      },
      "required": [
        "code",
        "message"
      ]
    }
  },
  "required": [
    "ok"
  ]
}
```

### install_model

Download a model's files for this browser's tier from Hugging Face into local storage and verify them. Idempotent and resumable: a cancelled or interrupted download keeps what it fetched and the next call continues from there. Optional: speak installs on demand; call this to pre-fetch. A model whose licence restricts use (licenseAcceptance "required") needs accept_license: true the first time.

Input schema:

```json
{
  "type": "object",
  "properties": {
    "model": {
      "type": "string",
      "minLength": 1,
      "description": "Hugging Face repo id \"owner/name\" (optionally \"owner/name@revision\") or a https://huggingface.co/owner/name URL. list_models gives featured ids, e.g. \"onnx-community/Kokoro-82M-v1.0-ONNX\"."
    },
    "accept_license": {
      "type": "boolean",
      "description": "Accept the model's licence. Needed only for licences with use-based restrictions (e.g. Supertonic 3, OpenRAIL-M; resolve_model shows licenseAcceptance \"required\"), before the first download; without it such a call fails with license_required, whose message summarises the restrictions and links the licence. Remembered in this browser."
    }
  },
  "required": [
    "model"
  ],
  "additionalProperties": false
}
```

Example:

```js
await window.ttsEngineTools.call("install_model", {"model":"onnx-community/Kokoro-82M-v1.0-ONNX"})
```

Same call in URL mode: `/?tool=install_model&model=onnx-community%2FKokoro-82M-v1.0-ONNX`

Result (values illustrative):

```json
{
  "ok": true,
  "model": "onnx-community/Kokoro-82M-v1.0-ONNX",
  "tier": "gpu",
  "downloadBytes": 92000000,
  "storageBytes": 92000000,
  "alreadyInstalled": false,
  "ms": 8123
}
```

Output schema:

```json
{
  "type": "object",
  "description": "ok true: model, tier, downloadBytes, alreadyInstalled, ms are present. ok false: only error is present.",
  "properties": {
    "ok": {
      "type": "boolean"
    },
    "model": {
      "type": "string"
    },
    "tier": {
      "type": "string"
    },
    "downloadBytes": {
      "type": "integer"
    },
    "storageBytes": {
      "type": [
        "integer",
        "null"
      ],
      "description": "Bytes the model occupies in local storage now."
    },
    "alreadyInstalled": {
      "type": "boolean"
    },
    "ms": {
      "type": "number"
    },
    "error": {
      "type": "object",
      "description": "Present only when ok is false.",
      "properties": {
        "code": {
          "type": "string",
          "description": "invalid_input | unknown_tool | unknown_model | unsupported_model | unknown_voice | no_supported_tier | license_required | aborted | host_error"
        },
        "message": {
          "type": "string",
          "description": "What went wrong, in one sentence."
        },
        "hint": {
          "type": "string",
          "description": "What to change before retrying."
        },
        "valid": {
          "type": "array",
          "description": "Accepted values, e.g. runnable model ids or voice ids."
        }
      },
      "required": [
        "code",
        "message"
      ]
    }
  },
  "required": [
    "ok"
  ]
}
```

### load_model

Bring a model into memory ahead of speak (installs it first if needed) and set how long it stays there after its last request. Optional: speak loads on demand. By default a model is released 5000 ms after its last request so an idle page costs almost nothing; the next speak reloads it from local storage (no download) and reports the reload time.

Input schema:

```json
{
  "type": "object",
  "properties": {
    "model": {
      "type": "string",
      "minLength": 1,
      "description": "Hugging Face repo id \"owner/name\" (optionally \"owner/name@revision\") or a https://huggingface.co/owner/name URL. list_models gives featured ids, e.g. \"onnx-community/Kokoro-82M-v1.0-ONNX\"."
    },
    "releaseAfterMs": {
      "type": "integer",
      "minimum": 0,
      "maximum": 86400000,
      "description": "Free the model this many ms after its last request (worker, GPU and WASM memory); the next call reloads it from local storage without downloading and reports timings.reload true and the reload time in timings.loadMs. Default 5000. 0 keeps it loaded until unload_model. Applies to this model from this call on."
    },
    "accept_license": {
      "type": "boolean",
      "description": "Accept the model's licence. Needed only for licences with use-based restrictions (e.g. Supertonic 3, OpenRAIL-M; resolve_model shows licenseAcceptance \"required\"), before the first download; without it such a call fails with license_required, whose message summarises the restrictions and links the licence. Remembered in this browser."
    }
  },
  "required": [
    "model"
  ],
  "additionalProperties": false
}
```

Example:

```js
await window.ttsEngineTools.call("load_model", {"model":"onnx-community/Kokoro-82M-v1.0-ONNX","releaseAfterMs":60000})
```

Same call in URL mode: `/?tool=load_model&model=onnx-community%2FKokoro-82M-v1.0-ONNX&releaseAfterMs=60000`

Result (values illustrative):

```json
{
  "ok": true,
  "model": "onnx-community/Kokoro-82M-v1.0-ONNX",
  "tier": "gpu",
  "loadMs": 140,
  "releaseAfterMs": 60000,
  "resources": {
    "…": "as get_resources"
  }
}
```

Output schema:

```json
{
  "type": "object",
  "description": "ok true: model, tier, loadMs, releaseAfterMs, resources are present. ok false: only error is present.",
  "properties": {
    "ok": {
      "type": "boolean"
    },
    "model": {
      "type": "string"
    },
    "tier": {
      "type": "string"
    },
    "loadMs": {
      "type": "number",
      "description": "Time to load (0 when it was already loaded)."
    },
    "releaseAfterMs": {
      "type": "number"
    },
    "resources": {
      "type": "object",
      "description": "Host resources(). Fields the browser cannot report are null.",
      "properties": {
        "backend": {
          "type": "object",
          "properties": {
            "webgpu": {
              "type": "boolean"
            },
            "adapter": {
              "type": [
                "string",
                "null"
              ]
            },
            "crossOriginIsolated": {
              "type": "boolean"
            },
            "threads": {
              "type": "integer"
            }
          }
        },
        "memory": {
          "type": "object",
          "properties": {
            "gpuBytes": {
              "type": "number"
            },
            "wasmHeapBytes": {
              "type": "number"
            },
            "jsHeapBytes": {
              "type": [
                "number",
                "null"
              ]
            },
            "agentBytes": {
              "type": [
                "number",
                "null"
              ]
            }
          }
        },
        "storage": {
          "type": "object",
          "properties": {
            "usedBytes": {
              "type": "number"
            },
            "quotaBytes": {
              "type": "number"
            },
            "perModel": {
              "type": "object"
            }
          }
        },
        "loaded": {
          "type": "array",
          "description": "Models loaded this session. state loaded: in memory. state released: freed after releaseAfterMs idle (0 bytes held); the next speak reloads it in about loadMs ms.",
          "items": {
            "type": "object",
            "properties": {
              "model": {
                "type": "string"
              },
              "tier": {
                "type": "string"
              },
              "state": {
                "type": "string",
                "enum": [
                  "loaded",
                  "released"
                ]
              },
              "gpuBytes": {
                "type": "number"
              },
              "wasmHeapBytes": {
                "type": "number"
              },
              "idleMs": {
                "type": "number"
              },
              "releaseAfterMs": {
                "type": "number"
              },
              "loadMs": {
                "type": "number"
              }
            }
          }
        },
        "busy": {
          "type": "boolean"
        }
      }
    },
    "error": {
      "type": "object",
      "description": "Present only when ok is false.",
      "properties": {
        "code": {
          "type": "string",
          "description": "invalid_input | unknown_tool | unknown_model | unsupported_model | unknown_voice | no_supported_tier | license_required | aborted | host_error"
        },
        "message": {
          "type": "string",
          "description": "What went wrong, in one sentence."
        },
        "hint": {
          "type": "string",
          "description": "What to change before retrying."
        },
        "valid": {
          "type": "array",
          "description": "Accepted values, e.g. runnable model ids or voice ids."
        }
      },
      "required": [
        "code",
        "message"
      ]
    }
  },
  "required": [
    "ok"
  ]
}
```

### speak

Synthesize speech from text in this browser and return the encoded audio. One call is enough: the model is downloaded from Hugging Face (first use only, then cached), installed and loaded on demand. delivery: "inline" returns base64 (default when the audio is under 1000000 bytes); "download" saves a file named <model-slug>-<voice>-<sha256[0:12]>.<ext> to the browser's download folder (default above that); "url" returns a blob: URL usable inside this page only. Always returns sha256 of the audio bytes, bytes, durationMs, sampleRate, tier and timings. Same text, voice, format and seed on the same tier give byte-identical audio.

Input schema:

```json
{
  "type": "object",
  "properties": {
    "model": {
      "type": "string",
      "minLength": 1,
      "description": "Hugging Face repo id \"owner/name\" (optionally \"owner/name@revision\") or a https://huggingface.co/owner/name URL. list_models gives featured ids, e.g. \"onnx-community/Kokoro-82M-v1.0-ONNX\"."
    },
    "text": {
      "type": "string",
      "minLength": 1,
      "maxLength": 20000,
      "description": "Text to speak, in a language the model lists. Up to 20000 characters; long text is chunked internally."
    },
    "voice": {
      "type": "string",
      "description": "Voice id from the model's voices. Default: its first voice."
    },
    "format": {
      "type": "string",
      "enum": [
        "wav",
        "opus",
        "pcm"
      ],
      "default": "wav",
      "description": "wav: 16-bit PCM WAV. opus: Ogg Opus, about 10x smaller. pcm: raw samples, no header."
    },
    "seed": {
      "type": "integer",
      "minimum": 0,
      "maximum": 4294967295,
      "description": "Fixes sampling noise so the output is reproducible."
    },
    "delivery": {
      "type": "string",
      "enum": [
        "inline",
        "download",
        "url"
      ],
      "description": "How to return the audio. Default: inline under 1000000 bytes, else download."
    },
    "language": {
      "type": "string",
      "description": "BCP 47 code of the text's language, one of the model's languages (\"en\" matches \"en-US\"). Multilingual models use it to pick the language; Kokoro (\"en-US\", \"hi\") puts all of the text through that phonemizer voice. Default: the model detects it (Kokoro: Devanagari runs as hi, Latin runs as en-US, so Hinglish works)."
    },
    "releaseAfterMs": {
      "type": "integer",
      "minimum": 0,
      "maximum": 86400000,
      "description": "Free the model this many ms after its last request (worker, GPU and WASM memory); the next call reloads it from local storage without downloading and reports timings.reload true and the reload time in timings.loadMs. Default 5000. 0 keeps it loaded until unload_model. Applies to this model from this call on."
    },
    "accept_license": {
      "type": "boolean",
      "description": "Accept the model's licence. Needed only for licences with use-based restrictions (e.g. Supertonic 3, OpenRAIL-M; resolve_model shows licenseAcceptance \"required\"), before the first download; without it such a call fails with license_required, whose message summarises the restrictions and links the licence. Remembered in this browser."
    }
  },
  "required": [
    "model",
    "text"
  ],
  "additionalProperties": false
}
```

Example:

```js
await window.ttsEngineTools.call("speak", {"model":"onnx-community/Kokoro-82M-v1.0-ONNX","text":"Your order has shipped.","voice":"af_heart","format":"opus","seed":7,"delivery":"download"})
```

Same call in URL mode: `/?tool=speak&model=onnx-community%2FKokoro-82M-v1.0-ONNX&text=Your+order+has+shipped.&voice=af_heart&format=opus&seed=7&delivery=download`

Result (values illustrative):

```json
{
  "ok": true,
  "model": "onnx-community/Kokoro-82M-v1.0-ONNX",
  "voice": "af_heart",
  "format": "opus",
  "mimeType": "audio/ogg; codecs=opus",
  "delivery": "download",
  "filename": "onnx-community-kokoro-82m-v1.0-onnx-af_heart-3f2a9c01b7de.opus",
  "sha256": "3f2a9c01b7de…",
  "bytes": 18342,
  "durationMs": 2480,
  "sampleRate": 24000,
  "tier": "gpu",
  "timings": {
    "totalMs": 610,
    "firstAudioMs": 240,
    "loadMs": 0,
    "reload": false,
    "callMs": 640
  }
}
```

Output schema:

```json
{
  "type": "object",
  "description": "ok true: model, voice, format, mimeType, delivery, filename, sha256, bytes, durationMs, sampleRate, tier, timings are present. ok false: only error is present.",
  "properties": {
    "ok": {
      "type": "boolean"
    },
    "model": {
      "type": "string"
    },
    "voice": {
      "type": "string"
    },
    "format": {
      "type": "string"
    },
    "mimeType": {
      "type": "string"
    },
    "delivery": {
      "type": "string",
      "enum": [
        "inline",
        "download",
        "url"
      ]
    },
    "filename": {
      "type": "string",
      "description": "The download name; the saved file has it when delivery is download."
    },
    "base64": {
      "type": "string",
      "description": "Audio bytes (delivery inline only)."
    },
    "url": {
      "type": "string",
      "description": "blob: URL valid while this page is open (delivery url only)."
    },
    "sha256": {
      "type": "string",
      "description": "Lowercase hex SHA-256 of the audio bytes."
    },
    "bytes": {
      "type": "integer"
    },
    "durationMs": {
      "type": "number"
    },
    "sampleRate": {
      "type": "integer"
    },
    "tier": {
      "type": "string",
      "enum": [
        "gpu",
        "wasm",
        "stock"
      ]
    },
    "timings": {
      "type": "object",
      "properties": {
        "totalMs": {
          "type": "number"
        },
        "firstAudioMs": {
          "type": "number"
        },
        "loadMs": {
          "type": "number",
          "description": "Time spent loading the model into memory (0 when it was loaded)."
        },
        "reload": {
          "type": "boolean",
          "description": "true when the model had been released after idle and this call reloaded it."
        },
        "callMs": {
          "type": "number",
          "description": "Wall time of this call, including any download."
        }
      }
    },
    "error": {
      "type": "object",
      "description": "Present only when ok is false.",
      "properties": {
        "code": {
          "type": "string",
          "description": "invalid_input | unknown_tool | unknown_model | unsupported_model | unknown_voice | no_supported_tier | license_required | aborted | host_error"
        },
        "message": {
          "type": "string",
          "description": "What went wrong, in one sentence."
        },
        "hint": {
          "type": "string",
          "description": "What to change before retrying."
        },
        "valid": {
          "type": "array",
          "description": "Accepted values, e.g. runnable model ids or voice ids."
        }
      },
      "required": [
        "code",
        "message"
      ]
    }
  },
  "required": [
    "ok"
  ]
}
```

### get_resources

Report what the engine costs the machine now: WebGPU and thread support, GPU bytes, WASM heap bytes, JS heap, local storage per model (a partial download counts), which models are loaded on which tier, and whether a download or generation is running. Answers in milliseconds; detail "full" adds memory.agentBytes (the browser's own measurement of the page), which takes several seconds.

Input schema:

```json
{
  "type": "object",
  "properties": {
    "detail": {
      "type": "string",
      "enum": [
        "fast",
        "full"
      ],
      "default": "fast",
      "description": "fast (default): answers in milliseconds, memory.agentBytes is null. full: also measures memory.agentBytes with performance.measureUserAgentSpecificMemory(), which takes several seconds (up to 8)."
    }
  },
  "additionalProperties": false
}
```

Example:

```js
await window.ttsEngineTools.call("get_resources", {})
```

Same call in URL mode: `/?tool=get_resources`

Result (values illustrative):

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
      "gpuBytes": 180000000,
      "wasmHeapBytes": 0,
      "jsHeapBytes": 9000000,
      "agentBytes": null
    },
    "storage": {
      "usedBytes": 92000000,
      "quotaBytes": 60000000000,
      "perModel": {
        "onnx-community/Kokoro-82M-v1.0-ONNX": 92000000
      }
    },
    "loaded": [
      {
        "model": "onnx-community/Kokoro-82M-v1.0-ONNX",
        "tier": "gpu",
        "state": "loaded",
        "gpuBytes": 180000000,
        "wasmHeapBytes": 0,
        "idleMs": 1200,
        "releaseAfterMs": 5000,
        "loadMs": 140
      }
    ],
    "busy": false
  }
}
```

Output schema:

```json
{
  "type": "object",
  "description": "ok true: resources are present. ok false: only error is present.",
  "properties": {
    "ok": {
      "type": "boolean"
    },
    "resources": {
      "type": "object",
      "description": "Host resources(). Fields the browser cannot report are null.",
      "properties": {
        "backend": {
          "type": "object",
          "properties": {
            "webgpu": {
              "type": "boolean"
            },
            "adapter": {
              "type": [
                "string",
                "null"
              ]
            },
            "crossOriginIsolated": {
              "type": "boolean"
            },
            "threads": {
              "type": "integer"
            }
          }
        },
        "memory": {
          "type": "object",
          "properties": {
            "gpuBytes": {
              "type": "number"
            },
            "wasmHeapBytes": {
              "type": "number"
            },
            "jsHeapBytes": {
              "type": [
                "number",
                "null"
              ]
            },
            "agentBytes": {
              "type": [
                "number",
                "null"
              ]
            }
          }
        },
        "storage": {
          "type": "object",
          "properties": {
            "usedBytes": {
              "type": "number"
            },
            "quotaBytes": {
              "type": "number"
            },
            "perModel": {
              "type": "object"
            }
          }
        },
        "loaded": {
          "type": "array",
          "description": "Models loaded this session. state loaded: in memory. state released: freed after releaseAfterMs idle (0 bytes held); the next speak reloads it in about loadMs ms.",
          "items": {
            "type": "object",
            "properties": {
              "model": {
                "type": "string"
              },
              "tier": {
                "type": "string"
              },
              "state": {
                "type": "string",
                "enum": [
                  "loaded",
                  "released"
                ]
              },
              "gpuBytes": {
                "type": "number"
              },
              "wasmHeapBytes": {
                "type": "number"
              },
              "idleMs": {
                "type": "number"
              },
              "releaseAfterMs": {
                "type": "number"
              },
              "loadMs": {
                "type": "number"
              }
            }
          }
        },
        "busy": {
          "type": "boolean"
        }
      }
    },
    "error": {
      "type": "object",
      "description": "Present only when ok is false.",
      "properties": {
        "code": {
          "type": "string",
          "description": "invalid_input | unknown_tool | unknown_model | unsupported_model | unknown_voice | no_supported_tier | license_required | aborted | host_error"
        },
        "message": {
          "type": "string",
          "description": "What went wrong, in one sentence."
        },
        "hint": {
          "type": "string",
          "description": "What to change before retrying."
        },
        "valid": {
          "type": "array",
          "description": "Accepted values, e.g. runnable model ids or voice ids."
        }
      },
      "required": [
        "code",
        "message"
      ]
    }
  },
  "required": [
    "ok"
  ]
}
```

### unload_model

Free all memory held for a model (GPU buffers, WASM heaps, workers). Its files stay installed, so the next speak reloads it without downloading. Omit model to unload everything.

Input schema:

```json
{
  "type": "object",
  "properties": {
    "model": {
      "type": "string",
      "minLength": 1,
      "description": "Model id to unload; omit to unload all."
    }
  },
  "additionalProperties": false
}
```

Example:

```js
await window.ttsEngineTools.call("unload_model", {"model":"onnx-community/Kokoro-82M-v1.0-ONNX"})
```

Same call in URL mode: `/?tool=unload_model&model=onnx-community%2FKokoro-82M-v1.0-ONNX`

Result (values illustrative):

```json
{
  "ok": true,
  "unloaded": [
    "onnx-community/Kokoro-82M-v1.0-ONNX"
  ],
  "freed": {
    "gpuBytes": 180000000,
    "wasmHeapBytes": 0
  },
  "resources": {
    "…": "as get_resources"
  }
}
```

Output schema:

```json
{
  "type": "object",
  "description": "ok true: unloaded, freed, resources are present. ok false: only error is present.",
  "properties": {
    "ok": {
      "type": "boolean"
    },
    "unloaded": {
      "type": "array",
      "items": {
        "type": "string"
      }
    },
    "freed": {
      "type": "object",
      "properties": {
        "gpuBytes": {
          "type": "number"
        },
        "wasmHeapBytes": {
          "type": "number"
        }
      }
    },
    "resources": {
      "type": "object",
      "description": "Host resources(). Fields the browser cannot report are null.",
      "properties": {
        "backend": {
          "type": "object",
          "properties": {
            "webgpu": {
              "type": "boolean"
            },
            "adapter": {
              "type": [
                "string",
                "null"
              ]
            },
            "crossOriginIsolated": {
              "type": "boolean"
            },
            "threads": {
              "type": "integer"
            }
          }
        },
        "memory": {
          "type": "object",
          "properties": {
            "gpuBytes": {
              "type": "number"
            },
            "wasmHeapBytes": {
              "type": "number"
            },
            "jsHeapBytes": {
              "type": [
                "number",
                "null"
              ]
            },
            "agentBytes": {
              "type": [
                "number",
                "null"
              ]
            }
          }
        },
        "storage": {
          "type": "object",
          "properties": {
            "usedBytes": {
              "type": "number"
            },
            "quotaBytes": {
              "type": "number"
            },
            "perModel": {
              "type": "object"
            }
          }
        },
        "loaded": {
          "type": "array",
          "description": "Models loaded this session. state loaded: in memory. state released: freed after releaseAfterMs idle (0 bytes held); the next speak reloads it in about loadMs ms.",
          "items": {
            "type": "object",
            "properties": {
              "model": {
                "type": "string"
              },
              "tier": {
                "type": "string"
              },
              "state": {
                "type": "string",
                "enum": [
                  "loaded",
                  "released"
                ]
              },
              "gpuBytes": {
                "type": "number"
              },
              "wasmHeapBytes": {
                "type": "number"
              },
              "idleMs": {
                "type": "number"
              },
              "releaseAfterMs": {
                "type": "number"
              },
              "loadMs": {
                "type": "number"
              }
            }
          }
        },
        "busy": {
          "type": "boolean"
        }
      }
    },
    "error": {
      "type": "object",
      "description": "Present only when ok is false.",
      "properties": {
        "code": {
          "type": "string",
          "description": "invalid_input | unknown_tool | unknown_model | unsupported_model | unknown_voice | no_supported_tier | license_required | aborted | host_error"
        },
        "message": {
          "type": "string",
          "description": "What went wrong, in one sentence."
        },
        "hint": {
          "type": "string",
          "description": "What to change before retrying."
        },
        "valid": {
          "type": "array",
          "description": "Accepted values, e.g. runnable model ids or voice ids."
        }
      },
      "required": [
        "code",
        "message"
      ]
    }
  },
  "required": [
    "ok"
  ]
}
```

### uninstall_model

Unload a model and delete its downloaded files from local storage. The next speak with it downloads it from Hugging Face again.

Input schema:

```json
{
  "type": "object",
  "properties": {
    "model": {
      "type": "string",
      "minLength": 1,
      "description": "Hugging Face repo id \"owner/name\" (optionally \"owner/name@revision\") or a https://huggingface.co/owner/name URL. list_models gives featured ids, e.g. \"onnx-community/Kokoro-82M-v1.0-ONNX\"."
    }
  },
  "required": [
    "model"
  ],
  "additionalProperties": false
}
```

Example:

```js
await window.ttsEngineTools.call("uninstall_model", {"model":"onnx-community/Kokoro-82M-v1.0-ONNX"})
```

Same call in URL mode: `/?tool=uninstall_model&model=onnx-community%2FKokoro-82M-v1.0-ONNX`

Result (values illustrative):

```json
{
  "ok": true,
  "model": "onnx-community/Kokoro-82M-v1.0-ONNX",
  "freedStorageBytes": 92000000,
  "storageUsedBytes": 0
}
```

Output schema:

```json
{
  "type": "object",
  "description": "ok true: model, freedStorageBytes, storageUsedBytes are present. ok false: only error is present.",
  "properties": {
    "ok": {
      "type": "boolean"
    },
    "model": {
      "type": "string"
    },
    "freedStorageBytes": {
      "type": "number"
    },
    "storageUsedBytes": {
      "type": "number"
    },
    "error": {
      "type": "object",
      "description": "Present only when ok is false.",
      "properties": {
        "code": {
          "type": "string",
          "description": "invalid_input | unknown_tool | unknown_model | unsupported_model | unknown_voice | no_supported_tier | license_required | aborted | host_error"
        },
        "message": {
          "type": "string",
          "description": "What went wrong, in one sentence."
        },
        "hint": {
          "type": "string",
          "description": "What to change before retrying."
        },
        "valid": {
          "type": "array",
          "description": "Accepted values, e.g. runnable model ids or voice ids."
        }
      },
      "required": [
        "code",
        "message"
      ]
    }
  },
  "required": [
    "ok"
  ]
}
```

## Operating the interface (UI SDK bridge)

The page is built with UI SDK, so its controls are readable and operable by name. `snapshot()` lists them with their state and actions; `act({ steps: [{ ref, action, args }] })` runs steps in order. Buttons that start work (Look up, Install, Speak) return `"pending"` at once: read the outcome from the "Repo details" and "Speech result" entries of a later `snapshot()` (their `value.status` becomes `done` or `error`).

Controls: "Repo id" (input), "Look up" (button), "Repo details" (read-only result), "Install" (button), "Download progress" (progress), "Add <model name>" (one-click install of a featured model), "Speech model", "Voice", "Audio format" (selects), "Seed" (input), "Text" (textarea), "Speak" (button), "Speech result" (read-only result: sha256, bytes, durationMs, sampleRate, tier, timings, filename), "Save audio" (button, downloads the file), "Cancel" (button, shown while this page downloads or generates: stops it; what was downloaded is kept and the next Install or Speak continues), "Accept licence and continue" and "Not now" (buttons of the licence panel shown before the first download of a model whose licence restricts use: accept and start the download, or close the panel without downloading), "Unload <model name>", "Unload all", "Resources" (read-only). "Delete <model name>" needs a person.

Example: add a model by repo id, install it and speak:

```js
await uiAgent.act({ steps: [{ ref: "Repo id", action: "setValue", args: ["onnx-community/Kokoro-82M-v1.0-ONNX"] }, { ref: "Look up", action: "press" }] })
// wait until snapshot() shows "Repo details" with value.status "done" and value.model.runnable true
await uiAgent.act({ steps: [{ ref: "Install", action: "press" }] })
// wait until "Repo details" shows value.model.installed true
await uiAgent.act({ steps: [{ ref: "Text", action: "setValue", args: ["Hello there."] }, { ref: "Speak", action: "press" }] })
// read "Speech result" from snapshot(): value.status "done", value.sha256, value.durationMs …
```

## Limits

- First use of a model downloads it from Hugging Face (tens to hundreds of MB, see `downloadBytes`) and caches it in this origin's storage. Later calls in the same browser profile start from the cache; a fresh profile downloads again.
- Tier: `gpu` needs WebGPU. Without a GPU the slower CPU tier (`wasm` on WASM threads, or `stock` onnxruntime-web) runs instead. `activeTier` (resolve_model, list_models) and `tier` (speak) say which. `activeTier: null` means this browser cannot run the model.
- One generation at a time; concurrent speak calls queue.
- `get_resources` answers in milliseconds; `detail: "full"` adds `memory.agentBytes` (the browser's own measurement of the page), which takes several seconds.
- Memory: a model is released `5000` ms after its last request (its worker, GPU buffers and WASM heaps are freed), so an idle page costs almost nothing. The next call reloads it from local storage without downloading (about 0.15 s on `gpu`, about 1 s on `wasm`) and reports `timings.reload: true` with the time in `timings.loadMs`. `get_resources` lists such a model with `state: "released"`. Pass `releaseAfterMs` to speak or load_model to change it for that model (`0` keeps it loaded until unload_model). In URL mode a page runs one call, so speak frees the model before it reports `done` unless you pass `releaseAfterMs`; leaving a page always frees its models.
- Multilingual models take `language` (a BCP 47 code from the model's `languages`; `"en"` matches `"en-US"`); without it the model detects the language. Supertonic 3 speaks 31 languages; Kokoro 82M speaks `en-US` and `hi`, and without `language` reads Devanagari runs as Hindi and Latin runs as US English (Hinglish). A language the model does not list fails with `invalid_input` and `valid` listing its languages.
- Some well-known repos that ship only PyTorch weights resolve to an ONNX export of the same model (e.g. `hexgrad/Kokoro-82M` → `onnx-community/Kokoro-82M-v1.0-ONNX`); the result then has `resolvedFrom` and `aliasNote`.
- Up to 20000 characters per speak call.
- Inline base64 is the default only under 1000000 encoded bytes; above that the default is `download`. `format: "opus"` is about 10x smaller than wav.
- `delivery: "url"` returns a `blob:` URL only this page can read, until it closes.
- The page must be cross-origin isolated for WASM threads; the hosted site is.

## Verify a file by sha256

The speak result's `sha256` is the SHA-256 of the exact audio bytes, and the download filename embeds its first 12 hex digits.

```sh
shasum -a 256 <file>     # macOS
sha256sum <file>         # Linux
# the hash must equal the result's sha256; the file size must equal bytes
```

For inline audio, base64-decode `base64` and hash the bytes the same way.

## Licences

Each model's licence and required attribution come from its model card: `license.name`, `license.url`, `license.attribution` in list_models and resolve_model. Generated audio is subject to that licence. Licences for files this site serves are in /licenses.json.
