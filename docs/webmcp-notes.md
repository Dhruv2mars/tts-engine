# WebMCP in tts-engine

Sources: Chrome for Developers "WebMCP" and "WebMCP API updates" (2026-11-26), saved in `.research/webmcp.html` and `.research/updates.html`; the WebMCP spec draft in `.research/spec.html`; and probes run here with `bun bench/agent-e2e/probe-webmcp.mjs`.

## API, by Chrome version

- Origin trial from Chrome 149; local testing flag `chrome://flags/#enable-webmcp-testing`.
- 150: `document.modelContext` replaces `navigator.modelContext` (removed in 152).
- 151: `registerTool()` returns a Promise. 148: unregister by aborting the `signal` passed in the second argument.
- 153: `execute(input, { signal })` always gets an AbortSignal.
- 154: `consequentialHint`; 149: `untrustedContentHint`; 156: `debugging` annotation and `ontoolactivated`/`ontoolcancel` on `document.modelContext`.
- 155: `executeTool()` takes an object; `inputSchema` on registered tools is an object.
- 159: optional `outputSchema` in `registerTool`. 160: `waitForToolsUntil(promise)`, tool `source` (was `window`), unique tool ids for `executeTool`.

## What this app registers

`src/agent/webmcp.ts` registers the seven tools of `src/agent/tools.ts` (`list_models`, `resolve_model`, `install_model`, `speak`, `get_resources`, `unload_model`, `uninstall_model`) with `document.modelContext` (falling back to `navigator.modelContext` for builds older than 150), passing `outputSchema` and annotations, honouring the `execute` signal, and calling `waitForToolsUntil` where it exists. When the UI is loaded, UI SDK's `registerTools` adds `snapshot`, `act` and `query` (see `docs/ui-sdk-notes.md`). Both sets return the same JSON as `window.ttsEngineTools.call` and URL mode.

## Helium 158 (Chromium 158.0.8127.107)

Probe results (headless, fresh profile):

| switch | `document.modelContext` | register + `getTools` + `executeTool` | CDP `WebMCP` domain |
| --- | --- | --- | --- |
| none | absent | n/a | present |
| `--enable-features=WebMCPTesting` | absent | n/a | present |
| `--enable-features=WebMCP` | present | works | present |
| `--enable-blink-features=WebMCP` | present | works | present |
| `--enable-experimental-web-platform-features` | present (adds `resumeTool`) | works | present |

So Helium 158 exposes WebMCP only behind a switch; the end-to-end test launches it with `--enable-features=WebMCP` and calls tools the way an agent harness does, over CDP (`WebMCP.enable`, `WebMCP.toolsAdded`, `WebMCP.invokeTool`, `WebMCP.toolResponded`). Without the switch the page still works through `window.ttsEngineTools` and URL mode. On a stock Chrome, the origin trial token (Chrome 149+) or the testing flag turns it on; `outputSchema` is honoured from 159 and `waitForToolsUntil` from 160.
