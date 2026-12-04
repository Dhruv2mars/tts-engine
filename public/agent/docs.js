// @ts-check
// Renders the agent-facing docs (/llms.txt, /agents.md) from the same TOOLS definitions the page registers.
// Regenerate after changing tools.js:  bun bench/agent-e2e/gen-docs.mjs   (the e2e test fails on drift).

import { TOOLS, INLINE_LIMIT_BYTES, MAX_TEXT_CHARS } from './tools.js';

const fence = (/** @type {string} */ lang, /** @type {unknown} */ v) => '\u0060\u0060\u0060' + lang + '\n' + (typeof v === 'string' ? v : JSON.stringify(v, null, 2)) + '\n\u0060\u0060\u0060';
const q = (/** @type {Record<string, unknown>} */ args) => new URLSearchParams(Object.entries(args).map(([k, v]) => [k, String(v)])).toString();

/** @param {{ title?: string }} [o] */
export function renderDocs({ title = 'tts-engine' } = {}) {
  const L = [];
  L.push('# ' + title, '');
  L.push('> Text-to-speech that runs entirely in the browser tab: models download once into local storage, inference runs on WebGPU or WASM threads, no server sees the text. Built for AI agents; humans can use the same page.', '');
  L.push('## How to call it', '');
  L.push('Open the site root (\u0060/\u0060) in a Chromium browser, then use any one of these. All four run the same handlers and return the same JSON.', '');
  L.push('1. **WebMCP** (browser exposes \u0060document.modelContext\u0060; Chrome 149+ origin trial or \u0060chrome://flags/#enable-webmcp-testing\u0060 / \u0060--enable-features=WebMCP\u0060): the page registers the tools below on load.');
  L.push('2. **JavaScript**: \u0060await window.ttsEngineTools.call(name, args)\u0060 returns the tool result. \u0060window.ttsEngineTools.ready\u0060 resolves when the engine is up; \u0060window.ttsEngine\u0060 is the raw host (\u0060src/contract.d.ts\u0060).');
  L.push('3. **URL mode**: \u0060/?tool=<name>&<arg>=<value>...\u0060 runs one tool on load. Wait for \u0060document.documentElement.dataset.toolState\u0060 to be \u0060done\u0060 or \u0060error\u0060, then read the JSON in \u0060<script type="application/json" id="tool-result">\u0060. Integer args are parsed from the query string.');
  L.push('4. **Clicking**: \u0060#model\u0060, \u0060#voice\u0060, \u0060#format\u0060 (selects), \u0060#text\u0060, \u0060#speak\u0060; wait for \u0060#status[data-state="done"]\u0060 (or \u0060error\u0060, reason in \u0060data-detail\u0060); read \u0060#result\u0060 attributes \u0060data-sha256\u0060, \u0060data-bytes\u0060, \u0060data-duration-ms\u0060, \u0060data-filename\u0060; click \u0060#download\u0060 to save the file.', '');
  L.push('Every result has \u0060ok\u0060. On failure it is \u0060{"ok": false, "error": {"code", "message", "hint"?, "valid"?}}\u0060; \u0060valid\u0060 lists accepted values (model ids, voice ids, enum values). Codes: \u0060invalid_input\u0060, \u0060unknown_tool\u0060, \u0060unknown_model\u0060, \u0060unknown_voice\u0060, \u0060no_supported_tier\u0060, \u0060aborted\u0060, \u0060host_error\u0060.', '');
  L.push('## Tools', '');
  for (const t of TOOLS) {
    L.push('### ' + t.name, '', t.description, '');
    L.push('Input schema:', '', fence('json', t.inputSchema), '');
    L.push('Example (JavaScript):', '', fence('js', 'await window.ttsEngineTools.call(' + JSON.stringify(t.name) + ', ' + JSON.stringify(t.example.args) + ')'), '');
    L.push('Same call in URL mode: \u0060/?' + q({ tool: t.name, ...t.example.args }) + '\u0060', '');
    L.push('Result (values illustrative; the full output schema is registered with WebMCP and in \u0060ttsEngineTools.list()\u0060):', '', fence('json', t.example.result), '');
  }
  L.push('## Limits', '');
  L.push('- First use of a model downloads it (about 100-200 MB) and caches it in the origin\'s storage; later calls in the same browser profile start from the cache. A fresh profile pays the download again.');
  L.push('- Tier: \u0060gpu\u0060 needs WebGPU; without a GPU the slower CPU tier (\u0060wasm\u0060 on WASM threads, or \u0060stock\u0060 onnxruntime-web) is used. Check \u0060activeTier\u0060 in list_models and \u0060tier\u0060 in the speak result. A model with \u0060activeTier: null\u0060 cannot run in this browser.');
  L.push('- One generation at a time; concurrent speak calls queue.');
  L.push('- Text up to ' + MAX_TEXT_CHARS + ' characters per call; longer input is chunked internally.');
  L.push('- Inline audio (base64) is the default only below ' + INLINE_LIMIT_BYTES + ' encoded bytes; above that the default is \u0060download\u0060. Pass \u0060format: "opus"\u0060 for about 10x smaller files.');
  L.push('- \u0060delivery: "download"\u0060 saves into the browser\'s download directory. Browsers may ask the user to allow a site\'s second automatic download; headless automation (Playwright/CDP \u0060Browser.setDownloadBehavior\u0060) is not affected.');
  L.push('- \u0060delivery: "url"\u0060 returns a \u0060blob:\u0060 URL that only this page can fetch, until it is closed.', '');
  L.push('## Verify a downloaded file', '');
  L.push('The speak result\'s \u0060sha256\u0060 is the SHA-256 of the exact audio bytes, and the filename embeds its first 12 hex digits:', '');
  L.push(fence('sh', 'shasum -a 256 indus-pocket-inaya-3f2a9c01b7de.opus   # macOS\nsha256sum indus-pocket-inaya-3f2a9c01b7de.opus      # Linux\n# the printed hash must equal the result\'s sha256'), '');
  L.push('For inline audio, base64-decode \u0060base64\u0060 and hash the bytes the same way. \u0060bytes\u0060 is the byte length.', '');
  L.push('## Licences', '');
  L.push('Each model\'s licence and required attribution are in \u0060list_models\u0060 (\u0060license.name\u0060, \u0060license.url\u0060, \u0060license.attribution\u0060). Generated audio is subject to the model\'s licence.', '');
  return L.join('\n');
}
