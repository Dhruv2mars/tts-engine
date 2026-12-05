// /llms.txt and /agents.md, rendered from the tool definitions (vite.config.ts writes them into public/).
import { EXAMPLE_MODEL, INLINE_LIMIT_BYTES, MAX_TEXT_CHARS, TOOLS } from './tools';
import { L } from '../ui/labels';

const BT = '\u0060';
const fence = (lang: string, v: unknown) => BT + BT + BT + lang + '\n' + (typeof v === 'string' ? v : JSON.stringify(v, null, 2)) + '\n' + BT + BT + BT;
const code = (s: string) => BT + s + BT;
const qs = (args: Record<string, unknown>) => new URLSearchParams(Object.entries(args).map(([k, v]) => [k, String(v)])).toString();

export function renderDocs(kind: 'llms' | 'agents'): string {
  const o: string[] = [];
  const p = (...lines: string[]) => o.push(...lines);
  p('# tts-engine', '');
  p('> Text-to-speech that runs entirely in the browser tab. Name any model by its Hugging Face repo id; the browser downloads it from Hugging Face once, caches it, and runs it on WebGPU or WASM. No server sees the text or the audio. Built for AI agents; people use the same page.', '');
  if (kind === 'llms') p('The same content with more detail on the UI bridge is at /agents.md.', '');
  p('## How to call it', '');
  p('Open the site root in a Chromium browser. Every interface below runs the same handlers and returns the same JSON for the same call.', '');
  p('1. **WebMCP** (when the browser has ' + code('document.modelContext') + ': Chrome 149+ with the WebMCP origin trial, ' + code('chrome://flags/#enable-webmcp-testing') + ', or the ' + code('--enable-features=WebMCP') + ' switch): the page registers the tools below on load as ' + TOOLS.map((t) => code(t.name)).join(', ') + '.');
  p('2. **JavaScript** (always available): open ' + code('/?ui=0') + ' (the page without its interface, lighter) or ' + code('/') + ', then ' + code('await window.ttsEngineTools.call(name, args)') + ' returns the tool result. ' + code('await window.ttsEngineTools.ready') + ' waits for the engine; ' + code('window.ttsEngineTools.list()') + ' returns the tool definitions with input and output JSON Schemas; ' + code('window.ttsEngine') + ' is the raw engine host.');
  p('3. **URL mode** (no JavaScript access needed, fastest for a single call): open ' + code('/?tool=<name>&<arg>=<value>…') + '. The page runs that one tool without loading the interface, sets ' + code('document.documentElement.dataset.toolState') + ' to ' + code('running') + ', then ' + code('done') + ' or ' + code('error') + ', and writes the JSON result into ' + code('<script type="application/json" id="tool-result">') + '. Number and boolean (' + code('true') + '/' + code('false') + ') arguments are parsed from the query string. With ' + code('delivery=download') + ' the audio file lands in the browser\'s download folder.');
  p('4. **UI SDK agent bridge** (operates the visible interface semantically): ' + code('window.uiAgent') + ' has ' + code('snapshot()') + ', ' + code('act({ steps })') + ' and ' + code('query({ text, within })') + ', and the same three are registered over WebMCP as ' + code('snapshot') + ', ' + code('act') + ', ' + code('query') + ' when the browser supports it. See "Operating the interface" below.', '');
  p('Fallback order for an agent: WebMCP tools if listed, else ' + code('window.ttsEngineTools.call') + ' if you can run page JavaScript, else URL mode.', '');
  p('**Many calls:** an agent that makes more than a few calls should keep one page and call it repeatedly: the shell/MCP bridge (it holds one ' + code('/?ui=0') + ' page in a background browser), or ' + code('window.ttsEngineTools.call') + ' on one ' + code('/?ui=0') + ' tab. Not URL mode: every URL-mode call is a new page that loads the model again, and back-to-back calls peak at about 2x the memory of one call, because the next page loads its copy while the previous page is still being torn down (measured in docs/footprint.md of the source).', '');
  p('Every result has ' + code('ok') + '. On failure: ' + code('{"ok": false, "error": {"code", "message", "hint"?, "valid"?}}') + '. ' + code('valid') + ' lists accepted values (runnable model ids, voice ids, enum values). Codes: ' + code('invalid_input') + ', ' + code('unknown_tool') + ', ' + code('unknown_model') + ' (repo not found), ' + code('unsupported_model') + ' (repo exists but this app cannot run it; message says why), ' + code('unknown_voice') + ', ' + code('no_supported_tier') + ', ' + code('license_required') + ' (the licence restricts use: read it, then pass ' + code('accept_license: true') + '), ' + code('aborted') + ' (cancelled), ' + code('host_error') + '.', '');
  p('**Cancelling.** ' + code('window.ttsEngineTools.call(name, args, { signal })') + ' takes an ' + code('AbortSignal') + ', and WebMCP tools honour the signal the browser passes to ' + code('execute') + ': aborting stops the generation, and the download if this call started it, and the call returns ' + code('aborted') + '. The MCP server (' + code('tts-engine mcp') + ') does the same on ' + code('notifications/cancelled') + ', and the CLI on Ctrl-C or ' + code('--timeout') + '. A URL-mode call cannot be cancelled except by closing its page. Nothing is lost: downloaded and partly downloaded files stay in local storage, and the next ' + code('install_model') + ', ' + code('load_model') + ' or ' + code('speak') + ' of that model resumes the download.', '');
  p('**Licences with use restrictions.** Some models (e.g. Supertonic 3, OpenRAIL-M) may only be used under the restrictions their licence lists. Their first download (' + code('install_model') + ', ' + code('load_model') + ' or ' + code('speak') + ') needs ' + code('accept_license: true') + ' (CLI: ' + code('--accept-license') + '); without it the call fails with ' + code('license_required') + ', whose message summarises the restrictions and links the licence. ' + code('resolve_model') + ' and ' + code('list_models') + ' show such a model with ' + code('licenseAcceptance: "required"') + ' (or ' + code('"accepted"') + '). The acceptance is remembered in this browser profile and shared with the page\'s own "' + L.acceptLicence + '" button. Accept only if you, and the person you act for, agree to the licence.', '');
  p('## Tools', '');
  for (const t of TOOLS) {
    p('### ' + t.name, '', t.description, '');
    p('Input schema:', '', fence('json', t.inputSchema), '');
    p('Example:', '', fence('js', 'await window.ttsEngineTools.call(' + JSON.stringify(t.name) + ', ' + JSON.stringify(t.example.args) + ')'), '');
    p('Same call in URL mode: ' + code('/?' + qs({ tool: t.name, ...t.example.args })), '');
    p('Result (values illustrative):', '', fence('json', t.example.result), '');
    if (kind === 'agents') p('Output schema:', '', fence('json', t.outputSchema), '');
  }
  p('## Operating the interface (UI SDK bridge)', '');
  p('The page is built with UI SDK, so its controls are readable and operable by name. ' + code('snapshot()') + ' lists them with their state and actions; ' + code('act({ steps: [{ ref, action, args }] })') + ' runs steps in order. Buttons that start work (Look up, Install, Speak) return ' + code('"pending"') + ' at once: read the outcome from the "' + L.details + '" and "' + L.result + '" entries of a later ' + code('snapshot()') + ' (their ' + code('value.status') + ' becomes ' + code('done') + ' or ' + code('error') + ').', '');
  p('Controls: "' + L.repo + '" (input), "' + L.lookUp + '" (button), "' + L.details + '" (read-only result), "' + L.install + '" (button), "' + L.download + '" (progress), "Add <model name>" (one-click install of a featured model), "' + L.model + '", "' + L.voice + '", "' + L.format + '" (selects), "' + L.seed + '" (input), "' + L.text + '" (textarea), "' + L.speak + '" (button), "' + L.result + '" (read-only result: sha256, bytes, durationMs, sampleRate, tier, timings, filename), "' + L.save + '" (button, downloads the file), "' + L.cancel + '" (button, shown while this page downloads or generates: stops it; what was downloaded is kept and the next ' + L.install + ' or ' + L.speak + ' continues), "' + L.acceptLicence + '" and "' + L.declineLicence + '" (buttons of the licence panel shown before the first download of a model whose licence restricts use: accept and start the download, or close the panel without downloading), "Unload <model name>", "' + L.unloadAll + '", "' + L.resources + '" (read-only). "Delete <model name>" needs a person.', '');
  p('Example: add a model by repo id, install it and speak:', '');
  p(fence('js', [
    'await uiAgent.act({ steps: [{ ref: "' + L.repo + '", action: "setValue", args: ["' + EXAMPLE_MODEL + '"] }, { ref: "' + L.lookUp + '", action: "press" }] })',
    '// wait until snapshot() shows "' + L.details + '" with value.status "done" and value.model.runnable true',
    'await uiAgent.act({ steps: [{ ref: "' + L.install + '", action: "press" }] })',
    '// wait until "' + L.details + '" shows value.model.installed true',
    'await uiAgent.act({ steps: [{ ref: "' + L.text + '", action: "setValue", args: ["Hello there."] }, { ref: "' + L.speak + '", action: "press" }] })',
    '// read "' + L.result + '" from snapshot(): value.status "done", value.sha256, value.durationMs …',
  ].join('\n')), '');
  p('## Limits', '');
  p('- First use of a model downloads it from Hugging Face (tens to hundreds of MB, see ' + code('downloadBytes') + ') and caches it in this origin\'s storage. Later calls in the same browser profile start from the cache; a fresh profile downloads again.');
  p('- Tier: ' + code('gpu') + ' needs WebGPU. Without a GPU the slower CPU tier (' + code('wasm') + ' on WASM threads, or ' + code('stock') + ' onnxruntime-web) runs instead. ' + code('activeTier') + ' (resolve_model, list_models) and ' + code('tier') + ' (speak) say which. ' + code('activeTier: null') + ' means this browser cannot run the model.');
  p('- One generation at a time; concurrent speak calls queue.');
  p('- ' + code('get_resources') + ' answers in milliseconds; ' + code('detail: "full"') + ' adds ' + code('memory.agentBytes') + ' (the browser\'s own measurement of the page), which takes several seconds.');
  p('- Memory: a model is released ' + code('5000') + ' ms after its last request (its worker, GPU buffers and WASM heaps are freed), so an idle page costs almost nothing. The next call reloads it from local storage without downloading (about 0.15 s on ' + code('gpu') + ', about 1 s on ' + code('wasm') + ') and reports ' + code('timings.reload: true') + ' with the time in ' + code('timings.loadMs') + '. ' + code('get_resources') + ' lists such a model with ' + code('state: "released"') + '. Pass ' + code('releaseAfterMs') + ' to speak or load_model to change it for that model (' + code('0') + ' keeps it loaded until unload_model). In URL mode a page runs one call, so speak frees the model before it reports ' + code('done') + ' unless you pass ' + code('releaseAfterMs') + '; leaving a page always frees its models.');
  p('- Multilingual models take ' + code('language') + ' (a BCP 47 code from the model\'s ' + code('languages') + '; ' + code('"en"') + ' matches ' + code('"en-US"') + '); without it the model detects the language. Supertonic 3 speaks 31 languages; Kokoro 82M speaks ' + code('en-US') + ' and ' + code('hi') + ', and without ' + code('language') + ' reads Devanagari runs as Hindi and Latin runs as US English (Hinglish). A language the model does not list fails with ' + code('invalid_input') + ' and ' + code('valid') + ' listing its languages.');
  p('- Some well-known repos that ship only PyTorch weights resolve to an ONNX export of the same model (e.g. ' + code('hexgrad/Kokoro-82M') + ' → ' + code('onnx-community/Kokoro-82M-v1.0-ONNX') + '); the result then has ' + code('resolvedFrom') + ' and ' + code('aliasNote') + '.');
  p('- Up to ' + MAX_TEXT_CHARS + ' characters per speak call.');
  p('- Inline base64 is the default only under ' + INLINE_LIMIT_BYTES + ' encoded bytes; above that the default is ' + code('download') + '. ' + code('format: "opus"') + ' is about 10x smaller than wav.');
  p('- ' + code('delivery: "url"') + ' returns a ' + code('blob:') + ' URL only this page can read, until it closes.');
  p('- The page must be cross-origin isolated for WASM threads; the hosted site is.', '');
  p('## Verify a file by sha256', '');
  p('The speak result\'s ' + code('sha256') + ' is the SHA-256 of the exact audio bytes, and the download filename embeds its first 12 hex digits.', '');
  p(fence('sh', 'shasum -a 256 <file>     # macOS\nsha256sum <file>         # Linux\n# the hash must equal the result\'s sha256; the file size must equal bytes'), '');
  p('For inline audio, base64-decode ' + code('base64') + ' and hash the bytes the same way.', '');
  p('## Licences', '');
  p('Each model\'s licence and required attribution come from its model card: ' + code('license.name') + ', ' + code('license.url') + ', ' + code('license.attribution') + ' in list_models and resolve_model. Generated audio is subject to that licence. Licences for files this site serves are in /licenses.json.', '');
  return o.join('\n');
}
