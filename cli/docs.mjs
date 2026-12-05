// The "From a shell or an MCP client" section at the top of /llms.txt and /agents.md. vite.config.ts (agentDocs) puts
// it in front of "## How to call it" in what src/agent/docs.ts renders, so the generated files keep it.
const BT = '\u0060', F = BT + BT + BT;

/** Markdown for the agent bridge CLI; base is the site URL (deploy/config.json url). */
export function cliDocs(base) {
  return [
    '## From a shell or an MCP client (no browser access needed)',
    '',
    'Coding agents with a shell (Claude Code, Codex and the like) but no WebMCP browser: use the bridge CLI. It starts a local headless Chromium-family browser (Helium, Chrome, Chromium, Edge or Brave), opens this site in it and calls the same tools, so the model still runs on your machine (WebGPU, else WASM). It writes the audio to a file and prints JSON. One file, no dependencies; needs Bun or Node 22+.',
    '',
    F + 'sh',
    'curl -fsSL ' + base + '/cli.mjs -o tts-engine.mjs',
    'bun tts-engine.mjs speak --model onnx-community/Kokoro-82M-v1.0-ONNX --text "Your order has shipped." --voice af_heart --seed 7 -o order.wav',
    'echo "Text from stdin." | bun tts-engine.mjs speak --model onnx-community/Kokoro-82M-v1.0-ONNX -o out.wav',
    '# node tts-engine.mjs ... works too; or without keeping a file:',
    'npx -y ' + base + '/cli.tgz speak ...',
    'bunx --package ' + base + '/cli.tgz tts-engine speak ...',
    F,
    '',
    'speak prints ' + BT + '{"ok": true, "path", "sha256", "bytes", "durationMs", "sampleRate", "tier", "model", "voice", "format", "timings", "bridge"}' + BT + ' and exits 0; a tool error prints the same ' + BT + '{"ok": false, "error"}' + BT + ' as the tools below and exits 1. Flags map to the speak arguments (' + BT + '--voice' + BT + ', ' + BT + '--seed' + BT + ', ' + BT + '--format wav|opus|pcm' + BT + ', ' + BT + '--language' + BT + ', ' + BT + '--accept-license' + BT + ' for a model whose licence restricts use, see ' + BT + 'license_required' + BT + ' below); ' + BT + '-o' + BT + ' takes a file, a directory, or ' + BT + '-' + BT + ' for stdout. Other commands: ' + BT + 'list' + BT + ', ' + BT + 'resolve <repo>' + BT + ', ' + BT + 'install <repo>' + BT + ', ' + BT + 'resources' + BT + ', ' + BT + 'tools' + BT + ' (the tool schemas), ' + BT + 'call <tool> \'<json>\'' + BT + ', ' + BT + 'status' + BT + ', ' + BT + 'stop' + BT + '. Options: ' + BT + '--browser <path>' + BT + ' (or TTS_ENGINE_BROWSER), ' + BT + '--url <site>' + BT + ', ' + BT + '--no-gpu' + BT + ', ' + BT + '--no-daemon' + BT + ', ' + BT + '--idle <minutes>' + BT + ', ' + BT + '--home <cache dir>' + BT + ', ' + BT + '--timeout <seconds>' + BT + '. Ctrl-C or ' + BT + '--timeout' + BT + ' cancels the call in the page as well; a cancelled download keeps what it fetched, and the next call resumes it.',
    '',
    'Models stay cached in a browser profile under ' + BT + '~/.cache/tts-engine' + BT + ' (' + BT + '%LOCALAPPDATA%\\tts-engine' + BT + ' on Windows). The browser keeps running in the background and exits after 5 idle minutes, so repeated calls skip its start (a warm call costs the generation plus about 50 ms from the CLI, 15 ms over MCP); ' + BT + '--no-daemon' + BT + ' closes it after each call. This is the way to make many calls: one warm page, instead of a new page per call as in URL mode (which peaks at about 2x memory back to back).',
    '',
    '**MCP server (stdio):** ' + BT + 'tts-engine mcp' + BT + ' serves the tools below, read from the page at startup. ' + BT + 'speak' + BT + ' takes ' + BT + 'output' + BT + ' (file or directory) instead of ' + BT + 'delivery' + BT + ', writes the file, and returns its path, an audio content block when the file is 1 MB or less, and a ' + BT + 'resource_link' + BT + '. ' + BT + 'notifications/cancelled' + BT + ' cancels a call in the page (a download keeps what it fetched).',
    '',
    F + 'sh',
    '# Claude Code',
    'claude mcp add tts-engine -- npx -y ' + base + '/cli.tgz mcp',
    '# Codex',
    'codex mcp add tts-engine -- npx -y ' + base + '/cli.tgz mcp',
    F,
    '',
    'Or in a config file (Claude Code ' + BT + '.mcp.json' + BT + ', Codex ' + BT + '~/.codex/config.toml' + BT + '):',
    '',
    F + 'json',
    JSON.stringify({ mcpServers: { 'tts-engine': { command: 'npx', args: ['-y', base + '/cli.tgz', 'mcp'] } } }, null, 2),
    F,
    '',
    F + 'toml',
    '[mcp_servers.tts-engine]',
    'command = "npx"',
    'args = ["-y", "' + base + '/cli.tgz", "mcp"]',
    'startup_timeout_sec = 60',
    F,
    '',
  ].join('\n');
}

/** Inserts cliDocs before "## How to call it" (or appends it when that heading is gone). */
export function withCliDocs(text, base) {
  const i = text.indexOf('\n## How to call it');
  return i < 0 ? text + '\n' + cliDocs(base) : text.slice(0, i + 1) + cliDocs(base) + '\n' + text.slice(i + 1);
}
