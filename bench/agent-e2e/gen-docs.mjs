// Writes public/llms.txt and public/agents.md from public/agent/tools.js.
// Usage: bun bench/agent-e2e/gen-docs.mjs [--check]   (--check exits 1 if the files are stale)
import { renderDocs } from '../../public/agent/docs.js';
import { readFile, writeFile } from 'node:fs/promises';

const root = new URL('../../public/', import.meta.url);
const files = { 'llms.txt': renderDocs({ title: 'tts-engine' }), 'agents.md': renderDocs({ title: 'tts-engine: agent guide' }) };
let stale = 0;
for (const [name, text] of Object.entries(files)) {
  const url = new URL(name, root);
  const cur = await readFile(url, 'utf8').catch(() => '');
  if (cur === text) continue;
  stale++;
  if (!process.argv.includes('--check')) { await writeFile(url, text); console.log('wrote public/' + name); }
  else console.error('stale: public/' + name);
}
if (process.argv.includes('--check')) process.exit(stale ? 1 : 0);
