#!/usr/bin/env bun
// Phoneme parity: the eSpeak NG worker built by tools/espeak/build.sh against the reference phonemizer Kokoro used
// before (@echogarden/espeak-ng-emscripten 0.3.5 from node_modules, loaded in-page the old way). For each sentence it
// compares (1) eSpeak's raw IPA tokens per word and (2) the final Kokoro phoneme string (KokoroEngine.g2p per sentence,
// as synth() does). Runs in headless Helium (throwaway profile); prints a markdown table; exit 1 on any mismatch.
//   bun tools/espeak/parity.mjs [--new=<dir with espeakng.worker.*>] [--engine=<kokoro.js>] [--old-engine=<old kokoro.js>] [--memory] [--json=<file>]
//     --new: default tools/espeak/dist. --engine: the KokoroEngine to use (default public/engine/kokoro.js).
//     --old-engine: also run a pre-worker kokoro.js (init({ loadEspeak })) with the reference build, as a third column.
import { readFile, mkdir, writeFile, stat } from 'node:fs/promises';
import { join, resolve, dirname } from 'node:path';
import { launch, ROOT } from '../lib/browser.mjs';

const args = Object.fromEntries(process.argv.slice(2).map((a) => { const [k, ...v] = a.replace(/^--/, '').split('='); return [k, v.length ? v.join('=') : true]; }));
const NEW = resolve(String(args.new ?? join(ROOT, 'tools/espeak/dist')));
const OLD = join(ROOT, 'node_modules/@echogarden/espeak-ng-emscripten');
const ENGINE = resolve(String(args.engine ?? join(ROOT, 'public/engine/kokoro.js')));
const OLD_ENGINE = args['old-engine'] ? resolve(String(args['old-engine'])) : null;
const TOKENIZER = 'https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/tokenizer.json';

export const SENTENCES = [
  ['en', 'The quick brown fox jumps over the lazy dog, and then it takes a long nap in the warm afternoon sun.'],
  ['en', 'Dr. Smith paid $1,234.56 on Jan. 5th, 2024, about 12% more than Mr. Jones.'],
  ['en', 'Call me at 555-0199 or e-mail info@example.com before 10:30 a.m.'],
  ['en', "I can't believe it's already 3:45 PM; we're late!"],
  ['en', 'She read the book yesterday, and she will read it again tomorrow.'],
  ['en', 'The U.S.A., the U.K. and the E.U. signed the treaty in 1999.'],
  ['en', "Wow!!! Really?! That's... unexpected."],
  ['en', 'Her 2nd attempt scored 98.6 points, versus 87 on the 1st.'],
  ['en', 'Use the API, not the GUI; NASA and FBI agents agree.'],
  ['en', '"Hello," she said (quietly), "how are you?"'],
  ['en', 'Colonel Kernel lives at 221B Baker St., London.'],
  ['en', 'The data were analysed in 3 steps: 1) cleaning, 2) modelling and 3) reporting.'],
  ['en', 'Lead the team to the lead mine; the wind will wind down.'],
  ['en', 'One hundred and twenty-three thousand, four hundred fifty-six.'],
  ['en', 'It costs €5, £7 or ¥900, depending on the day.'],
  ['en', 'Read pages 10-20, then chapter IV, section 3.2 — carefully.'],
  ['en', 'Kokoro is an open-weight text-to-speech model with 82 million parameters.'],
  ["en", "OK, so the meeting's at 9 o'clock on Tuesday the 14th."],
  ['hi', 'नमस्ते, आज मौसम बहुत अच्छा है और हम पार्क में टहलने जा रहे हैं।'],
  ['hi', 'मेरा फ़ोन नंबर 98765 43210 है।'],
  ['hi', 'यह किताब 2023 में छपी थी, और इसकी कीमत ₹450 है।'],
  ['mix', 'आज मेरी meeting है at 5 PM, फिर हम dinner करेंगे।'],
  ['mix', 'Main kal office jaunga, phir ghar.'],
  ['other', 'The word привет means hello in Russian.'],
];

// tokenizer.json (3.5 kB, public) gives Kokoro's vocabulary; cached under .tmp/
const tokPath = join(ROOT, '.tmp/espeak-parity/tokenizer.json');
if (!(await stat(tokPath).catch(() => null))) {
  const r = await fetch(TOKENIZER, { headers: { 'user-agent': 'tts-engine-parity' } });
  if (!r.ok) throw new Error('tokenizer.json: HTTP ' + r.status);
  await mkdir(dirname(tokPath), { recursive: true });
  await writeFile(tokPath, new Uint8Array(await r.arrayBuffer()));
}

const TYPES = { js: 'text/javascript', mjs: 'text/javascript', json: 'application/json', wasm: 'application/wasm', html: 'text/html; charset=utf-8' };
const mounts = [['/new/', NEW + '/'], ['/old/', OLD + '/'], ['/app/', join(ROOT, 'public') + '/']];
const PAGE = `<!doctype html><meta charset="utf-8"><title>espeak parity</title><script type="module">
const mem = async () => window.__memory && crossOriginIsolated ? await performance.measureUserAgentSpecificMemory() : null;
const m0 = await mem();
const tok = await (await fetch('/tokenizer.json')).arrayBuffer();
const fakeOrt = { InferenceSession: { create: async () => ({}) } };
const loadBytes = async (p) => p.endsWith('tokenizer.json') ? new Uint8Array(tok.slice(0)) : new Uint8Array(0);
const { KokoroEngine } = await import('/engine.js');
const { startEspeak } = await import('/app/engine/espeak.js');
const oldMod = await (await import('/old/espeak-ng.js')).default({ locateFile: (f) => '/old/' + f });
const oldW = new oldMod.eSpeakNGWorker();
oldW.set_voice('gmw/en-US'); oldW.synthesize_ipa('Hello world.');
const m1 = await mem();
// the pre-worker kokoro.js parse of the reference build's trace ('_' between phonemes, spaces between words)
const oldWords = (text, voice) => { oldW.set_voice(voice); return oldW.synthesize_ipa(text).ipa.trim().replace(/\\([a-z-]+\\)_?/g, '').split(/\\s+/).filter(Boolean).map((w) => w.split('_').filter(Boolean)); };
const t0 = performance.now();
const newP = await startEspeak('/new/espeakng.worker.js');
const startMs = performance.now() - t0;
await newP.words('Hello world.', 'gmw/en-US');
const m2 = await mem();
const workerBytes = m2 ? m2.breakdown.filter((b) => b.attribution.some((a) => /espeakng\.worker\.js/.test(a.url))).reduce((s, b) => s + b.bytes, 0) : null;
const memory = m0 ? { oldInPageBytes: m1.bytes - m0.bytes, newTotalDeltaBytes: m2.bytes - m1.bytes, newWorkerAttributedBytes: workerBytes } : null;
const mk = async (phonemizer) => { const e = new KokoroEngine(); await e.init({ ort: fakeOrt, loadBytes, phonemizer }); return e; };
const eOld = await mk({ words: async (t, v) => oldWords(t, v) }), eNew = await mk(newP);
let eOldEngine = null;
if (window.__oldEngine) { const { KokoroEngine: K0 } = await import('/old-engine.js'); eOldEngine = new K0(); await eOldEngine.init({ ort: fakeOrt, loadBytes, loadEspeak: async () => oldMod }); }
const split = (text) => text.replace(/\\s+/g, ' ').trim().match(/[^.!?।]+[.!?।]*\\s*/g) || [text];
const kokoro = async (e, text) => { let ph = ''; for (const s of split(text)) { const p = await e.g2p(s); ph += (ph ? ' ' : '') + p; } return ph; };
const rows = []; let newMs = 0, oldMs = 0;
for (const [lang, text] of window.__sentences) {
  const voice = lang === 'hi' || lang === 'mix' ? 'inc/hi' : 'gmw/en-US';
  let t = performance.now(); const ro = oldWords(text, voice); oldMs += performance.now() - t;
  t = performance.now(); const rn = await newP.words(text, voice); newMs += performance.now() - t;
  const ko = await kokoro(eOld, text), kn = await kokoro(eNew, text);
  const k0 = eOldEngine ? await kokoro(eOldEngine, text) : null;
  rows.push({ lang, voice, text, rawOld: ro.map((w) => w.join('_')).join(' '), rawNew: rn.map((w) => w.join('_')).join(' '), rawMatch: JSON.stringify(ro) === JSON.stringify(rn), kokoroOld: ko, kokoroNew: kn, kokoroPreWorker: k0, match: ko === kn && (k0 === null || k0 === kn) });
}
// stress: ~100 kB of mixed text in one call (the worker's heap is fixed at 8 MiB)
const long = window.__sentences.filter(([l]) => l === 'en').map(([, t]) => t).join(' ').repeat(60);
const lo = oldWords(long, 'gmw/en-US'), ln = await newP.words(long, 'gmw/en-US');
const longCheck = { chars: long.length, words: ln.length, match: JSON.stringify(lo) === JSON.stringify(ln) };
newP.terminate();
window.__result = { rows, startMs, newMs, oldMs, longCheck, memory };
</script>`;
const server = Bun.serve({
  port: 0, hostname: '127.0.0.1',
  async fetch(req) {
    const path = decodeURIComponent(new URL(req.url).pathname);
    const headers = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp', 'Cross-Origin-Resource-Policy': 'same-origin', 'Cache-Control': 'no-store' };
    if (path.includes('..')) return new Response('bad path', { status: 400, headers });
    const send = (file) => new Response(Bun.file(file), { headers: { ...headers, 'Content-Type': TYPES[file.split('.').pop()] ?? 'application/octet-stream' } });
    if (path === '/') return new Response(PAGE, { headers: { ...headers, 'Content-Type': TYPES.html } });
    if (path === '/tokenizer.json') return send(tokPath);
    if (path === '/engine.js') return send(ENGINE);
    if (path === '/old-engine.js' && OLD_ENGINE) return send(OLD_ENGINE);
    for (const [p, dir] of mounts) if (path.startsWith(p) && await Bun.file(dir + path.slice(p.length)).exists()) return send(dir + path.slice(p.length));
    return new Response('not found', { status: 404, headers });
  },
});
const { context, close } = await launch({ webgpu: false });
let result;
try {
  const page = context.pages()[0] ?? await context.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.addInitScript(({ s, o, m }) => { window.__sentences = s; window.__oldEngine = o; window.__memory = m; }, { s: SENTENCES, o: !!OLD_ENGINE, m: !!args.memory });
  await page.goto('http://127.0.0.1:' + server.port + '/');
  await page.waitForFunction(() => window.__result, null, { timeout: 300000 }).catch((e) => { throw new Error(e.message + ' | ' + errors.join(' | ')); });
  result = await page.evaluate(() => window.__result);
} finally { await close(); server.stop(true); }

const esc = (s) => String(s).replaceAll('|', '\\|');
console.log('| # | voice | sentence | old (reference build) | new (tools/espeak build) | match |\n|---|---|---|---|---|---|');
result.rows.forEach((r, i) => console.log(`| ${i + 1} | ${r.voice} | ${esc(r.text)} | ${esc(r.kokoroOld)} | ${r.match ? '=' : esc(r.kokoroNew)} | ${r.match ? 'yes' : 'NO'} |`));
const raw = result.rows.filter((r) => !r.rawMatch);
console.log(`\nKokoro strings: ${result.rows.filter((r) => r.match).length}/${result.rows.length} identical${OLD_ENGINE ? ' (also checked against the pre-worker kokoro.js)' : ''}; raw eSpeak IPA tokens: ${result.rows.length - raw.length}/${result.rows.length} identical`);
for (const r of raw) console.log('raw differs [' + r.voice + '] ' + r.text + '\n  old: ' + r.rawOld + '\n  new: ' + r.rawNew);
console.log(`long text (${result.longCheck.chars} chars, ${result.longCheck.words} words, one call): raw tokens ${result.longCheck.match ? 'identical' : 'DIFFER'}`);
console.log(`worker start ${result.startMs.toFixed(0)} ms; phonemize all: old ${result.oldMs.toFixed(0)} ms (in-thread), new ${result.newMs.toFixed(0)} ms (worker round trips)`);
if (result.memory) console.log('memory (performance.measureUserAgentSpecificMemory, JS heap incl. ArrayBuffers): old build loaded in the page +' + (result.memory.oldInPageBytes / 1e6).toFixed(1) + ' MB; new worker +' + (result.memory.newTotalDeltaBytes / 1e6).toFixed(1) + ' MB total, ' + (result.memory.newWorkerAttributedBytes / 1e6).toFixed(1) + ' MB attributed to the worker');
if (args.json) await writeFile(String(args.json), JSON.stringify(result, null, 1));
process.exit(result.rows.every((r) => r.match) && result.longCheck.match ? 0 : 1);
