// Finds the accelerated-pack files a recipe refers to. Shared by deploy/build.mjs (local files) and deploy/smoke.mjs (live site).
//
// Accepted recipe shapes (anything else in the JSON is ignored): the tools/pack.mjs format below, and any object that has a 64-hex `sha256` and a numeric
// `bytes` (or `size`) and a location in `url` | `href` | `path` | `file` | `name`. The location is resolved
// against the nearest enclosing object's `base` | `baseUrl` | `baseURL` | `root` | `prefix` string, else against
// the recipe's own URL. Only locations that land on this origin under /packs/ count; Hugging Face files (absolute
// https URLs elsewhere, or paths that resolve outside /packs/) are ignored. An object with a `shards` array stands for
// a whole file and is not itself a file on this origin; its shards are.
const HEX64 = /^[0-9a-f]{64}$/;
const BASE_KEYS = ['base', 'baseUrl', 'baseURL', 'root', 'prefix'];
const LOC_KEYS = ['url', 'href', 'path', 'file', 'name'];

/** @returns {{ path: string, sha256: string, bytes: number, at: string }[]} */
export function packRefs(recipe, recipeUrl, origin = 'https://self.invalid') {
  const out = [];
  // tools/pack.mjs format (P3-A): recipe.packs = { <key>: { id, files: [{ path, bytes, sha256, shards: [{ sha256, bytes }] }] } };
  // each shard is stored content-addressed at /packs/<id>/<sha256>.
  if (recipe && typeof recipe.packs === 'object' && !Array.isArray(recipe.packs)) {
    for (const [key, pack] of Object.entries(recipe.packs)) {
      if (typeof pack?.id !== 'string' || !Array.isArray(pack.files)) continue;
      pack.files.forEach((f, i) => (f.shards ?? []).forEach((s, j) => {
        if (typeof s?.sha256 === 'string' && HEX64.test(s.sha256) && typeof s.bytes === 'number' && !LOC_KEYS.some((k) => typeof s[k] === 'string')) {
          out.push({ path: '/packs/' + pack.id + '/' + s.sha256, sha256: s.sha256, bytes: s.bytes, at: '$.packs.' + key + '.files[' + i + '].shards[' + j + ']' });
        }
      }));
    }
  }
  const visit = (node, base, at) => {
    if (Array.isArray(node)) { node.forEach((v, i) => visit(v, base, at + '[' + i + ']')); return; }
    if (!node || typeof node !== 'object') return;
    const b = BASE_KEYS.map((k) => node[k]).find((v) => typeof v === 'string');
    const here = b !== undefined ? safeUrl(b.endsWith('/') ? b : b + '/', base) ?? base : base;
    const bytes = typeof node.bytes === 'number' ? node.bytes : typeof node.size === 'number' ? node.size : undefined;
    const loc = LOC_KEYS.map((k) => node[k]).find((v) => typeof v === 'string');
    if (typeof node.sha256 === 'string' && HEX64.test(node.sha256.toLowerCase()) && bytes !== undefined && loc && !Array.isArray(node.shards)) {
      const u = safeUrl(loc, here);
      if (u && u.origin === new URL(origin).origin && u.pathname.startsWith('/packs/')) {
        out.push({ path: decodeURIComponent(u.pathname), sha256: node.sha256.toLowerCase(), bytes, at });
      }
    }
    for (const [k, v] of Object.entries(node)) if (v && typeof v === 'object') visit(v, here, at + '.' + k);
  };
  visit(recipe, new URL(recipeUrl, origin), '$');
  return out;
}

function safeUrl(s, base) { try { return new URL(s, base); } catch { return null; } }
