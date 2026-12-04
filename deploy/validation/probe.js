// Platform probe for the validation deploy. Result: window.__validation (and the page text).
const hex = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
const digest = async (buf) => hex(await crypto.subtle.digest('SHA-256', buf));
const pick = (res, names) => Object.fromEntries(names.map((n) => [n, res.headers.get(n)]));
const H = ['content-type', 'content-length', 'cache-control', 'cross-origin-resource-policy', 'cross-origin-embedder-policy', 'accept-ranges', 'content-range', 'etag', 'cf-cache-status'];

async function probe() {
  const r = { checks: {} };
  const check = (name, ok, detail) => { r.checks[name] = { ok: !!ok, ...(detail === undefined ? {} : { detail }) }; };

  check('crossOriginIsolated', self.crossOriginIsolated === true, self.crossOriginIsolated);
  check('SharedArrayBuffer', typeof SharedArrayBuffer === 'function');
  r.measureUserAgentSpecificMemory = typeof performance.measureUserAgentSpecificMemory === 'function';
  r.webmcp = { documentModelContext: 'modelContext' in document, navigatorModelContext: 'modelContext' in navigator };

  try {
    const adapter = await navigator.gpu?.requestAdapter();
    r.webgpu = adapter ? { available: true, vendor: adapter.info?.vendor, architecture: adapter.info?.architecture,
      description: adapter.info?.description, isFallbackAdapter: adapter.info?.isFallbackAdapter, subgroups: adapter.features.has('subgroups'),
      maxBufferSize: adapter.limits.maxBufferSize, maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize } : { available: false, api: 'gpu' in navigator };
  } catch (e) { r.webgpu = { available: false, error: String(e) }; }

  try {
    const root = await navigator.storage.getDirectory();
    const fh = await root.getFileHandle('tts-engine-probe.txt', { create: true });
    const w = await fh.createWritable(); await w.write('ok'); await w.close();
    const back = await (await fh.getFile()).text();
    await root.removeEntry('tts-engine-probe.txt');
    const est = await navigator.storage.estimate();
    check('opfs', back === 'ok', { quotaMiB: Math.round(est.quota / 2 ** 20) });
  } catch (e) { check('opfs', false, String(e)); }

  const reg = await fetch('/registry.json').then((x) => x.json());
  const tier = reg.models[0].tiers[0], shard = tier.files[0].shards[0];
  const url = '/' + tier.base + shard.name;
  r.shard = { url, bytes: shard.bytes, sha256: shard.sha256 };

  const t0 = performance.now();
  const full = await fetch(url + '?sha256=' + shard.sha256);
  const body = await full.arrayBuffer();
  r.shard.downloadMs = Math.round(performance.now() - t0);
  r.shard.headers = pick(full, H);
  check('shard status 200', full.status === 200, full.status);
  check('shard length', body.byteLength === shard.bytes, body.byteLength);
  check('shard sha256', (await digest(body)) === shard.sha256);
  check('shard immutable with ?sha256', /immutable/.test(full.headers.get('cache-control') ?? '') && /max-age=31536000/.test(full.headers.get('cache-control') ?? ''), full.headers.get('cache-control'));
  check('shard corp', full.headers.get('cross-origin-resource-policy') === 'same-origin');

  const plain = await fetch(url, { method: 'HEAD' });
  check('shard without hash revalidates', /max-age=0/.test(plain.headers.get('cache-control') ?? ''), plain.headers.get('cache-control'));

  const rg = await fetch(url, { headers: { Range: 'bytes=1000-1999' } });
  const rgBody = new Uint8Array(await rg.arrayBuffer());
  check('range 206', rg.status === 206, { status: rg.status, contentRange: rg.headers.get('content-range') });
  check('range bytes', rgBody.length === 1000 && rgBody.every((b, i) => b === new Uint8Array(body)[1000 + i]));
  const sfx = await fetch(url, { headers: { Range: 'bytes=-100' } });
  const sfxBody = new Uint8Array(await sfx.arrayBuffer());
  check('suffix range', sfx.status === 206 && sfxBody.length === 100 && sfxBody.every((b, i) => b === new Uint8Array(body)[body.byteLength - 100 + i]),
    sfx.headers.get('content-range'));
  const bad = await fetch(url, { headers: { Range: 'bytes=' + (shard.bytes + 10) + '-' } });
  check('unsatisfiable range 416', bad.status === 416, bad.status);
  const wrong = await fetch(url + '?sha256=' + '0'.repeat(64));
  check('stale hash 409', wrong.status === 409, wrong.status);

  const page = await fetch('/', { method: 'HEAD' });
  r.pageHeaders = pick(page, ['cache-control', 'cross-origin-opener-policy', 'cross-origin-embedder-policy', 'origin-trial']);
  check('page no-cache', page.headers.get('cache-control') === 'no-cache', page.headers.get('cache-control'));

  r.pass = Object.values(r.checks).every((c) => c.ok);
  return r;
}

const status = document.getElementById('status');
window.__validation = probe().catch((e) => ({ pass: false, error: String(e?.stack ?? e) })).then((r) => {
  document.getElementById('out').textContent = JSON.stringify(r, null, 2);
  status.textContent = r.pass ? 'PASS' : 'FAIL';
  status.className = r.pass ? 'pass' : 'fail';
  window.__validationResult = r;
  return r;
});
