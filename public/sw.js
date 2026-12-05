// Offline support for tts-engine (owned by the engine host, registered by createHost()).
// Network first for the app's own code, falling back to Cache Storage when offline, so a second visit works with no
// network once a model is installed. Model files (from Hugging Face, cross-origin) and pack shards (/packs/**) are never
// cached here: the host's store (OPFS) holds them, and a second copy would double the disk cost. Runtime files a model needs (ONNX Runtime, phonemizer, engine
// modules) are put in the 'tts-engine-runtime' cache by host.install(); this worker serves them from there when offline.
const SHELL = 'tts-engine-shell-v1';
const RUNTIME = 'tts-engine-runtime';
const scope = new URL(self.registration.scope);

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));

self.addEventListener('fetch', (e) => {
  const req = e.request, url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== scope.origin) return;
  const path = url.pathname.slice(scope.pathname.length - 1);
  if (path.startsWith('/packs/') || path.startsWith('/__')) return;
  if (req.headers.has('range')) return;
  e.respondWith(networkFirst(req, req.mode === 'navigate'));
});

async function networkFirst(req, navigate) {
  try {
    const res = await fetch(req);
    if (res.ok && res.type === 'basic') {
      // Keep the offline copy current without rewriting it on every load: a runtime file (cached by host.install) is
      // replaced only when its size changed (new code after a deploy); anything else goes to the shell cache.
      const old = await (await caches.open(RUNTIME)).match(req, { ignoreVary: true });
      const len = res.headers.get('content-length');
      if (!old) { const copy = res.clone(); caches.open(SHELL).then((c) => c.put(req, copy)).catch(() => {}); }
      else if (len && old.headers.get('content-length') !== len) { const copy = res.clone(); caches.open(RUNTIME).then((c) => c.put(req, copy)).catch(() => {}); }
    }
    return res;
  } catch (err) {
    // ignoreVary: a server that sends "Vary: Origin" (vite preview does) would otherwise make a module script request
    // (which carries Origin) miss the copy cached from a plain fetch.
    const hit = (await caches.match(req, { ignoreVary: true })) ?? (navigate ? await caches.match(req, { ignoreSearch: true, ignoreVary: true }) : undefined);
    if (hit) return hit;
    throw err;
  }
}
