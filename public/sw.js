// Offline support for tts-engine (owned by the engine host, registered by createHost()).
// Network first for the app's own code, falling back to Cache Storage when offline, so a second visit works with no
// network once a model is installed. Model shards (/models/**) are never cached here: the host's store (OPFS) holds them,
// and keeping a second copy would double the disk cost. Runtime files a model needs (ONNX Runtime, phonemizer, engine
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
  if (path.startsWith('/models/') || path.startsWith('/__')) return;
  if (req.headers.has('range')) return;
  e.respondWith(networkFirst(req, req.mode === 'navigate'));
});

async function networkFirst(req, navigate) {
  try {
    const res = await fetch(req);
    if (res.ok && res.type === 'basic' && !(await (await caches.open(RUNTIME)).match(req))) {
      const copy = res.clone();
      caches.open(SHELL).then((c) => c.put(req, copy)).catch(() => {});
    }
    return res;
  } catch (err) {
    const hit = (await caches.match(req)) ?? (navigate ? await caches.match(req, { ignoreSearch: true }) : undefined);
    if (hit) return hit;
    throw err;
  }
}
