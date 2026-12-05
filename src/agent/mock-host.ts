// Mock TtsHost (?mock=1): implements src/contract.d.ts with a synthetic tone so the UI and agent layer can be built
// and tested without model files. Rules for resolve(): featured ids and "*-onnx" repos run; "missing/*" does not exist;
// anything else is an existing repo this app cannot run. Formats: wav and pcm.
import type { HostEvent, ModelInfo, Resources, SpeakRequest, SpeakResult, Tier, TtsHost } from '../contract';

const FEATURED = 'mock/tone-tts';
const BASE = {
  description: 'Synthetic tone, one beep per word. For testing the agent layer.', languages: ['en'],
  voices: [{ id: 'low', name: 'Low (220 Hz)', languages: ['en'] }, { id: 'high', name: 'High (440 Hz)', languages: ['en'] }],
  sampleRate: 24000, license: { name: 'CC0-1.0', url: 'https://creativecommons.org/publicdomain/zero/1.0/', attribution: 'Generated in the page; no model.' },
  downloadBytes: 4_000_000,
};
const KEY = 'tts-mock-installed';
const FREQ: Record<string, number> = { low: 220, high: 440 };

const hex = async (b: Uint8Array) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', b as BufferSource))].map((x) => x.toString(16).padStart(2, '0')).join('');

function wav(pcm: Int16Array, rate: number) {
  const buf = new ArrayBuffer(44 + pcm.byteLength), v = new DataView(buf);
  const str = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + pcm.byteLength, true); str(8, 'WAVE'); str(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true);
  v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, 'data'); v.setUint32(40, pcm.byteLength, true);
  new Int16Array(buf, 44).set(pcm);
  return new Uint8Array(buf);
}

export function createHost(): TtsHost {
  const installed = new Set<string>(JSON.parse(localStorage.getItem(KEY) ?? '[]'));
  const loaded = new Map<string, { at: number; heap: ArrayBuffer | null; releaseAfterMs: number; timer: ReturnType<typeof setTimeout> | null }>();
  const policy = new Map<string, number>();
  const arm = (id: string) => {
    const l = loaded.get(id); if (!l || !l.heap) return;
    if (l.timer) clearTimeout(l.timer);
    l.at = performance.now();
    l.timer = l.releaseAfterMs > 0 ? setTimeout(() => { l.heap = null; l.timer = null; emit({ type: 'state', model: id, state: 'released' }); }, l.releaseAfterMs) : null;
  };
  const listeners = new Set<(e: HostEvent) => void>();
  const emit = (e: HostEvent) => { for (const l of listeners) l(e); };
  const save = () => localStorage.setItem(KEY, JSON.stringify([...installed]));
  let queue: Promise<unknown> = Promise.resolve();
  let busy = false;
  const gpuP: Promise<boolean> = (navigator as any).gpu?.requestAdapter().then((a: unknown) => !!a, () => false) ?? Promise.resolve(false);

  async function info(ref: string): Promise<ModelInfo> {
    const [repo, revision = 'main'] = ref.split('@');
    const gpu = await gpuP;
    const source = { repo, revision, url: 'https://huggingface.co/' + repo };
    const state = { installed: installed.has(repo), loaded: !!loaded.get(repo)?.heap };
    if (repo === FEATURED) {
      const tiers: Tier[] = ['gpu', 'wasm'];
      return { id: repo, source, support: 'recipe', name: 'Mock tone', ...BASE, tiers, activeTier: gpu ? 'gpu' : 'wasm', ...state };
    }
    if (repo.startsWith('missing/')) throw new Error('HTTP 404: repository not found');
    if (/-onnx$/i.test(repo)) return { id: repo, source, support: 'generic', name: repo.split('/')[1], ...BASE, tiers: ['stock'], activeTier: 'stock', ...state };
    return { id: repo, source, support: 'unsupported', unsupportedReason: 'the repo has PyTorch weights only and no ONNX export, and this app runs ONNX models',
      name: repo.split('/')[1], ...BASE, voices: [], tiers: [], activeTier: null, downloadBytes: 0, installed: false, loaded: false };
  }

  const host: TtsHost = {
    version: 'mock-0.2',
    async listModels() { return Promise.all([...new Set([FEATURED, ...installed])].map(info)); },
    resolve: (ref) => info(ref),
    async install(id, o) {
      const { signal, onProgress } = typeof o === 'function' ? { signal: undefined, onProgress: o } : (o ?? {});
      const m = await info(id);
      if (!m.activeTier) throw new Error(id + ' cannot run here');
      const total = m.downloadBytes;
      if (installed.has(m.id)) { onProgress?.({ modelId: m.id, phase: 'done', loadedBytes: total, totalBytes: total }); return; }
      emit({ type: 'state', model: m.id, state: 'installing' });
      for (let i = 0; i <= 4; i++) {
        if (signal?.aborted) { emit({ type: 'state', model: m.id, state: 'error', detail: 'cancelled' }); throw new DOMException('aborted', 'AbortError'); }
        const p = { modelId: m.id, phase: 'download' as const, loadedBytes: (total * i) / 4, totalBytes: total };
        onProgress?.(p); emit({ type: 'install-progress', progress: p });
        await new Promise((r) => setTimeout(r, 60));
      }
      const done = { modelId: m.id, phase: 'done' as const, loadedBytes: total, totalBytes: total };
      onProgress?.(done); emit({ type: 'install-progress', progress: done });
      installed.add(m.id); save();
      emit({ type: 'state', model: m.id, state: 'installed' });
    },
    async uninstall(id) { const l = loaded.get(id); if (l?.timer) clearTimeout(l.timer); loaded.delete(id); installed.delete(id); save(); emit({ type: 'state', model: id, state: 'unloaded' }); },
    async load(id, o) {
      if (o?.releaseAfterMs !== undefined) policy.set(id, o.releaseAfterMs);
      if (!installed.has(id)) await host.install(id, { signal: o?.signal });
      const ms = policy.get(id) ?? 5000;
      const l = loaded.get(id);
      if (!l?.heap) {
        emit({ type: 'state', model: id, state: 'loading' });
        await new Promise((r) => setTimeout(r, 30));
        loaded.set(id, { at: performance.now(), heap: new ArrayBuffer(8 << 20), releaseAfterMs: ms, timer: null });
      } else l.releaseAfterMs = ms;
      arm(id);
      emit({ type: 'state', model: id, state: 'ready' });
    },
    async unload(id) {
      for (const [k, l] of [...loaded]) if (!id || k === id) { if (l.timer) clearTimeout(l.timer); loaded.delete(k); emit({ type: 'state', model: k, state: 'unloaded' }); }
    },
    speak(req: SpeakRequest) {
      const run = async (): Promise<SpeakResult> => {
        const m = await info(req.model);
        const voice = req.voice ?? m.voices[0]?.id;
        if (!m.voices.some((v) => v.id === voice)) throw new Error('unknown voice ' + voice);
        const format = req.format ?? 'wav';
        if (format === 'opus') throw new Error('the mock host encodes wav and pcm only');
        const t0 = performance.now();
        const wasLoaded = !!loaded.get(m.id)?.heap, wasReleased = loaded.has(m.id) && !wasLoaded;
        await host.load(m.id, { ...(req.releaseAfterMs === undefined ? {} : { releaseAfterMs: req.releaseAfterMs }), signal: req.signal });
        const lm = loaded.get(m.id)!;
        if (lm.timer) { clearTimeout(lm.timer); lm.timer = null; }
        const loadMs = wasLoaded ? 0 : performance.now() - t0;
        busy = true; emit({ type: 'state', model: m.id, state: 'speaking' });
        try {
          const words = req.text.trim().split(/\s+/);
          const rate = m.sampleRate, wordLen = Math.round(rate * 0.28), gap = Math.round(rate * 0.07);
          const pcm = new Int16Array(words.length * (wordLen + gap));
          let s = (req.seed ?? 1) >>> 0 || 1;
          const f = FREQ[voice] ?? 330;
          for (let w = 0; w < words.length; w++) {
            if (req.signal?.aborted) throw new DOMException('aborted', 'AbortError');
            const base = w * (wordLen + gap), fw = f * (1 + (words[w].length % 5) * 0.06);
            for (let i = 0; i < wordLen; i++) {
              s ^= s << 13; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
              pcm[base + i] = Math.round(9000 * Math.sin((Math.PI * i) / wordLen) * Math.sin((2 * Math.PI * fw * i) / rate) + (s / 4294967296 - 0.5) * 300);
            }
            if (w % 64 === 63) await new Promise((r) => setTimeout(r, 0));
          }
          const bytes = format === 'pcm' ? new Uint8Array(pcm.buffer) : wav(pcm, rate);
          const mimeType = format === 'pcm' ? 'audio/L16;rate=' + rate + ';channels=1' : 'audio/wav';
          const totalMs = performance.now() - t0;
          arm(m.id);
          return { blob: new Blob([bytes as BlobPart], { type: mimeType }), mimeType, sampleRate: rate, durationMs: (pcm.length / rate) * 1000,
            bytes: bytes.length, sha256: await hex(bytes), model: m.id, voice, tier: m.activeTier!, timings: { totalMs, firstAudioMs: Math.min(totalMs, loadMs + 5), loadMs, reload: wasReleased } };
        } finally { busy = false; emit({ type: 'state', model: m.id, state: 'ready' }); }
      };
      const p = queue.then(run, run);
      queue = p.catch(() => {});
      return p;
    },
    async resources(): Promise<Resources> {
      const est = await navigator.storage?.estimate?.().catch(() => null);
      const perModel = Object.fromEntries([...installed].map((id) => [id, BASE.downloadBytes]));
      const now = performance.now();
      const gpu = await gpuP;
      const rows = [...loaded].map(([model, l]) => ({ model, tier: (gpu ? 'gpu' : 'wasm') as Tier, state: (l.heap ? 'loaded' : 'released') as 'loaded' | 'released', gpuBytes: 0,
        wasmHeapBytes: l.heap?.byteLength ?? 0, idleMs: Math.round(now - l.at), releaseAfterMs: l.releaseAfterMs, loadMs: 30 }));
      return {
        backend: { webgpu: gpu, adapter: null, crossOriginIsolated: self.crossOriginIsolated, threads: navigator.hardwareConcurrency },
        memory: { gpuBytes: 0, wasmHeapBytes: rows.reduce((a, r) => a + r.wasmHeapBytes, 0), jsHeapBytes: (performance as any).memory?.usedJSHeapSize ?? null, agentBytes: null },
        storage: { usedBytes: Object.values(perModel).reduce((a, b) => a + b, 0), quotaBytes: est?.quota ?? 0, perModel },
        loaded: rows, busy,
      };
    },
    on(l) { listeners.add(l); return () => { listeners.delete(l); }; },
  };
  return host;
}
