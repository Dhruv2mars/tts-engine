// tts-engine: the one interface between the engine host, the UI and the agent layer.
// The host implements TtsHost and exposes it as `window.ttsEngine`.
// The UI and the WebMCP tools are thin callers of this interface and nothing else.
// Change this file only by agreement: three agents build against it in parallel.

/** How a model is executed. A model may offer several; the host picks the best the browser supports. */
export type Tier =
  | 'gpu'    // our own WebGPU runtime (hand-written or compiler-generated plans)
  | 'wasm'   // our batched CPU engine on WASM threads
  | 'stock'; // unmodified onnxruntime-web (default method); works for any ONNX model with an adapter

export interface Voice { id: string; name: string; languages: string[] }

/** A model is named by its Hugging Face repo: "owner/name" or "owner/name@revision". Weights are fetched from
 *  Hugging Face by the browser; this app does not rehost original model files. */
export type ModelRef = string;

export interface ModelInfo {
  id: ModelRef;               // Hugging Face repo id, e.g. "onnx-community/Kokoro-82M-v1.0-ONNX"
  source: { repo: string; revision: string; url: string };
  /** recipe: a curated recipe in this app knows how to run it (and may add accelerated tiers).
   *  generic: no recipe, but the generic loader can run it on the stock tier.
   *  unsupported: cannot run; see unsupportedReason. */
  support: "recipe" | "generic" | "unsupported";
  unsupportedReason?: string;
  name: string;
  description: string;
  languages: string[];        // BCP 47, e.g. ["en", "hi"]
  voices: Voice[];
  sampleRate: number;
  license: { name: string; url: string; attribution: string }; // from the model card
  tiers: Tier[];              // tiers this model ships, best first
  activeTier: Tier | null;    // tier this browser will use (null if none is supported)
  downloadBytes: number;      // bytes install() still has to fetch for activeTier: model files and runtime code not stored yet
  installed: boolean;         // all files for activeTier are in local storage and verified
  loaded: boolean;            // in memory and ready to speak
  /** Why activeTier is not the model's best tier this session, e.g. "pack ... is unreachable; falling back from gpu to wasm". */
  tierNote?: string;
  /** Set when the ref named a different repo that this app maps to this one, e.g. "hexgrad/Kokoro-82M" (PyTorch weights)
   *  resolves to its ONNX export "onnx-community/Kokoro-82M-v1.0-ONNX". id is the repo actually used; aliasNote says why. */
  resolvedFrom?: ModelRef;
  aliasNote?: string;
}

export interface InstallProgress {
  modelId: string;
  phase: 'download' | 'verify' | 'done';
  loadedBytes: number;
  /** Everything install() fetches for the active tier: model files plus the runtime code they need (ModelInfo.downloadBytes
   *  of a model with nothing stored yet). Files already stored count as loaded. */
  totalBytes: number;
}

export interface SpeakRequest {
  model: ModelRef;
  text: string;
  voice?: string;                    // default: the model's first voice
  format?: 'wav' | 'opus' | 'pcm';   // default 'wav'
  seed?: number;                     // same seed + same text => same audio on the same tier
  /** BCP 47 language of the text, one of the model's languages (multilingual models such as Supertonic use it to pick
   *  the language tag). Default: the model decides (detects from the text, or its first language). */
  language?: string;
  /** Release the model this long (ms) after its last request: its worker, GPU buffers and WASM heaps are freed and the
   *  next request reloads it from local storage (no download). Default: the host's releaseAfterMs, 5000. 0 = keep it loaded
   *  until unload(). Sticky: applies to this model from this request on. */
  releaseAfterMs?: number;
  /** Cancels this request. If the request is downloading the model, the download stops once no other caller is waiting
   *  for it; the files and partial files stay in local storage and the next install resumes from them. */
  signal?: AbortSignal;
}

export interface ResourcesOptions {
  /** fast (default): returns in milliseconds; memory.agentBytes is null. full: also waits for
   *  performance.measureUserAgentSpecificMemory(), which can take several seconds (up to 8). */
  detail?: 'fast' | 'full';
  /** Old switch: true is detail 'full'. */
  agentMemory?: boolean;
}

export interface LoadOptions {
  /** Same as SpeakRequest.releaseAfterMs. */
  releaseAfterMs?: number;
  /** Cancels a download this load started (see InstallOptions.signal); loading itself is not interrupted. */
  signal?: AbortSignal;
}

export interface InstallOptions {
  /** Cancels this caller's wait. Several callers can wait for one install of a model; the download stops when every one
   *  of them has aborted. Finished files and the partial file stay in local storage, and the next install resumes. */
  signal?: AbortSignal;
  onProgress?: (p: InstallProgress) => void;
}

export interface SpeakResult {
  blob: Blob;                 // encoded audio
  mimeType: string;
  sampleRate: number;
  durationMs: number;         // audio duration
  bytes: number;
  sha256: string;             // hex, of the blob bytes
  model: string;
  voice: string;
  tier: Tier;
  /** loadMs = 0 when the model was already loaded. reload = true when this request reloaded a model the host had released
   *  after idle (loadMs is then the price of the release policy). */
  timings: { totalMs: number; firstAudioMs: number; loadMs: number; reload: boolean };
}

/** loaded: in memory, ready to speak. released: freed after idle; reloads from local storage on the next request. */
export type ModelState = 'loaded' | 'released';

/** Everything the page is costing the machine right now. Fields the browser cannot report are null. */
export interface Resources {
  backend: { webgpu: boolean; adapter: string | null; crossOriginIsolated: boolean; threads: number };
  memory: {
    gpuBytes: number;                 // GPU buffers we allocated (weights, state, scratch)
    wasmHeapBytes: number;            // sum of WASM heaps across workers
    jsHeapBytes: number | null;       // performance.memory, if available
    agentBytes: number | null;        // performance.measureUserAgentSpecificMemory(), if available
  };
  storage: { usedBytes: number; quotaBytes: number; perModel: Record<string, number> };
  /** Models loaded this session. state "loaded": in memory. state "released": installed, freed after releaseAfterMs of idle
   *  (gpuBytes and wasmHeapBytes are 0); the next request reloads it from local storage in about loadMs. unload() forgets it. */
  loaded: Array<{ model: string; tier: Tier; state: ModelState; gpuBytes: number; wasmHeapBytes: number; idleMs: number;
    releaseAfterMs: number; loadMs: number }>;
  busy: boolean;
}

export type HostEvent =
  | { type: 'install-progress'; progress: InstallProgress }
  | { type: 'state'; model: string; state: 'installing' | 'installed' | 'loading' | 'ready' | 'speaking' | 'released' | 'unloaded' | 'error'; detail?: string };

export interface TtsHost {
  /** Featured recipes plus everything installed locally. Never downloads model files. */
  listModels(): Promise<ModelInfo[]>;
  /** Look up any Hugging Face repo (metadata only, no weights): can we run it, on which tier, how big, what licence. */
  resolve(ref: ModelRef): Promise<ModelInfo>;
  /** Download and verify every file for the model's active tier into local storage. Idempotent, resumable, cancellable
   *  (options.signal; rejects with an AbortError). The second argument may also be an onProgress function. */
  install(modelId: string, options?: InstallOptions | ((p: InstallProgress) => void)): Promise<void>;
  uninstall(modelId: string): Promise<void>;
  /** Bring an installed model into memory. speak() calls this itself; exposed so callers can pre-warm. */
  load(modelId: string, options?: LoadOptions): Promise<void>;
  /** Free all memory held for a model (GPU buffers, WASM heaps, workers). No id = everything. */
  unload(modelId?: string): Promise<void>;
  /** Installs and loads if needed, then generates. One request at a time; later calls queue. */
  speak(req: SpeakRequest): Promise<SpeakResult>;
  /** Fast by default (memory.agentBytes null); { detail: 'full' } adds measureUserAgentSpecificMemory, which takes seconds. */
  resources(options?: ResourcesOptions): Promise<Resources>;
  on(listener: (e: HostEvent) => void): () => void;
  readonly version: string;
}

declare global {
  interface Window { ttsEngine: TtsHost }
}
