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
  downloadBytes: number;      // bytes that install() fetches for activeTier
  installed: boolean;         // all files for activeTier are in local storage and verified
  loaded: boolean;            // in memory and ready to speak
}

export interface InstallProgress {
  modelId: string;
  phase: 'download' | 'verify' | 'done';
  loadedBytes: number;
  totalBytes: number;
}

export interface SpeakRequest {
  model: ModelRef;
  text: string;
  voice?: string;                    // default: the model's first voice
  format?: 'wav' | 'opus' | 'pcm';   // default 'wav'
  seed?: number;                     // same seed + same text => same audio on the same tier
  signal?: AbortSignal;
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
  timings: { totalMs: number; firstAudioMs: number; loadMs: number }; // loadMs = 0 when already loaded
}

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
  loaded: Array<{ model: string; tier: Tier; gpuBytes: number; wasmHeapBytes: number; idleMs: number }>;
  busy: boolean;
}

export type HostEvent =
  | { type: 'install-progress'; progress: InstallProgress }
  | { type: 'state'; model: string; state: 'installing' | 'installed' | 'loading' | 'ready' | 'speaking' | 'unloaded' | 'error'; detail?: string };

export interface TtsHost {
  /** Featured recipes plus everything installed locally. Never downloads model files. */
  listModels(): Promise<ModelInfo[]>;
  /** Look up any Hugging Face repo (metadata only, no weights): can we run it, on which tier, how big, what licence. */
  resolve(ref: ModelRef): Promise<ModelInfo>;
  /** Download and verify every file for the model's active tier into local storage. Idempotent, resumable. */
  install(modelId: string, onProgress?: (p: InstallProgress) => void): Promise<void>;
  uninstall(modelId: string): Promise<void>;
  /** Bring an installed model into memory. speak() calls this itself; exposed so callers can pre-warm. */
  load(modelId: string): Promise<void>;
  /** Free all memory held for a model (GPU buffers, WASM heaps, workers). No id = everything. */
  unload(modelId?: string): Promise<void>;
  /** Installs and loads if needed, then generates. One request at a time; later calls queue. */
  speak(req: SpeakRequest): Promise<SpeakResult>;
  resources(): Promise<Resources>;
  on(listener: (e: HostEvent) => void): () => void;
  readonly version: string;
}

declare global {
  interface Window { ttsEngine: TtsHost }
}
