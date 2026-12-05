// Plain-language text for numbers and engine terms a first-time person would not know.
import type { Tier } from '../contract';

export const mb = (n: number | null | undefined) =>
  n == null ? 'unknown' : n >= 1e9 ? (n / 1e9).toFixed(2) + ' GB' : n >= 1e5 ? (n / 1e6).toFixed(1) + ' MB' : n >= 1e3 ? Math.round(n / 1e3) + ' kB' : n > 0 ? 'under 1 kB' : '0 MB';
export const secs = (ms: number) => (ms < 1000 ? (ms / 1000).toFixed(2) : ms < 60_000 ? (ms / 1000).toFixed(1) : Math.round(ms / 1000)) + ' s';
export const duration = (s: number) => (s < 60 ? Math.ceil(s) + ' s' : Math.ceil(s / 60) + ' min');

const TIER: Record<string, string> = { gpu: 'the GPU (WebGPU)', wasm: 'the CPU', stock: 'the CPU (ONNX Runtime)' };
export const tierName = (t: Tier | string | null | undefined) => (t ? TIER[t] ?? t : 'nothing here');

let names: Intl.DisplayNames | null = null;
export function languages(codes: string[], max = Infinity) {
  let list = codes;
  try { names ??= new Intl.DisplayNames(['en'], { type: 'language' }); list = codes.map((c) => { try { return names!.of(c) ?? c; } catch { return c; } }); } catch { /* codes as they are */ }
  return list.length > max ? list.slice(0, max).join(', ') + ' and ' + (list.length - max) + ' more' : list.join(', ');
}

export type Timings = { totalMs?: number; firstAudioMs?: number; loadMs?: number; reload?: boolean; callMs?: number };
/** "Downloaded and loaded in 24.1 s; generated in 0.5 s." */
export function timingText(t: Timings, downloaded: boolean) {
  const load = t.loadMs ?? 0, gen = Math.max(0, (t.totalMs ?? 0) - load);
  const first = downloaded ? 'Downloaded and loaded in ' + secs(Math.max(load, (t.callMs ?? 0) - gen))
    : t.reload ? 'Reloaded from this device in ' + secs(load) + ' (it had been freed from memory while idle)'
    : load > 0 ? 'Loaded from this device in ' + secs(load)
    : 'Model was already in memory';
  return first + '; generated in ' + secs(gen) + '.';
}
export function speedText(audioMs: number, t: Timings) {
  const gen = Math.max(1, (t.totalMs ?? 0) - (t.loadMs ?? 0));
  const x = audioMs / gen;
  return x >= 1 ? (x >= 10 ? Math.round(x) : x.toFixed(1)) + '× faster than real time' : (1 / x).toFixed(1) + '× slower than real time';
}

// Tool hints are written for agents ("call get_resources", "ids in valid"); people get these instead.
const HINTS: Record<string, string> = {
  invalid_input: 'Use the form owner/name, such as onnx-community/Kokoro-82M-v1.0-ONNX, or paste the model\'s huggingface.co address.',
  unknown_model: 'Check the spelling, and that the repo exists and is public on Hugging Face.',
  unsupported_model: 'Try one of the suggested models.',
  no_supported_tier: 'Try a recent Chrome or Edge, which can run models on the GPU.',
  unknown_voice: 'Pick another voice.',
  host_error: 'Try again. If it keeps failing, try another audio format or model, or reload the page.',
};
export const errText = (e: unknown) => {
  const x = e as { message?: string; code?: string } | undefined;
  const code = x?.code ?? '';
  const message = String(x?.message ?? e ?? 'Something went wrong.');
  return { message, hint: HINTS[code] };
};
