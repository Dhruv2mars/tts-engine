// Teacher-forced gate (tier A), copied from the prototype's app/bench/lib/teacher.mjs (compareTrace, relative, snr).
// References: the prototype's out/climb/teacher-v2/seed-<seed>.json.gz (+ .f32 PCM), read-only.
const DIR = (process.env.PROTO_APP ?? (() => { throw new Error('set PROTO_APP to the prototype app directory (the Phase 2 scratch app/)'); })()) + '/../out/climb/teacher-v2/';
const threshold = 1e-3;
const snrThreshold = 40;
export const SEEDS = [1051, 2047, 3089];

export async function loadCase(seed) {
  const item = JSON.parse(new TextDecoder().decode(Bun.gunzipSync(await Bun.file(DIR + 'seed-' + seed + '.json.gz').arrayBuffer())));
  return { ...item, pcm: Buffer.from(await Bun.file(DIR + 'seed-' + seed + '.f32').arrayBuffer()) };
}

function relative(a, b, length) {
  if (a?.length !== length || b?.length !== length) return Infinity;
  let scale = 0, error = 0;
  for (let i = 0; i < a.length; i++) {
    if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) return Infinity;
    scale = Math.max(scale, Math.abs(a[i]));
    error = Math.max(error, Math.abs(b[i] - a[i]));
  }
  return error === 0 ? 0 : scale === 0 ? Infinity : error / scale;
}

function snr(a, b, start, count) {
  let signal = 0, error = 0;
  for (let i = start; i < start + count; i++) {
    const x = a.readFloatLE(i * 4), y = b.readFloatLE(i * 4);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return -Infinity;
    signal += x * x;
    error += (x - y) ** 2;
  }
  return error === 0 ? Infinity : 10 * Math.log10(signal / error);
}

export function compareTrace(reference, candidate) {
  const { trace, pcm } = reference;
  const observed = candidate.trace;
  if (trace.version !== 1 || observed?.version !== 1 || trace.chunks.length !== observed.chunks?.length) {
    return { verdict: 'FAIL', reason: 'trace version or chunk count mismatch' };
  }
  const frames = trace.chunks.reduce((sum, c) => sum + c.stopFrame, 0);
  if (pcm.length !== frames * 1920 * 4 || candidate.pcm?.length !== pcm.length) {
    return { verdict: 'FAIL', reason: 'invalid reference or candidate PCM length' };
  }
  let offset = 0, steps = 0;
  const worst = { conditioning: { relative: 0 }, eosLogit: { relative: 0 }, latent: { relative: 0 } };
  const failedSteps = { conditioning: 0, eosLogit: 0, latent: 0 };
  const chunks = trace.chunks.map((ref, chunk) => {
    const got = observed.chunks[chunk];
    const equalTokens = Array.isArray(got.tokenIds) && ref.tokenIds.length === got.tokenIds.length &&
      ref.tokenIds.every((id, i) => id === got.tokenIds[i]);
    const equalStops = Number.isInteger(ref.stopFrame) && ref.stopFrame > 0 && ref.stopFrame === got.stopFrame;
    const equalSteps = ref.steps.length === ref.stopFrame + 1 && ref.steps.length === got.steps?.length;
    if (equalSteps) {
      ref.steps.forEach((item, step) => {
        const actual = got.steps[step];
        const errors = {
          conditioning: relative(item.conditioning, actual?.conditioning, 1024),
          eosLogit: relative([item.eosLogit], [actual?.eosLogit], 1),
          latent: relative(item.latent, actual?.latent, 32),
        };
        for (const [field, error] of Object.entries(errors)) {
          if (error > worst[field].relative) worst[field] = { relative: error, chunk, step };
          if (error > threshold) failedSteps[field]++;
        }
        steps++;
      });
    }
    const count = ref.stopFrame * 1920;
    const db = snr(pcm, candidate.pcm, offset, count);
    offset += count;
    return { equalTokens, equalStops, equalSteps, expectedStop: ref.stopFrame, actualStop: got.stopFrame,
      snrDb: Number.isFinite(db) ? db : String(db), pass: equalTokens && equalStops && equalSteps && db >= snrThreshold };
  });
  const pass = chunks.every((chunk) => chunk.pass) && Object.values(failedSteps).every((n) => n === 0);
  for (const field of Object.values(worst)) if (!Number.isFinite(field.relative)) field.relative = String(field.relative);
  return { verdict: pass ? 'PASS' : 'FAIL', relativeThreshold: threshold, snrThresholdDb: snrThreshold,
    steps, worst, failedSteps, chunks };
}

