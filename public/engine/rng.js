// Philox4x32-10. Each Gaussian pair has its own counter, even when chunks
// or steps are evaluated concurrently or in a different order.
const PHILOX_M0 = 0xd2511f53n, PHILOX_M1 = 0xcd9e8d57n;
const MASK = 0xffffffffn;

function counter(seed, chunkIndex, step, purpose, pair) {
  let [a, b, c, d] = [pair, step, chunkIndex, purpose].map((x) => x >>> 0);
  let k0 = seed >>> 0, k1 = 0;
  for (let round = 0; round < 10; round++) {
    const p0 = PHILOX_M0 * BigInt(a), p1 = PHILOX_M1 * BigInt(c);
    [a, b, c, d] = [
      (Number(p1 >> 32n) ^ b ^ k0) >>> 0, Number(p1 & MASK),
      (Number(p0 >> 32n) ^ d ^ k1) >>> 0, Number(p0 & MASK),
    ];
    k0 = (k0 + 0x9e3779b9) >>> 0;
    k1 = (k1 + 0xbb67ae85) >>> 0;
  }
  return [a, b];
}

export const FLOW_NOISE = 0;
export const PREFILL_NOISE = 1;

export function gaussianNoise(seed, chunkIndex, step, purpose, length, std) {
  const result = new Float32Array(length);
  for (let i = 0; i < length; i += 2) {
    const [a, b] = counter(seed, chunkIndex, step, purpose, i / 2);
    const radius = Math.sqrt(-2 * Math.log((a + 0.5) / 2 ** 32)) * std;
    const angle = 2 * Math.PI * ((b + 0.5) / 2 ** 32);
    result[i] = radius * Math.cos(angle);
    if (i + 1 < length) result[i + 1] = radius * Math.sin(angle);
  }
  return result;
}
