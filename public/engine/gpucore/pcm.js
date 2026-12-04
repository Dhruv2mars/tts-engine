// gpucore/pcm: assembles PCM for S parallel streams that arrive in blocks of F frames (all streams per block),
// trims each stream to its final frame count and concatenates streams in order. Model-agnostic (samplesPerFrame given).
export class PcmAssembler {
  constructor({ streams, samplesPerFrame, capacityFrames = 64, t0 = performance.now() }) {
    this.S = streams; this.spf = samplesPerFrame; this.t0 = t0; this.firstAt = null;
    this.data = Array.from({ length: streams }, () => new Float32Array(capacityFrames * samplesPerFrame));
    this.frames = new Array(streams).fill(0);
    this.copyMs = 0;
  }

  grow(s, frames) {
    const need = frames * this.spf;
    if (this.data[s].length >= need) return;
    const bigger = new Float32Array(Math.max(need, this.data[s].length * 2));
    bigger.set(this.data[s]);
    this.data[s] = bigger;
  }

  /** block: Float32Array laid out [stream][frames * spf]; covers frames [frame0, frame0 + frames) of every stream. */
  addBlock(frame0, frames, block, blockOffset = 0) {
    const t = performance.now(), n = frames * this.spf;
    for (let s = 0; s < this.S; s++) {
      this.grow(s, frame0 + frames);
      this.data[s].set(block.subarray(blockOffset + s * n, blockOffset + (s + 1) * n), frame0 * this.spf);
      this.frames[s] = Math.max(this.frames[s], frame0 + frames);
    }
    if (this.firstAt === null) this.firstAt = performance.now();
    this.copyMs += performance.now() - t;
  }

  /** framesPerStream[i]: final frame count of stream i (must already be covered). Returns one Float32Array. */
  finish(framesPerStream, { checkFinite = true } = {}) {
    const t = performance.now();
    const total = framesPerStream.reduce((a, f) => a + f, 0) * this.spf;
    const out = new Float32Array(total);
    let off = 0;
    framesPerStream.forEach((f, s) => {
      if (f > this.frames[s]) throw new Error('stream ' + s + ': ' + f + ' frames requested, ' + this.frames[s] + ' decoded');
      out.set(this.data[s].subarray(0, f * this.spf), off);
      off += f * this.spf;
    });
    if (checkFinite) for (let i = 0; i < out.length; i++) if (!Number.isFinite(out[i])) throw new Error('non-finite audio');
    this.copyMs += performance.now() - t;
    return out;
  }
}
