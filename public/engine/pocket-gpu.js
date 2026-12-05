// indus-pocket-gpu: Indus Pocket TTS (Inaya) fully on WebGPU, no ONNX Runtime. One GPUDevice + queue (gpucore) runs
// the hand-written WGSL autoregressive loop (pocket-gpu/loop.js) and the WGSL Mimi decoder (pocket-gpu/mimi.js).
// This file is the model adapter: text front-end, voice cache, lane setup, stop rule, teacher forcing and the
// loop/decoder schedule. Generic pieces (device, pipelines, submit pacing, staging readback, PCM assembly, verified
// weight loading) live in engine/gpucore/ and know nothing about this model. Contract: models/inaya-v2/INFERENCE.md.
import { Gpu } from './gpucore/device.js';
import { Pipelines } from './gpucore/pipelines.js';
import { StagingRing } from './gpucore/staging.js';
import { SubmitPacer } from './gpucore/pacer.js';
import { PcmAssembler } from './gpucore/pcm.js';
import { loadVerified, uploadPack, uploadPackStream, uploadStream, upload, tensorView, release, StagedWriter } from './gpucore/weights.js';
import { SentencePieceBPE, readSafetensors, chunkText, hasDigits } from './text.js';
import { PocketLoop, noiseInto, VOICE, DIM, LAT, H, HD, TMAX, MAXS, CAP } from './pocket-gpu/loop.js';
import { MimiDecoder, SPF } from './pocket-gpu/mimi.js';

const SR = 24000, PAD_ID = 4000, EOS = -4, TAIL = 3, MAX_LANES = 16;
const budgetFor = (T) => Math.min(250, Math.max(75, 8 * T + 50));
// KV slots per lane sized to the request: voice prefix + text (bucketed at 32 tokens) + up to KV_STEPS frames. Measured
// speech runs about 2.0 to 2.5 frames per token (at most 73 frames for a 32-token chunk on the frozen seeds), so 128 steps
// is rarely exceeded; when a lane is still talking at the cap the group reruns with the full cache (same output, slower).
// opts.kv 'full' restores the old fixed 416-slot cache.
const KV_STEPS = 128;
const capFor = (Tmax, o = {}) => (o.kv === 'full' ? CAP : VOICE + (Tmax <= 32 ? 32 : TMAX) + (o.kvSteps ?? KV_STEPS) + 4 + 4);
const DIR = 'inaya-gpu';
const FILES = ['loop.json', 'loop.bin', 'text-lut.bin', 'mimi.json', 'mimi.bin', 'tokenizer.model', 'inaya.safetensors', 'bundle.json'];
const LIMITS = ['maxBufferSize', 'maxStorageBufferBindingSize', 'maxStorageBuffersPerShaderStage', 'maxComputeWorkgroupStorageSize', 'maxComputeInvocationsPerWorkgroup'];

export class PocketGpuEngine {
  id = 'indus-pocket-gpu';
  sampleRate = SR;
  voices = ['inaya'];
  loadKeys = ['verify'];
  jobSeq = 0;

  /** Throws (before fetching weights) when WebGPU or a required feature is missing; the host then falls back. */
  /** source (optional, the engine host's store): { bytes(name) -> Uint8Array, chunks(name) -> async iterable of { offset, data } }.
   *  With a source, weights stream shard by shard into GPU buffers and are never whole on the host; files were verified at install. */
  async init({ loadBytes, source = null, opts = {}, onProgress = () => {} }) {
    const t0 = performance.now();
    this.gpu = await Gpu.open({ required: ['subgroups'], optional: ['timestamp-query'], limits: LIMITS });
    const tDev = performance.now();
    onProgress('fetching GPU weights');
    const gpu = this.gpu, mode = opts.upload === 'map' ? 'map' : 'write', json = (b) => JSON.parse(new TextDecoder().decode(b));
    this.pipes = new Pipelines(gpu);
    this.staging = new StagingRing(gpu);
    // one file at a time: fetch, verify, upload, then free the host copy before the next large file arrives
    let loopIndex, W, loopFreqs, mimiLayout, mimiW, mimiFreqs;
    const L = source ? await (async () => {
      const ts = performance.now();
      loopIndex = json(await source.bytes('loop.json'));
      mimiLayout = json(await source.bytes('mimi.json'));
      // opts.upload 'staged' (default with a source): own MAP_WRITE ring; 'write': queue.writeBuffer (the old path)
      const writer = opts.upload === 'write' ? null : new StagedWriter(gpu);
      const lp = await uploadPackStream(gpu, loopIndex, source.chunks('loop.bin'), { capture: ['rope.freqs'], writer });
      W = lp.buffers;
      const rf = lp.captured['rope.freqs'];
      loopFreqs = new Float32Array(rf.buffer, rf.byteOffset, rf.byteLength / 4);
      const mo = mimiLayout.rope_freqs.offset * 4;
      const mu = await uploadStream(gpu, source.chunks('mimi.bin'), source.size('mimi.bin'), 0x80 | 0x8, 'mimi.W', [[mo, 128]], writer);
      await writer?.destroy();
      mimiW = mu.buffer;
      mimiFreqs = new Float32Array(mu.captured[0].buffer);
      const files = {};
      // opts.lut 'rows' + source.rows(name): token embeddings are read row by row from storage at request time (4 KiB per
      // token) instead of keeping the 16 MB table on the host for the engine's lifetime.
      const rowsLut = opts.lut === 'rows' && typeof source.rows === 'function';
      if (rowsLut) this.lutRows = await source.rows('text-lut.bin');
      for (const n of [...(rowsLut ? [] : ['text-lut.bin']), 'tokenizer.model', 'inaya.safetensors', 'bundle.json']) files[n] = await source.bytes(n);
      await gpu.queue.onSubmittedWorkDone();
      const ms = performance.now() - ts;
      return { files, fetchMs: ms, verifyMs: 0, consumeMs: 0, bytes: FILES.reduce((a, n) => a + source.size(n), 0), totalMs: ms };
    })() : await loadVerified(loadBytes, DIR, FILES, { verify: opts.verify !== false, consume: async (name, b) => {
      if (name === 'loop.json') { loopIndex = json(b); return null; }
      if (name === 'mimi.json') { mimiLayout = json(b); return null; }
      if (name === 'loop.bin') {
        W = uploadPack(gpu, loopIndex, b, { mode });
        loopFreqs = Float32Array.from(tensorView(loopIndex, b, 'rope.freqs'));
      } else if (name === 'mimi.bin') {
        mimiW = upload(gpu, b, 0x80 | 0x8, mode, 'mimi.W');
        const o = mimiLayout.rope_freqs.offset * 4;
        mimiFreqs = new Float32Array(b.slice(o, o + 128).buffer);
      } else return b; // text LUT, tokenizer, voice, bundle stay on the host
      if (opts.release !== false) { await gpu.queue.onSubmittedWorkDone(); release(b); }
      return null;
    } });
    const f = L.files, tFetch = performance.now();
    const lut = f['text-lut.bin'];
    if (lut) this.lut = new Float32Array(lut.buffer, lut.byteOffset, lut.byteLength / 4);
    this.bundle = JSON.parse(new TextDecoder().decode(f['bundle.json']));
    this.std = Math.sqrt(this.bundle.temperature ?? 0.3);
    this.tok = new SentencePieceBPE(f['tokenizer.model']);
    const st = readSafetensors(f['inaya.safetensors']);
    const voice = [0, 1, 2, 3, 4, 5].map((i) => {
      const c = st['transformer.layers.' + i + '.self_attn/cache'].data;
      return [0, 1].map((kv) => { const o = new Float32Array(H * VOICE * HD);
        for (let t = 0; t < VOICE; t++) for (let h = 0; h < H; h++) o.set(c.subarray(((kv * VOICE + t) * H + h) * HD, ((kv * VOICE + t) * H + h + 1) * HD), (h * VOICE + t) * HD);
        return o; });
    });
    this.loop = new PocketLoop(gpu, this.pipes, W, loopFreqs, voice);
    this.mimi = new MimiDecoder(gpu, this.pipes, mimiW, mimiLayout, mimiFreqs);
    this.weightBytes = gpu.bytes;
    await gpu.queue.onSubmittedWorkDone();
    const tUp = performance.now();
    for (const n of ['tokenizer.model', 'inaya.safetensors', 'bundle.json']) release(f[n]);
    // Shaders for the common shape (6 lanes = a ~30 s script, 8-frame decoder blocks); other shapes compile on first use.
    onProgress('compiling shaders');
    const lanes = Number(opts.warmLanes ?? 6), T = Number(opts.block ?? 8);
    if (lanes > 0) await this.programs(lanes, T, opts.loopCfg ?? {}, capFor(32, opts));
    const tCompile = performance.now();
    this.bytes = L.bytes;
    this.fetchMs = L.fetchMs; // weight fetch (network or Cache API)
    this.sessionMs = tCompile - tFetch; // upload + shader compile (the GPU analogue of "session creation")
    this.cold = { deviceMs: tDev - t0, fetchMs: L.fetchMs, verifyMs: L.verifyMs, uploadMs: L.consumeMs + (tUp - tFetch), compileMs: tCompile - tUp,
      pipelines: this.pipes.created, totalMs: tCompile - t0, weightGpuBytes: this.weightBytes, gpuBytes: gpu.bytes };
    this.adapterInfo = gpu.info;
  }

  /** One live loop program + decoder plan (the last shape used). A request with another shape releases the previous
   *  one first, so GPU memory does not grow with every lane count or KV size seen; pipelines stay cached. */
  async programs(B, T, cfg, cap = CAP) {
    const key = B + '|' + T + '|' + cap + JSON.stringify(cfg);
    if (this.live?.key === key) return this.live;
    if (this.live) { this.loop.free(this.live.prog); this.mimi.free(this.live.dec); this.live = null; }
    const prog = await this.loop.program(B, cfg, cap);
    const dec = await this.mimi.plan(B, T, MAXS, { lh: prog.A.LH, ref: prog.A.REF }, key);
    this.live = { key, prog, dec };
    return this.live;
  }

  /** Frees every GPU buffer and the device (the worker can then be dropped). */
  dispose() {
    try { this.lutRows?.close?.(); } catch { /* already closed */ }
    this.lutRows = null; this.lut = null; this.live = null;
    this.gpu?.device.destroy();
  }

  jobs(text, teacher) {
    const chunks = teacher
      ? teacher.chunks.map((c) => ({ ids: c.tokenIds, ref: c }))
      : chunkText(text, (s) => this.tok.encode(s).length, 32).map((c) => ({ ids: this.tok.encode(c) }));
    return chunks.map((c, index) => ({ ...c, id: ++this.jobSeq, index, T: c.ids.length, budget: budgetFor(c.ids.length) }));
  }

  /** Options (per call): k steps per submit, depth submits in flight, block = decoder frames per block,
   *  schedule 'interleave' (decoder blocks queued behind loop submits) | 'after' (decoder after the loop),
   *  readback 'block' (map each decoded block) | 'end' (one mapped buffer at the end). Defaults (measured best, E8a):
   *  k 4, depth 2, block 8, interleave, per-block readback, lanes = max lanes per group,
   *  gpuTimes (timestamp breakdown), decode:false (loop only, silent PCM: diagnostics), teacher / trace. */
  async synth(text, o = {}) {
    const t0 = performance.now();
    if (!o.teacher && (!text?.trim() || hasDigits(text))) throw new Error('expected nonempty text without digits');
    if (o.teacher && o.teacher.version !== 1) throw new Error('unsupported teacher trace version');
    const jobs = this.jobs(text, o.teacher);
    const prof = { text: performance.now() - t0, prep: 0, prefillEncode: 0, loop: 0, tail: 0, readbackWait: 0, assemble: 0, hostEncode: 0, noise: 0,
      steps: 0, executedSteps: 0, blocks: 0, decodedFrames: 0, dispatches: 0, submits: 0, groups: 0, lanes: 0 };
    const width = o.lanes === undefined || o.lanes === 'all' ? Math.min(jobs.length, MAX_LANES) : Math.max(1, Math.min(MAX_LANES, Number(o.lanes)));
    const parts = [], traces = [];
    let firstAt = null;
    for (let g = 0; g < jobs.length; g += width) {
      let r = await this.runGroup(jobs.slice(g, g + width), o, prof, t0, capFor(Math.max(...jobs.slice(g, g + width).map((j) => j.T)), o.teacher ? { kv: 'full' } : o));
      if (r.overflow) { prof.kvRetries = (prof.kvRetries ?? 0) + 1; r = await this.runGroup(jobs.slice(g, g + width), o, prof, t0, CAP); }
      parts.push(r.audio);
      if (r.trace) traces.push(...r.trace);
      if (firstAt === null && r.firstAt !== null) firstAt = r.firstAt;
      prof.groups++;
    }
    const tA = performance.now();
    const audio = parts.length === 1 ? parts[0] : new Float32Array(parts.reduce((a, p) => a + p.length, 0));
    if (parts.length > 1) { let off = 0; for (const p of parts) { audio.set(p, off); off += p.length; } }
    prof.assemble += performance.now() - tA;
    const gs = this.gpu.stats();
    Object.assign(prof, { gpuBytes: gs.bytes, gpuPeakBytes: gs.peakBytes });
    if (gs.errors.length) throw new Error('GPU errors: ' + gs.errors.join(' | '));
    if (gs.lost) throw new Error('GPU device lost: ' + gs.lost.message);
    const wallMs = performance.now() - t0;
    const chunkFrames = jobs.map((j) => (j.ref ? j.ref.stopFrame : j.stopFrame));
    const result = { audio, sampleRate: SR, wallMs, genMs: wallMs, firstAudioMs: firstAt === null ? wallMs : Math.min(wallMs, firstAt - t0), chunkFrames, chunks: jobs.length, prof };
    if (o.teacher || o.trace || o.recordTrace) result.trace = { version: 1, chunks: jobs.map((j, i) => ({ tokenIds: j.ids, stopFrame: j.stopFrame, steps: traces[i] })) };
    return result;
  }

  async runGroup(jobs, o, prof, t0, cap = CAP) {
    const gpu = this.gpu, dev = gpu.device, q = dev.queue, B = jobs.length;
    const k = Math.max(1, Number(o.k ?? 4)), depth = Math.max(1, Number(o.depth ?? 2)), T = Number(o.block ?? 8);
    const schedule = o.schedule ?? 'interleave', readback = o.readback ?? 'block', decode = o.decode !== false;
    if (!['interleave', 'after'].includes(schedule) || !['block', 'end'].includes(readback)) throw new Error('bad schedule/readback');
    const teacher = !!jobs[0].ref, tracing = teacher || !!(o.trace || o.recordTrace);
    const { prog, dec } = await this.programs(B, T, tracing ? { ...(o.loopCfg ?? {}), trace: true } : (o.loopCfg ?? {}), cap);
    const A = prog.A, tP = performance.now();
    const Tmax = Math.max(...jobs.map((j) => j.T));
    if (Tmax > TMAX) throw new Error('chunk longer than ' + TMAX + ' tokens');
    if (VOICE + Tmax + k + 2 >= cap) throw new Error('KV cap too small');
    // ---- host prep: text embeddings (text_conditioner is a single Gather = LUT rows), lane table, step uniforms, noise
    const emb = new Float32Array(Tmax * B * DIM);
    for (let t = 0; t < Tmax; t++) for (let b = 0; b < B; b++) {
      const id = t < jobs[b].T ? jobs[b].ids[t] : PAD_ID, at = (t * B + b) * DIM;
      if (this.lutRows) this.lutRows.read(id * DIM * 4, emb.subarray(at, at + DIM)); else emb.set(this.lut.subarray(id * DIM, (id + 1) * DIM), at);
    }
    q.writeBuffer(A.EMB, 0, emb);
    const lanes = new Uint32Array(B * 4 + 4); // [padStart, padLen, eosStep+1, stopStep+1] per lane, then lanes-done count
    jobs.forEach((j, b) => { lanes[b * 4] = VOICE + j.T; lanes[b * 4 + 1] = Tmax - j.T; });
    q.writeBuffer(A.LANES, 0, lanes);
    const refSteps = teacher ? Math.max(...jobs.map((j) => j.ref.steps.length)) : 0;
    const fullLimit = Math.min(MAXS - k, teacher ? refSteps : Math.max(...jobs.map((j) => j.budget)));
    const limit = Math.min(fullLimit, cap - VOICE - Tmax - k - 2); // steps that fit this program's KV slots
    if (teacher && limit < fullLimit) throw new Error('teacher run needs the full KV');
    const u = new Uint32Array((TMAX + limit + k) * 64);
    for (let t = 0; t < Tmax; t++) u.set([VOICE + t, 0, 2, t], t * 64);
    for (let s = 0; s < limit + k; s++) u.set([VOICE + Tmax + s, s, teacher ? 1 : 0, 0], (TMAX + s) * 64);
    q.writeBuffer(prog.U, 0, u);
    if (teacher) {
      const ref = new Float32Array(MAXS * B * LAT);
      for (let s = 0; s < MAXS; s++) for (let b = 0; b < B; b++) { const st = jobs[b].ref.steps; ref.set(st[Math.min(s, st.length - 1)].latent, (s * B + b) * LAT); }
      q.writeBuffer(A.REF, 0, ref);
    }
    const noise = new Float32Array(MAXS * B * LAT);
    let noiseUpTo = 0;
    const genNoise = (upto) => {
      const t = performance.now();
      upto = Math.min(upto, MAXS);
      if (upto <= noiseUpTo) return;
      for (let s = noiseUpTo; s < upto; s++) for (let b = 0; b < B; b++) noiseInto(noise, (s * B + b) * LAT, o.seed ?? 0, jobs[b].index, s, this.std);
      q.writeBuffer(A.NOISE, noiseUpTo * B * LAT * 4, noise, noiseUpTo * B * LAT, (upto - noiseUpTo) * B * LAT);
      noiseUpTo = upto; prof.noise += performance.now() - t;
    };
    genNoise(Math.min(limit + k, 2 * k));
    // ---- optional GPU timestamps per pass (diagnostics)
    const ts = o.gpuTimes && gpu.has('timestamp-query') ? { qs: dev.createQuerySet({ type: 'timestamp', count: 1024 }), n: 0, cats: [] } : null;
    const tsw = (cat) => { if (!ts || ts.n + 2 > 1024) return undefined; ts.cats.push(cat); const w = { querySet: ts.qs, beginningOfPassWriteIndex: ts.n, endOfPassWriteIndex: ts.n + 1 }; ts.n += 2; return w; };
    prof.prep += performance.now() - tP;
    // ---- prefill (+ decoder state reset) in one submit; the loop's first EOS readback waits behind it on the queue
    const tPre = performance.now();
    {
      const enc = dev.createCommandEncoder();
      if (decode) this.mimi.reset(dec, enc);
      const pass = enc.beginComputePass({ timestampWrites: tsw('prefill') });
      for (let t = 0; t < Tmax; t++) prof.dispatches += this.loop.encode(pass, prog, prog.main, t);
      pass.end();
      q.submit([enc.finish()]); prof.submits++;
      if (o.syncPrefill) await q.onSubmittedWorkDone();
    }
    prof.prefillEncode += performance.now() - tPre;
    // ---- loop + decoder schedule
    const pacer = new SubmitPacer(gpu, depth), staging = this.staging;
    const st = jobs.map(() => ({ eos: null, stop: null }));
    const eos = new Float32Array(MAXS * B);
    const asm = new PcmAssembler({ streams: B, samplesPerFrame: SPF, capacityFrames: 96, t0 });
    const reads = [];
    const src = teacher ? 'ref' : 'lh';
    const maxRefStop = teacher ? Math.max(...jobs.map((j) => j.ref.stopFrame)) : 0;
    const allStopped = () => st.every((x) => x.stop !== null);
    // frames that can still be needed: a lane stops TAIL steps after its first EOS, so once its EOS is seen its count is known
    const framesNeeded = () => (teacher ? maxRefStop : Math.max(...st.map((x) => (x.stop !== null ? x.stop : x.eos !== null ? x.eos + TAIL : limit))));
    const bound = () => (teacher ? limit : st.every((x) => x.eos !== null || x.stop !== null)
      ? Math.min(limit, Math.max(...st.map((x) => (x.stop !== null ? x.stop + 1 : x.eos + TAIL + 1)))) : limit);
    const acc = decode && readback === 'end' ? this.accBuffer(dec.nb * dec.blockBytes) : null;
    let s = 0, blocks = 0, done = false;
    const lagDecode = o.lagDecode !== false;
    const flushBlocks = (upto) => {
      if (!decode) return;
      let enc = null;
      const tickets = [];
      while (blocks * T < framesNeeded() && (blocks + 1) * T <= upto) {
        enc ??= dev.createCommandEncoder();
        const pass = enc.beginComputePass({ timestampWrites: tsw('decode') });
        prof.dispatches += this.mimi.encodeBlock(dec, pass, blocks, src);
        pass.end();
        if (acc) enc.copyBufferToBuffer(dec.bufs.PCM, 0, acc, blocks * dec.blockBytes, dec.blockBytes);
        else tickets.push([blocks, staging.copy(enc, dec.bufs.PCM, 0, dec.blockBytes)]);
        blocks++;
      }
      if (!enc) return;
      pacer.submitFree(enc); prof.submits++;
      for (const [i, tk] of tickets) reads.push(tk.read((f) => asm.addBlock(i * T, T, f)));
    };
    const submitChunk = () => {
      const s0 = s, n = Math.min(k, bound() - s0);
      genNoise(s0 + n + k);
      const te = performance.now();
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass({ timestampWrites: tsw('loop') });
      for (let i = 0; i < n; i++) prof.dispatches += this.loop.encode(pass, prog, prog.step, TMAX + s0 + i);
      pass.end();
      const tk = staging.copy(enc, A.EH, s0 * B * 4, n * B * 4);
      pacer.submit(enc, [tk], { s0, n }); prof.submits++;
      s += n; prof.executedSteps += n;
      if (schedule === 'interleave' && !lagDecode) flushBlocks(s);
      prof.hostEncode += performance.now() - te;
    };
    while (!done) {
      while (!pacer.full && s < bound()) submitChunk();
      if (!pacer.inFlight) break;
      const r = await pacer.next();
      const { s0, n } = r.tag;
      await r.tickets[0].read((f) => eos.set(f.subarray(0, n * B), s0 * B));
      for (let i = s0; i < s0 + n; i++) for (let b = 0; b < B; b++) {
        const x = st[b]; if (x.stop !== null) continue;
        if (x.eos === null && eos[i * B + b] > EOS) x.eos = i;
        if (x.eos !== null && i >= x.eos + TAIL) x.stop = i;
        else if (!teacher && i + 1 >= jobs[b].budget) throw new Error('chunk hit ' + jobs[b].budget + '-frame budget before EOS');
      }
      done = teacher ? s0 + n >= refSteps : allStopped();
      // decode only frames whose EOS the CPU has seen: no block is spent on frames past every lane's stop
      if (schedule === 'interleave' && lagDecode && !done) { const te = performance.now(); flushBlocks(s0 + n); prof.hostEncode += performance.now() - te; }
    }
    for (const r of await pacer.drain()) await r.tickets[0].discard(); // overshoot submit already queued
    if (!teacher && !allStopped() && limit < fullLimit) { await Promise.all(reads); return { overflow: true }; } // a lane needs more KV
    const tLoop = performance.now();
    prof.loop += tLoop - tPre;
    jobs.forEach((j, b) => { j.stopFrame = st[b].stop; });
    const frames = jobs.map((j) => (teacher ? j.ref.stopFrame : j.stopFrame));
    const used = teacher ? refSteps : Math.max(...frames) + 1;
    prof.steps += used;
    // ---- remaining decoder blocks, traces, readback
    flushBlocks(Infinity);
    let traceRead = null;
    if (tracing) {
      const enc = dev.createCommandEncoder();
      const tc = staging.copy(enc, A.CH, 0, used * B * DIM * 4), tl = staging.copy(enc, A.LH, 0, used * B * LAT * 4);
      q.submit([enc.finish()]); prof.submits++;
      traceRead = Promise.all([tc.read((x) => x.slice()), tl.read((x) => x.slice())]);
    }
    if (acc && blocks) {
      const enc = dev.createCommandEncoder();
      const tk = staging.copy(enc, acc, 0, blocks * dec.blockBytes);
      q.submit([enc.finish()]); prof.submits++;
      const per = dec.blockBytes / 4;
      reads.push(tk.read((f) => { for (let i = 0; i < blocks; i++) asm.addBlock(i * T, T, f, i * per); }));
    }
    const tW = performance.now();
    await Promise.all(reads);
    prof.readbackWait += performance.now() - tW;
    prof.blocks += blocks; prof.decodedFrames += blocks * T * B; prof.lanes = Math.max(prof.lanes, B);
    let audio;
    if (decode) audio = asm.finish(frames);
    else audio = new Float32Array(frames.reduce((a, f) => a + f, 0) * SPF);
    let trace = null;
    if (traceRead) {
      const [cond, lat] = await traceRead;
      trace = jobs.map((j, b) => {
        const n = teacher ? j.ref.steps.length : j.stopFrame + 1;
        return Array.from({ length: n }, (_, i) => ({ conditioning: Array.from(cond.subarray((i * B + b) * DIM, (i * B + b + 1) * DIM)), eosLogit: eos[i * B + b],
          latent: Array.from(lat.subarray((i * B + b) * LAT, (i * B + b + 1) * LAT)) }));
      });
    }
    if (ts) {
      const nq = ts.n, res = dev.createBuffer({ size: nq * 8, usage: 0x200 | 0x4 /* QUERY_RESOLVE | COPY_SRC */ });
      const enc = dev.createCommandEncoder(); enc.resolveQuerySet(ts.qs, 0, nq, res, 0);
      const tk = staging.copy(enc, res, 0, nq * 8); q.submit([enc.finish()]);
      await tk.read((f) => {
        const t = new BigUint64Array(f.buffer, f.byteOffset, nq);
        const sum = {}; let first = Infinity, last = 0;
        ts.cats.forEach((c, i) => { const a = Number(t[2 * i]), z = Number(t[2 * i + 1]); if (!(z >= a) || a === 0) return; sum[c] = (sum[c] ?? 0) + (z - a) / 1e6; first = Math.min(first, a); last = Math.max(last, z); });
        prof.gpuPrefill = (prof.gpuPrefill ?? 0) + (sum.prefill ?? 0); prof.gpuLoop = (prof.gpuLoop ?? 0) + (sum.loop ?? 0); prof.gpuDecode = (prof.gpuDecode ?? 0) + (sum.decode ?? 0);
        prof.gpuSpan = (prof.gpuSpan ?? 0) + (last > first ? (last - first) / 1e6 : 0);
      });
      res.destroy(); ts.qs.destroy();
    }
    prof.tail += performance.now() - tLoop;
    return { audio, trace, firstAt: asm.firstAt };
  }

  accBuffer(bytes) {
    if (!this.acc || this.acc.size < bytes) { this.gpu.free(this.acc); this.acc = this.gpu.buffer(bytes, 0x80 | 0x4 | 0x8, null, 'pcm-acc'); }
    return this.acc;
  }
}
