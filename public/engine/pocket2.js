// Indus Pocket TTS (Inaya) on the batched v2 graphs; contract in models/inaya-v2/INFERENCE.md.
// Only Pocket specifics live here (graphs, voice cache, stop rule, teacher forcing). Batching policy is
// engine/lanes.js; the decoder runs off the loop through engine/pipeline.js + engine/decode-worker.js.
import { SentencePieceBPE, readSafetensors, chunkText, hasDigits } from './text.js';
import { gaussianNoise, FLOW_NOISE } from './rng.js';
import { runLanes } from './lanes.js';
import { DecodePipeline } from './pipeline.js';
import { takeLanes, numel } from './tensors.js';

const SR = 24000, LAT = 32, DIM = 1024, VOICE = 70, PAD_ID = 4000n, SPF = 1920, HEADS = 16, HD = 64, EOS = -4, TAIL = 3;
const KV = [0, 1, 2, 3, 4, 5].flatMap((i) => ['key_' + i, 'value_' + i]);
const budgetFor = (T) => Math.min(250, Math.max(75, 8 * T + 50));

export class PocketV2Engine {
  id = 'indus-pocket-v2';
  sampleRate = SR;
  voices = ['inaya'];
  loadKeys = ['lmThreads', 'mimiThreads', 'mimiWorkers', 'kv', 'weights'];
  jobSeq = 0;

  async init({ ort, loadBytes, sessionOptions = {}, opts = {}, ortUrl, wasmBinary, wasmPaths = '/ort/', onProgress = () => {} }) {
    this.ort = ort;
    this.kv = opts.kv === 'static' ? 'static' : 'growing';
    this.weights = opts.weights === 'fp32' ? 'fp32' : 'int8';
    this.variant = this.weights + '-' + this.kv;
    const main = 'inaya-v2/flow_main' + (this.kv === 'static' ? '_static' : '') + (this.weights === 'int8' ? '_weight_int8' : '') + '.onnx';
    const t0 = performance.now();
    // Small files first; each graph is then read, handed to ONNX Runtime and released before the next one (bounded peak).
    const [bundle, tok, voice] = await Promise.all(['inaya/bundle.json', 'inaya/tokenizer.model', 'inaya/inaya.safetensors'].map(loadBytes));
    const mimi = await loadBytes('inaya-v2/mimi_decoder.onnx');
    this.fetchMs = performance.now() - t0;
    this.bytes = [bundle, tok, voice, mimi].reduce((a, b) => a + b.byteLength, 0);
    this.bundle = JSON.parse(new TextDecoder().decode(bundle));
    this.std = Math.sqrt(this.bundle.temperature ?? 0.3);
    this.tok = new SentencePieceBPE(tok);
    // Voice cache f32[2,1,70,16,64] (K/V, batch, time, head, dim) -> key/value [1,16,70,64].
    const st = readSafetensors(voice);
    this.voice = [0, 1, 2, 3, 4, 5].flatMap((i) => {
      const c = st['transformer.layers.' + i + '.self_attn/cache'].data;
      return [0, 1].map((kv) => {
        const out = new Float32Array(HEADS * VOICE * HD);
        for (let t = 0; t < VOICE; t++) for (let h = 0; h < HEADS; h++) {
          out.set(c.subarray(((kv * VOICE + t) * HEADS + h) * HD, ((kv * VOICE + t) * HEADS + h + 1) * HD), (h * VOICE + t) * HD);
        }
        return out;
      });
    });
    const t1 = performance.now();
    onProgress('creating sessions');
    // The decoder worker builds its own session meanwhile; its model bytes are transferred, not copied.
    const decoder = DecodePipeline.start(new URL('./decode-worker.js', import.meta.url), {
      ortUrl, wasmPaths, wasmBinary, threads: opts.mimiThreads ?? 2, module: new URL('./pocket2-mimi.js', import.meta.url).href,
      opts: { states: this.bundle.mimi_state.map((s) => s.shape), sessionOptions: opts.mimiSessionOptions ?? {} },
    }, mimi, opts.mimiWorkers ?? 2);
    const mk = async (path, o = sessionOptions) => {
      const tf = performance.now(), b = await loadBytes(path);
      this.fetchMs += performance.now() - tf; this.bytes += b.byteLength;
      try { return await this.ort.InferenceSession.create(b, o); } finally { try { b.buffer.transfer?.(0); } catch { /* shared */ } }
    };
    this.text = await mk('inaya-v2/text_conditioner.onnx');
    this.main = await mk(main, this.weights === 'int8' ? { ...sessionOptions, extra: { session: { disable_quant_qdq: '1' } } } : sessionOptions);
    this.flow = await mk('inaya-v2/flow_one_step.onnx');
    this.decoder = await decoder;
    this.mimiThreads = this.decoder.info.threads;
    this.mimiWorkers = this.decoder.info.workers;
    this.sessionMs = performance.now() - t1;
  }

  tensor(data, dims, type = 'float32') { return new this.ort.Tensor(type, data, dims); }
  async timed(key, f) { const t = performance.now(); const r = await f(); this.prof[key] += performance.now() - t; return r; }

  // KV tensors for B lanes holding the voice prefix, with `cap` slots per lane (zeros after the prefix).
  voiceKV(B, cap = VOICE) {
    return this.voice.map((v) => {
      const data = new Float32Array(B * HEADS * cap * HD);
      for (let b = 0; b < B; b++) for (let h = 0; h < HEADS; h++) data.set(v.subarray(h * VOICE * HD, (h + 1) * VOICE * HD), ((b * HEADS + h) * cap) * HD);
      return this.tensor(data, [B, HEADS, cap, HD]);
    });
  }

  // ---- lane adapter (engine/lanes.js) ----
  async open(jobs) {
    const B = jobs.length, Tmax = Math.max(...jobs.map((j) => j.T));
    const tokens = new BigInt64Array(B * Tmax).fill(PAD_ID);
    jobs.forEach((j, b) => j.ids.forEach((id, t) => { tokens[b * Tmax + t] = BigInt(id); }));
    const { embeddings } = await this.timed('text', () => this.text.run({ tokens: this.tensor(tokens, [B, Tmax], 'int64') }));
    const batch = {
      padStart: BigInt64Array.from(jobs, (j) => BigInt(VOICE + j.T)), padLen: BigInt64Array.from(jobs, (j) => BigInt(Tmax - j.T)),
      seq: this.tensor(new Float32Array(B * LAT).fill(NaN), [B, 1, LAT]), noText: this.tensor(new Float32Array(0), [B, 0, DIM]),
    };
    const feeds = { sequence: this.tensor(new Float32Array(0), [B, 0, LAT]), text_embeddings: embeddings, ...this.pads(batch) };
    const kv = this.kv === 'static' ? this.voiceKV(B, VOICE + Tmax + Math.max(...jobs.map((j) => j.ref ? j.ref.steps.length : j.budget)) + 1) : this.voiceKV(B);
    KV.forEach((n, i) => { feeds[n] = kv[i]; });
    if (this.kv === 'static') { feeds.write_pos = this.tensor(BigInt64Array.of(BigInt(VOICE)), [], 'int64'); batch.writePos = VOICE + Tmax; }
    const out = await this.timed('prefill', () => this.main.run(feeds));
    batch.kv = KV.map((n) => out['present_' + n]);
    return batch;
  }

  pads(b) {
    const B = b.padStart.length;
    return { pad_start: this.tensor(b.padStart, [B], 'int64'), pad_len: this.tensor(b.padLen, [B], 'int64') };
  }

  async step(b, slots) {
    const B = slots.length, feeds = { sequence: b.seq, text_embeddings: b.noText, ...this.pads(b) };
    KV.forEach((n, i) => { feeds[n] = b.kv[i]; });
    if (this.kv === 'static') feeds.write_pos = this.tensor(BigInt64Array.of(BigInt(b.writePos++)), [], 'int64');
    const tm = performance.now();
    const out = await this.main.run(feeds);
    const mainMs = performance.now() - tm;
    this.prof.main += mainMs;
    this.stepLog?.push([B, b.kv[0].dims[2], +mainMs.toFixed(2)]);
    b.kv = KV.map((n) => out['present_' + n]);
    let t = performance.now();
    const noise = new Float32Array(B * LAT);
    slots.forEach((j, i) => { if (j) noise.set(gaussianNoise(this.seed, j.index, j.step, FLOW_NOISE, LAT, this.std), i * LAT); });
    this.prof.noise += performance.now() - t;
    const { latent } = await this.timed('flow', () => this.flow.run({ conditioning: out.conditioning, noise: this.tensor(noise, [B, LAT]) }));
    t = performance.now();
    const cond = out.conditioning.data, eos = out.eos_logit.data, lat = latent.data;
    const results = slots.map((j, i) => {
      if (!j) return null;
      const s = j.step++, own = lat.subarray(i * LAT, (i + 1) * LAT);
      if (j.eos === null && eos[i] > EOS) j.eos = s;
      const stop = j.eos !== null && s >= j.eos + TAIL;
      if (j.ref) { // teacher forcing: record our outputs, feed the reference latent, decode the reference frames
        j.trace.push({ conditioning: Array.from(cond.subarray(i * DIM, (i + 1) * DIM)), eosLogit: eos[i], latent: Array.from(own) });
        if (stop && j.stopFrame === null) j.stopFrame = s;
        const ref = j.ref.steps[s].latent, frame = s < j.ref.stopFrame ? Float32Array.from(ref) : null;
        lat.set(ref, i * LAT);
        return { frame, done: j.step >= j.ref.steps.length };
      }
      if (j.trace) j.trace.push({ conditioning: Array.from(cond.subarray(i * DIM, (i + 1) * DIM)), eosLogit: eos[i], latent: Array.from(own) });
      if (stop) { j.stopFrame = s; return { done: true }; }
      if (j.step >= j.budget) throw new Error('chunk hit ' + j.budget + '-frame budget before EOS');
      return { frame: own.slice() };
    });
    b.seq = this.tensor(lat, [B, 1, LAT]);
    this.prof.host += performance.now() - t;
    return results;
  }

  drop(b, keep) {
    const t = performance.now();
    b.kv = b.kv.map((x) => { const r = takeLanes(x.data, x.dims, 0, keep); return this.tensor(r.data, r.dims); });
    b.padStart = BigInt64Array.from(keep, (i) => b.padStart[i]);
    b.padLen = BigInt64Array.from(keep, (i) => b.padLen[i]);
    b.seq = this.tensor(takeLanes(b.seq.data, b.seq.dims, 0, keep).data, [keep.length, 1, LAT]);
    b.noText = this.tensor(new Float32Array(0), [keep.length, 0, DIM]);
    this.prof.lanes += performance.now() - t;
  }

  canJoin(b, job) { return this.kv === 'growing' && b.kv[0].dims[2] >= VOICE + job.T; }

  // Continuous batching: prefill the job alone, zero-extend to the batch's cache length, splice into the lane.
  async join(b, lane, job) {
    const { embeddings } = await this.timed('text', () => this.text.run({ tokens: this.tensor(BigInt64Array.from(job.ids, BigInt), [1, job.T], 'int64') }));
    const feeds = { sequence: this.tensor(new Float32Array(0), [1, 0, LAT]), text_embeddings: embeddings,
      pad_start: this.tensor(new BigInt64Array(1), [1], 'int64'), pad_len: this.tensor(new BigInt64Array(1), [1], 'int64') };
    this.voiceKV(1).forEach((x, i) => { feeds[KV[i]] = x; });
    const out = await this.timed('prefill', () => this.main.run(feeds));
    const t = performance.now(), L = b.kv[0].dims[2], P = VOICE + job.T;
    KV.forEach((n, k) => {
      const src = out['present_' + n].data, dst = b.kv[k].data;
      for (let h = 0; h < HEADS; h++) {
        const d0 = (lane * HEADS + h) * L * HD;
        dst.set(src.subarray(h * P * HD, (h + 1) * P * HD), d0);
        dst.fill(0, d0 + P * HD, d0 + L * HD);
      }
    });
    b.padStart[lane] = BigInt(P);
    b.padLen[lane] = BigInt(L - P);
    b.seq.data.fill(NaN, lane * LAT, (lane + 1) * LAT);
    this.prof.lanes += performance.now() - t;
  }

  // ---- generation ----
  jobs(text, teacher) {
    const chunks = teacher
      ? teacher.chunks.map((c) => ({ ids: c.tokenIds, ref: c }))
      : chunkText(text, (s) => this.tok.encode(s).length, 32).map((c) => ({ ids: this.tok.encode(c) }));
    return chunks.map((c, index) => ({ ...c, id: ++this.jobSeq, index, T: c.ids.length, cost: c.ids.length, budget: budgetFor(c.ids.length),
      step: 0, eos: null, stopFrame: null, trace: c.ref || this.tracing ? [] : null }));
  }

  async synth(text, o = {}) {
    const t0 = performance.now(), t0Abs = performance.timeOrigin + t0;
    if (!o.teacher && (!text?.trim() || hasDigits(text))) throw new Error('expected nonempty text without digits');
    if (o.teacher && o.teacher.version !== 1) throw new Error('unsupported teacher trace version');
    this.seed = o.seed ?? 0;
    this.tracing = !!o.trace; // free-running trace in the teacher schema (dev / reference recording)
    this.stepLog = o.stepLog ? [] : null; // dev: [lanes, cache length, main ms] per step
    this.prof = { text: 0, prefill: 0, main: 0, flow: 0, noise: 0, host: 0, lanes: 0, lm: 0, tail: 0, mimi: 0, mimiCalls: 0 };
    const jobs = this.jobs(text, o.teacher);
    const block = Number(o.mimiBlock ?? 16), firstBlock = Number(o.firstBlock ?? Math.min(2, block)), pipe = this.decoder;
    pipe.callLog = o.stepLog ? [] : null;
    jobs.forEach((j) => pipe.open(j.id, { block, firstBlock }));
    let stats = {}, streams;
    try {
      if (o.mimiOnly) { // dev: decoder throughput alone, fed the teacher's reference latents all at once
        for (const j of jobs) { for (let s = 0; s < j.ref.stopFrame; s++) pipe.add(j.id, Float32Array.from(j.ref.steps[s].latent)); j.stopFrame = j.ref.stopFrame; pipe.end(j.id); }
      } else {
        const lmOnly = !!o.lmOnly; // dev: autoregressive loop alone (no decoding; returns silence of the right length)
        stats = await runLanes(jobs, this, { lanes: o.batch ?? 'all', schedule: o.schedule ?? 'shrink', order: o.order ?? 'text',
          emit: (j, f) => { if (!lmOnly) pipe.add(j.id, f); }, end: (j) => { if (lmOnly) pipe.streams.get(j.id).ended = true; else pipe.end(j.id); },
          tick: () => { if (!lmOnly) pipe.flush(); } });
        if (lmOnly) { pipe.cancel(); this.prof.lm = performance.now() - t0; const n = jobs.reduce((a, j) => a + j.stopFrame, 0);
          return { audio: new Float32Array(n * SPF), sampleRate: SR, wallMs: performance.now() - t0, firstAudioMs: 0, chunkFrames: jobs.map((j) => j.stopFrame), prof: { ...this.prof, steps: stats.steps }, stepLog: this.stepLog }; }
      }
      this.prof.lm = performance.now() - t0;
      const t1 = performance.now();
      streams = await pipe.finish();
      this.prof.tail = performance.now() - t1;
    } catch (e) { pipe.cancel(); throw e; }
    const chunkFrames = [], parts = [];
    for (const j of jobs) {
      const s = streams.get(j.id);
      const expect = j.ref ? j.ref.stopFrame : j.stopFrame;
      if (s.frames !== expect) throw new Error('chunk ' + j.index + ': decoded ' + s.frames + ' frames, expected ' + expect);
      chunkFrames.push(s.frames);
      parts.push(...s.pcm);
      this.prof.mimi += s.runMs;
      this.prof.mimiCalls += s.calls;
    }
    const audio = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
    let off = 0;
    for (const p of parts) { audio.set(p, off); off += p.length; }
    for (let i = 0; i < audio.length; i++) if (!Number.isFinite(audio[i])) throw new Error('non-finite audio');
    const first = streams.get(jobs[0].id).firstAt;
    const wallMs = performance.now() - t0;
    Object.assign(this.prof, { steps: stats.steps, laneSteps: stats.laneSteps, idleLaneSteps: stats.idleLaneSteps, groups: stats.groups, joins: stats.joins, drops: stats.drops });
    const result = { audio, sampleRate: SR, wallMs, genMs: wallMs, firstAudioMs: first === null ? wallMs : Math.min(wallMs, first - t0Abs), chunkFrames, chunks: jobs.length, prof: this.prof };
    if (this.stepLog) { result.stepLog = this.stepLog; result.callLog = pipe.callLog; }
    if (o.teacher || o.trace) result.trace = { version: 1, chunks: jobs.map((j) => ({ tokenIds: j.ids, stopFrame: j.stopFrame, steps: j.trace })) };
    return result;
  }

  // Replays the B0 teacher-forced fixture (recorded on the v1 graphs at batch 1) against the v2 graphs,
  // translating cache_i [2,1,L,16,64] <-> key_i/value_i [1,16,L,64].
  async checkFixture(cases) {
    const unpack = ({ type, dims, bytes }) => { const raw = Uint8Array.fromBase64(bytes).buffer; return { type, dims, data: type === 'int64' ? new BigInt64Array(raw) : new Float32Array(raw) }; };
    const T = (x) => this.tensor(x.data, x.dims, x.type);
    const perGraph = {}, discarded = {};
    for (const { name, feeds: packed, outputs } of cases) {
      const f = Object.fromEntries(Object.entries(packed).map(([k, v]) => [k, unpack(v)]));
      let got;
      if (name === 'text') got = await this.text.run({ tokens: T(f.tokens) });
      else if (name === 'flow') got = await this.flow.run({ conditioning: T(f.conditioning), noise: T(f.noise) });
      else if (name === 'mimi') got = await this.decoder.request({ op: 'run', feeds: f });
      else {
        const L = f.cache_0.dims[2], N = f.sequence.dims[1] + f.text_embeddings.dims[1], cap = this.kv === 'static' ? L + N : L;
        const feeds = { sequence: T(f.sequence), text_embeddings: T(f.text_embeddings), pad_start: this.tensor(new BigInt64Array(1), [1], 'int64'), pad_len: this.tensor(new BigInt64Array(1), [1], 'int64') };
        for (let i = 0; i < 6; i++) {
          const c = f['cache_' + i].data;
          for (const kv of [0, 1]) {
            const data = new Float32Array(HEADS * cap * HD);
            for (let t = 0; t < L; t++) for (let h = 0; h < HEADS; h++) data.set(c.subarray(((kv * L + t) * HEADS + h) * HD, ((kv * L + t) * HEADS + h + 1) * HD), (h * cap + t) * HD);
            feeds[KV[2 * i + kv]] = this.tensor(data, [1, HEADS, cap, HD]);
          }
        }
        if (this.kv === 'static') feeds.write_pos = this.tensor(BigInt64Array.of(BigInt(L)), [], 'int64');
        const out = await this.main.run(feeds);
        got = { conditioning: out.conditioning, eos_logit: out.eos_logit };
        for (let i = 0; i < 6; i++) {
          const Lo = out['present_key_' + i].dims[2], data = new Float32Array(2 * Lo * HEADS * HD);
          [out['present_key_' + i].data, out['present_value_' + i].data].forEach((src, kv) => {
            for (let t = 0; t < Lo; t++) for (let h = 0; h < HEADS; h++) data.set(src.subarray((h * Lo + t) * HD, (h * Lo + t + 1) * HD), ((kv * Lo + t) * HEADS + h) * HD);
          });
          got['present_' + i] = { data, dims: [2, 1, Lo, HEADS, HD] };
        }
      }
      for (const [key, packedOut] of Object.entries(outputs)) {
        const want = unpack(packedOut), have = got[key];
        if (!have || numel(have.dims) !== want.data.length) throw new Error(name + '/' + key + ': shape changed (' + have?.dims + ' vs ' + want.dims + ')');
        let maxAbs = 0;
        for (let i = 0; i < want.data.length; i++) {
          const e = Math.abs(Number(want.data[i]) - Number(have.data[i]));
          if (!Number.isFinite(e)) throw new Error(name + '/' + key + ': non-finite output');
          if (e > maxAbs) maxAbs = e;
        }
        // INFERENCE.md: prefill's conditioning and eos_logit are discarded by every driver; report them apart.
        const r = name === 'prefill' && (key === 'conditioning' || key === 'eos_logit')
          ? (discarded[name + '/' + key] ??= { maxAbs: 0, comparedValues: 0 }) : (perGraph[name] ??= { maxAbs: 0, comparedValues: 0 });
        r.maxAbs = Math.max(r.maxAbs, maxAbs);
        r.comparedValues += want.data.length;
      }
    }
    return { verdict: Object.values(perGraph).every((r) => r.maxAbs <= 1e-3) ? 'PASS' : 'FAIL', threshold: 1e-3, perGraph, discarded, graphs: 'inaya-v2 ' + this.variant };
  }
}
