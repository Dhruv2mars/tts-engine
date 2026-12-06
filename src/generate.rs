//! Prompt building and the sampling loop, matching the release's processor and `generate`:
//! semantic logits restricted to semantic tokens + EOS, legacy top-k/top-p order, then
//! temperature; repetition-aware sampling (RAS) re-draws a semantic token seen in the last 10
//! with top-p 0.9 / temperature 1.0; the fast transformer samples codebooks 1..9 per frame.

use crate::model::{Column, Model, Seq, CB, DIM, EOS_TOKEN, MAX_SEQ, NCB, SEM_BEGIN_TOKEN, SEM_N};
use crate::pool::Pool;
use crate::store::Res;

pub struct Rng(u64, u64, u64, u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        };
        Rng(next(), next(), next(), next())
    }
    pub fn next_u64(&mut self) -> u64 {
        let r = self.1.wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.1 << 17;
        self.2 ^= self.0;
        self.3 ^= self.1;
        self.1 ^= self.2;
        self.0 ^= self.3;
        self.2 ^= t;
        self.3 = self.3.rotate_left(45);
        r
    }
    /// uniform in [0, 1)
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

#[derive(Clone, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub greedy: bool,
}

impl Default for Sampling {
    fn default() -> Self {
        // the release's generation_config.json
        Sampling { temperature: 0.7, top_p: 0.9, top_k: 50, greedy: false }
    }
}

const RAS_WINDOW: usize = 10;
const RAS_TOP_P: f32 = 0.9;
const RAS_TEMP: f32 = 1.0;

/// Legacy top-k/top-p filter then temperature, then one draw. Returns the index.
fn draw(scores: &[f32], top_k: usize, top_p: f32, temp: f32, rng: &mut Rng) -> usize {
    let mut idx: Vec<usize> = (0..scores.len()).filter(|&i| scores[i].is_finite()).collect();
    let k = top_k.min(idx.len()).max(1);
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, |&a, &b| scores[b].total_cmp(&scores[a]));
        idx.truncate(k);
    }
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    // softmax over all finite scores (the legacy filter's cumulative uses the full distribution)
    let m = scores[idx[0]];
    let z: f64 = scores.iter().filter(|v| v.is_finite()).map(|&v| ((v - m) as f64).exp()).sum();
    let mut keep = 1;
    let mut cum = 0f64;
    for (j, &i) in idx.iter().enumerate() {
        cum += ((scores[i] - m) as f64).exp() / z;
        if j > 0 && cum > top_p as f64 {
            break;
        }
        keep = j + 1;
    }
    let t = temp.max(1e-5) as f64;
    let w: Vec<f64> = idx[..keep].iter().map(|&i| ((scores[i] - m) as f64 / t).exp()).collect();
    let total: f64 = w.iter().sum();
    let mut u = rng.f64() * total;
    for (j, &wj) in w.iter().enumerate() {
        u -= wj;
        if u < 0.0 {
            return idx[j];
        }
    }
    idx[keep - 1]
}

fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..v.len() {
        if v[i] > v[b] {
            b = i;
        }
    }
    b
}

/// Maps an index into the [semantic..., EOS] logit vector to a token id.
fn sem_token(i: usize) -> u32 {
    if i == SEM_N { EOS_TOKEN } else { SEM_BEGIN_TOKEN + i as u32 }
}

pub type Frame = [u16; NCB];

pub struct Stats {
    #[allow(dead_code)]
    pub prefill_ms: f64,
    pub frames: usize,
    pub decode_ms: f64,
    pub finished: bool,
}

/// One utterance to generate.
pub struct Job {
    pub prompt: Vec<Column>,
    pub max_frames: usize,
    pub rng: Rng,
}

/// What `generate_many` reports, in order: each frame of a job, then the job's end.
pub enum Event<'a> {
    Frame(&'a Frame),
    /// finished = the model ended the utterance (EOS) rather than hitting max_frames
    Done { finished: bool },
}

struct Live {
    job: usize,
    seq: Seq,
    logits: Vec<f32>,
    fast_in: Vec<f32>,
    previous: Option<[u32; RAS_WINDOW]>,
    frames: Vec<Frame>,
    max: usize,
    rng: Rng,
    semantic: u32,
}

/// Generates `jobs` with up to `batch` of them in lockstep: one pass over the weights per step
/// serves every active sequence (decode is memory-bound, so this is close to free), and a job
/// that ends hands its slot to the next. A prompt prefix shared by all jobs (e.g. a reference
/// voice) is computed once. `on_event(job, event)` returning false stops everything.
/// Returns each job's frames and whether it finished, plus totals.
pub fn generate_many(
    model: &Model,
    pool: &Pool,
    jobs: Vec<Job>,
    batch: usize,
    s: &Sampling,
    mut on_event: impl FnMut(usize, Event) -> bool,
) -> Res<(Vec<(Vec<Frame>, bool)>, Stats)> {
    for j in &jobs {
        if j.prompt.is_empty() || j.prompt.len() >= MAX_SEQ {
            return Err(format!("prompt has {} positions; the model's limit is {}", j.prompt.len(), MAX_SEQ));
        }
    }
    let t0 = std::time::Instant::now();
    let mut prefill_ms = 0f64;
    // longest prefix every prompt shares, leaving at least one position per job to prefill
    let shared = if jobs.len() > 1 {
        let first = &jobs[0].prompt;
        let lcp = jobs[1..].iter().map(|j| first.iter().zip(&j.prompt).take_while(|(a, b)| a == b).count()).min().unwrap_or(0);
        lcp.min(jobs.iter().map(|j| j.prompt.len() - 1).min().unwrap_or(0))
    } else {
        0
    };
    let base = if shared >= 16 {
        let tp = std::time::Instant::now();
        let mut b = Seq::new(shared);
        let (mut l, mut f) = (vec![0f32; SEM_N + 1], vec![0f32; DIM]);
        model.prefill_seq(pool, &mut b, &jobs[0].prompt[..shared], &mut l, &mut f);
        prefill_ms += tp.elapsed().as_secs_f64() * 1e3;
        Some(b)
    } else {
        None
    };
    let mut results: Vec<(Vec<Frame>, bool)> = jobs.iter().map(|_| (Vec::new(), false)).collect();
    let mut pending = jobs.into_iter().enumerate();
    let mut live: Vec<Live> = Vec::new();
    let mut total_frames = 0usize;
    let batch = batch.max(1);
    let mut cbl = Vec::new();
    loop {
        // fill free slots
        while live.len() < batch {
            let Some((i, j)) = pending.next() else { break };
            let tp = std::time::Instant::now();
            let max = j.max_frames.min(MAX_SEQ - j.prompt.len());
            let mut seq = Seq::new(j.prompt.len() + max);
            let from = match &base {
                Some(b) => { seq.copy_prefix(b, shared); shared }
                None => 0,
            };
            let (mut logits, mut fast_in) = (vec![0f32; SEM_N + 1], vec![0f32; DIM]);
            model.prefill_seq(pool, &mut seq, &j.prompt[from..], &mut logits, &mut fast_in);
            prefill_ms += tp.elapsed().as_secs_f64() * 1e3;
            live.push(Live { job: i, seq, logits, fast_in, previous: None, frames: Vec::new(), max, rng: j.rng, semantic: 0 });
        }
        if live.is_empty() {
            break;
        }
        // semantic token per sequence; finished sequences leave
        let mut k = 0;
        while k < live.len() {
            let l = &mut live[k];
            let semantic = if l.frames.len() >= l.max {
                None
            } else {
                let t = if s.greedy {
                    sem_token(argmax(&l.logits))
                } else {
                    let normal = sem_token(draw(&l.logits, s.top_k, s.top_p, s.temperature, &mut l.rng));
                    let high = sem_token(draw(&l.logits, s.top_k, RAS_TOP_P, RAS_TEMP, &mut l.rng));
                    match &l.previous {
                        Some(prev) if normal != EOS_TOKEN && prev.contains(&normal) => high,
                        _ => normal,
                    }
                };
                l.previous = Some(match l.previous {
                    None => [0; RAS_WINDOW],
                    Some(mut p) => { p.rotate_left(1); p[RAS_WINDOW - 1] = t; p }
                });
                Some(t)
            };
            match semantic {
                Some(t) if t != EOS_TOKEN => { l.semantic = t; k += 1; }
                end => {
                    let l = live.remove(k);
                    let finished = end.is_some();
                    let job = l.job;
                    results[job] = (l.frames, finished);
                    if !on_event(job, Event::Done { finished }) {
                        return Ok((results, Stats { prefill_ms, frames: total_frames, decode_ms: t0.elapsed().as_secs_f64() * 1e3 - prefill_ms, finished: false }));
                    }
                }
            }
        }
        let nb = live.len();
        if nb == 0 {
            continue;
        }
        // fast transformer: position 0 primes with the slow hidden state, then codebooks 1..9
        let mut frames = vec![[0u16; NCB]; nb];
        let mut xs = vec![0f32; nb * DIM];
        for (b, l) in live.iter().enumerate() {
            frames[b][0] = (l.semantic - SEM_BEGIN_TOKEN).min(CB as u32 - 1) as u16;
            xs[b * DIM..(b + 1) * DIM].copy_from_slice(&l.fast_in);
        }
        cbl.resize(nb * CB, 0f32);
        {
            let mut seqs: Vec<&mut Seq> = live.iter_mut().map(|l| &mut l.seq).collect();
            model.fast_step_batch(pool, &mut seqs, &xs, 0, None);
        }
        for p in 1..NCB {
            for b in 0..nb {
                model.fast_embed(frames[b][p - 1] as usize, &mut xs[b * DIM..(b + 1) * DIM]);
            }
            {
                let mut seqs: Vec<&mut Seq> = live.iter_mut().map(|l| &mut l.seq).collect();
                model.fast_step_batch(pool, &mut seqs, &xs, p, Some(&mut cbl));
            }
            for (b, l) in live.iter_mut().enumerate() {
                let lg = &cbl[b * CB..(b + 1) * CB];
                frames[b][p] = (if s.greedy { argmax(lg) } else { draw(lg, s.top_k, s.top_p, s.temperature, &mut l.rng) }) as u16;
            }
        }
        let mut cols = vec![[0u32; NCB + 1]; nb];
        for (b, l) in live.iter_mut().enumerate() {
            l.frames.push(frames[b]);
            total_frames += 1;
            if !on_event(l.job, Event::Frame(&frames[b])) {
                return Ok((results, Stats { prefill_ms, frames: total_frames, decode_ms: t0.elapsed().as_secs_f64() * 1e3 - prefill_ms, finished: false }));
            }
            cols[b][0] = l.semantic;
            for i in 0..NCB {
                cols[b][i + 1] = frames[b][i] as u32;
            }
        }
        // the slow transformer consumes the frames
        let mut logits = vec![0f32; nb * (SEM_N + 1)];
        let mut fast_in = vec![0f32; nb * DIM];
        {
            let mut seqs: Vec<&mut Seq> = live.iter_mut().map(|l| &mut l.seq).collect();
            model.step_batch(pool, &mut seqs, &cols, &mut logits, &mut fast_in);
        }
        for (b, l) in live.iter_mut().enumerate() {
            l.logits.copy_from_slice(&logits[b * (SEM_N + 1)..(b + 1) * (SEM_N + 1)]);
            l.fast_in.copy_from_slice(&fast_in[b * DIM..(b + 1) * DIM]);
        }
    }
    let all_done = results.iter().all(|r| r.1);
    Ok((results, Stats { prefill_ms, frames: total_frames, decode_ms: t0.elapsed().as_secs_f64() * 1e3 - prefill_ms, finished: all_done }))
}

/// Generates frames after `prompt` (a single job). `on_frame` sees each new frame; returning
/// false stops early.
pub fn generate(
    model: &mut Model,
    pool: &Pool,
    prompt: &[Column],
    max_frames: usize,
    s: &Sampling,
    rng: &mut Rng,
    mut on_frame: impl FnMut(&Frame) -> bool,
) -> Res<(Vec<Frame>, Stats)> {
    let job = Job { prompt: prompt.to_vec(), max_frames, rng: std::mem::replace(rng, Rng::new(0)) };
    let (mut r, st) = generate_many(model, pool, vec![job], 1, s, |_, e| match e { Event::Frame(f) => on_frame(f), Event::Done { .. } => true })?;
    let (frames, finished) = r.pop().unwrap();
    Ok((frames, Stats { finished, ..st }))
}

// ------------------------------------------------------------------ prompts

pub struct Text {
    tok: tokenizers::Tokenizer,
}

impl Text {
    pub fn load(path: &std::path::Path) -> Res<Text> {
        Ok(Text { tok: tokenizers::Tokenizer::from_file(path).map_err(|e| format!("tokenizer: {e}"))? })
    }
    fn enc(&self, parts: &[&str]) -> Res<Vec<u32>> {
        let mut out = Vec::new();
        for p in parts {
            if p.is_empty() {
                continue;
            }
            let e = self.tok.encode(*p, false).map_err(|e| format!("tokenize: {e}"))?;
            out.extend_from_slice(e.get_ids());
        }
        Ok(out)
    }

    /// The release processor's prompt: plain, or with a reference voice (codes + exact transcript).
    pub fn prompt(&self, text: &str, reference: Option<(&str, &[Frame])>) -> Res<Vec<Column>> {
        let clean = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
        let target = clean(text);
        if target.is_empty() {
            return Err("text must not be empty".into());
        }
        let col = |t: u32| -> Column { let mut c = [0u32; NCB + 1]; c[0] = t; c };
        match reference {
            None => {
                let ids = self.enc(&["<|im_start|>system\n", "convert the provided text to speech", "<|im_end|>\n", "<|im_start|>user\n", &target, "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>"])?;
                Ok(ids.into_iter().map(col).collect())
            }
            Some((ref_text, codes)) => {
                let rt = clean(ref_text);
                if rt.is_empty() {
                    return Err("the reference transcript must not be empty".into());
                }
                let has_speaker = rt.contains("<|speaker:") && rt.contains("|>");
                let rt = if has_speaker { rt } else { format!("<|speaker:0|>{rt}") };
                let prefix = self.enc(&["<|im_start|>system\n", "convert the provided text to speech reference to the following:\n\nText:\n", &rt, "\n\nSpeech:\n"])?;
                let suffix = self.enc(&["<|im_end|>\n", "<|im_start|>user\n", &target, "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>"])?;
                let mut cols: Vec<Column> = prefix.into_iter().map(col).collect();
                for f in codes {
                    let mut c = [0u32; NCB + 1];
                    c[0] = SEM_BEGIN_TOKEN + f[0] as u32;
                    for i in 0..NCB {
                        c[i + 1] = f[i] as u32;
                    }
                    cols.push(c);
                }
                cols.extend(suffix.into_iter().map(col));
                Ok(cols)
            }
        }
    }

    pub fn count(&self, s: &str) -> usize {
        self.tok.encode(s, false).map(|e| e.get_ids().len()).unwrap_or(s.len())
    }
}
