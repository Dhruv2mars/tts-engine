//! Prompt building and the sampling loop, matching the release's processor and `generate`:
//! semantic logits restricted to semantic tokens + EOS, legacy top-k/top-p order, then
//! temperature; repetition-aware sampling (RAS) re-draws a semantic token seen in the last 10
//! with top-p 0.9 / temperature 1.0; the fast transformer samples codebooks 1..9 per frame.

use crate::model::{Column, Model, CB, DIM, EOS_TOKEN, NCB, SEM_BEGIN_TOKEN, SEM_N};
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

/// Generates frames after `prompt`. `on_frame` sees each new frame; returning false stops early.
pub fn generate(
    model: &mut Model,
    pool: &Pool,
    prompt: &[Column],
    max_frames: usize,
    s: &Sampling,
    rng: &mut Rng,
    mut on_frame: impl FnMut(&Frame) -> bool,
) -> Res<(Vec<Frame>, Stats)> {
    if prompt.len() >= crate::model::MAX_SEQ {
        return Err(format!("prompt has {} positions; the model's limit is {}", prompt.len(), crate::model::MAX_SEQ));
    }
    let max_frames = max_frames.min(crate::model::MAX_SEQ - prompt.len());
    model.reset(prompt.len() + max_frames);
    let mut logits = vec![0f32; SEM_N + 1];
    let mut fast_in = vec![0f32; DIM];
    let mut cb_logits = vec![0f32; CB];
    let mut emb = vec![0f32; DIM];
    let t0 = std::time::Instant::now();
    model.prefill(pool, prompt, &mut logits, &mut fast_in);
    let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = std::time::Instant::now();
    let mut frames = Vec::new();
    let mut previous: Option<[u32; RAS_WINDOW]> = None;
    let mut finished = false;
    for _ in 0..max_frames {
        let semantic = if s.greedy {
            sem_token(argmax(&logits))
        } else {
            let normal = sem_token(draw(&logits, s.top_k, s.top_p, s.temperature, rng));
            let high = sem_token(draw(&logits, s.top_k, RAS_TOP_P, RAS_TEMP, rng));
            match &previous {
                Some(prev) if normal != EOS_TOKEN && prev.contains(&normal) => high,
                _ => normal,
            }
        };
        previous = Some(match previous {
            None => [0; RAS_WINDOW],
            Some(mut p) => {
                p.rotate_left(1);
                p[RAS_WINDOW - 1] = semantic;
                p
            }
        });
        if semantic == EOS_TOKEN {
            finished = true;
            break;
        }
        // fast transformer: position 0 primes with the slow hidden state, then codebooks 1..9
        let mut frame = [0u16; NCB];
        frame[0] = (semantic - SEM_BEGIN_TOKEN).min(CB as u32 - 1) as u16;
        model.fast_step(pool, &fast_in, 0, None);
        for p in 1..NCB {
            model.fast_embed(frame[p - 1] as usize, &mut emb);
            model.fast_step(pool, &emb, p, Some(&mut cb_logits));
            let c = if s.greedy { argmax(&cb_logits) } else { draw(&cb_logits, s.top_k, s.top_p, s.temperature, rng) };
            frame[p] = c as u16;
        }
        frames.push(frame);
        if !on_frame(&frame) {
            break;
        }
        let mut col: Column = [0; NCB + 1];
        col[0] = semantic;
        for i in 0..NCB {
            col[i + 1] = frame[i] as u32;
        }
        model.step(pool, &col, &mut logits, &mut fast_in);
    }
    let n = frames.len();
    Ok((frames, Stats { prefill_ms, frames: n, decode_ms: t1.elapsed().as_secs_f64() * 1e3, finished }))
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
