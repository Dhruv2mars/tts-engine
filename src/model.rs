//! The DualAR language model of Audio8-TTS-Realistic-Air: a 24-layer "slow" transformer predicts
//! one semantic token per audio frame, a 4-layer "fast" transformer predicts the frame's other 9
//! codebooks. Numerics follow the release's PyTorch code (bf16 weights, f32 math, bf16-rounded
//! RoPE tables); only the 4,097 logits that sampling can pick (semantic tokens + EOS) are computed.

use crate::kernels::{self as k, bf16_to_f32, round_bf16};
use crate::pool::{split, Pool, SyncPtr};
use crate::store::{Res, Store, EOS, SEM_BEGIN, SEM_END};

pub const DIM: usize = 896;
pub const HEADS: usize = 14;
pub const KV_HEADS: usize = 2;
pub const HD: usize = 64;
pub const FFN: usize = 4864;
pub const QKV: usize = (HEADS + 2 * KV_HEADS) * HD;
pub const NCB: usize = 10;
pub const CB: usize = 4096;
pub const MAX_SEQ: usize = 2048;
pub const SEM_N: usize = SEM_END - SEM_BEGIN + 1;
const EPS: f32 = 1e-6;

pub enum Mat<'a> {
    Bf16(&'a [u16]),
    Q8(&'a [i8], &'a [f32]),
}

impl<'a> Mat<'a> {
    fn load(s: &'a Store, name: &str, q8: bool) -> Res<Mat<'a>> {
        if q8 && s.has(&format!("{name}.q8")) {
            Ok(Mat::Q8(s.i8(&format!("{name}.q8"))?, s.f32(&format!("{name}.q8s"))?))
        } else {
            Ok(Mat::Bf16(s.bf16(name)?))
        }
    }
    /// The vector layout `matvec_n` wants.
    fn prep(&self) -> k::Prep {
        k::prep_kind(matches!(self, Mat::Q8(..)))
    }
    /// out[b * ostride + i] = row (rows.start + i) . x_b for `nb` vectors prepared with `prep`.
    /// Safety: out must be valid for those writes, and threads must write disjoint rows.
    #[inline]
    unsafe fn matvec_n(&self, cols: usize, rows: std::ops::Range<usize>, xs: &[f32], nb: usize, out: *mut f32, ostride: usize) {
        match self {
            Mat::Bf16(w) => k::matvec_bf16_n(w, cols, rows, xs, nb, out, ostride),
            Mat::Q8(q, s) => k::matvec_q8_n(q, s, cols, rows, xs, nb, out, ostride),
        }
    }
    /// Rows as f32 (for the batched prompt pass).
    fn rows_f32(&self, cols: usize, rows: std::ops::Range<usize>, out: &mut Vec<f32>) {
        out.clear();
        match self {
            Mat::Bf16(w) => out.extend(w[rows.start * cols..rows.end * cols].iter().map(|&v| bf16_to_f32(v))),
            Mat::Q8(q, s) => {
                let g = cols / k::Q8_GROUP;
                for r in rows {
                    for c in 0..cols {
                        out.push(q[r * cols + c] as f32 * s[r * g + c / k::Q8_GROUP]);
                    }
                }
            }
        }
    }
}

struct Layer<'a> {
    wqkv: Mat<'a>,
    bqkv: Option<Vec<f32>>,
    wo: Mat<'a>,
    w1: Mat<'a>,
    w3: Mat<'a>,
    w2: Mat<'a>,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
}

impl<'a> Layer<'a> {
    fn load(s: &'a Store, p: &str, q8: bool) -> Res<Layer<'a>> {
        let b = format!("{p}.attention.wqkv.bias");
        let (w1, w3) = (Mat::load(s, &format!("{p}.feed_forward.w1.weight"), q8)?, Mat::load(s, &format!("{p}.feed_forward.w3.weight"), q8)?);
        // the gate and up projections share one prepared input
        if matches!(w1, Mat::Q8(..)) != matches!(w3, Mat::Q8(..)) {
            return Err(format!("{p}: w1 and w3 are stored in different precisions; move model.tte aside and run tts-engine fetch again"));
        }
        Ok(Layer {
            wqkv: Mat::load(s, &format!("{p}.attention.wqkv.weight"), q8)?,
            bqkv: if s.has(&b) { Some(s.vec_f32(&b)?) } else { None },
            wo: Mat::load(s, &format!("{p}.attention.wo.weight"), q8)?,
            w1,
            w3,
            w2: Mat::load(s, &format!("{p}.feed_forward.w2.weight"), q8)?,
            attn_norm: s.vec_f32(&format!("{p}.attention_norm.weight"))?,
            ffn_norm: s.vec_f32(&format!("{p}.ffn_norm.weight"))?,
        })
    }
}

/// KV cache of one layer, [kv_head][position][HD].
struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
    cap: usize,
}
impl Kv {
    fn new(cap: usize) -> Kv {
        Kv { k: vec![0.0; KV_HEADS * cap * HD], v: vec![0.0; KV_HEADS * cap * HD], cap }
    }
    #[inline]
    fn at(&self, h: usize, p: usize) -> usize {
        (h * self.cap + p) * HD
    }
}

/// torch's f32 `1 / 1e6 ** (arange(0, 64, 2) / 64)` bit for bit (torch's pow is not correctly
/// rounded, and the phases at position 2047 amplify a 1-ulp difference).
const ROPE_FREQ_BITS: [u32; HD / 2] = [0x3f800000,0x3f263de0,0x3ed7e89b,0x3e8c3504,0x3e361887,0x3dec7fd6,0x3d99940d,0x3d47763f,0x3d0186e3,0x3ca8398b,0x3c5a7bf2,0x3c0de12d,0x3bb8449c,0x3b6f520e,0x3b1b690d,0x3ac9d75c,0x3a83126f,0x3a2a3b44,0x39dd1725,0x398f9272,0x393a7753,0x38f22ce2,0x389d43a4,0x384c3fbe,0x3804a2b2,0x37ac431d,0x375fba4f,0x371148e3,0x36bcb0c1,0x36751070,0x361f23e4,0x35ceaf79];

/// RoPE table [pos][HD/2][cos, sin], computed in f32 and rounded to bf16 like the release.
fn rope_table(len: usize) -> Vec<f32> {
    let mut t = Vec::with_capacity(len * HD);
    let freqs: Vec<f32> = ROPE_FREQ_BITS.iter().map(|&b| f32::from_bits(b)).collect();
    for p in 0..len {
        for &f in &freqs {
            let ph = p as f32 * f;
            t.push(round_bf16((ph as f64).cos() as f32));
            t.push(round_bf16((ph as f64).sin() as f32));
        }
    }
    t
}

#[inline]
fn apply_rope(x: &mut [f32], rope: &[f32]) {
    for i in 0..HD / 2 {
        let (c, s) = (rope[2 * i], rope[2 * i + 1]);
        let (a, b) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = a * c - b * s;
        x[2 * i + 1] = b * c + a * s;
    }
}

/// Rows per work chunk: ~32 KiB of bf16 weights, a multiple of the 4-row kernel block.
fn chunk_rows(cols: usize) -> usize {
    ((16384 / cols).max(4) + 3) / 4 * 4
}

pub struct Model<'a> {
    slow: Vec<Layer<'a>>,
    fast: Vec<Layer<'a>>,
    norm: Vec<f32>,
    fast_norm: Vec<f32>,
    emb: &'a [u16],
    cb_emb: &'a [u16],
    fast_emb: &'a [u16],
    sem_head: &'a [u16],
    fast_out: Mat<'a>,
    rope_slow: Vec<f32>,
    rope_fast: Vec<f32>,
    /// the sequence behind the single-stream API (reset / prefill / step / fast_step)
    seq: Seq,
}

/// One sequence's state: slow and fast KV caches and the next slow position.
pub struct Seq {
    slow_kv: Vec<Kv>,
    fast_kv: Vec<Kv>,
    pub pos: usize,
}

impl Seq {
    pub fn new(capacity: usize) -> Seq {
        let cap = capacity.clamp(1, MAX_SEQ);
        Seq { slow_kv: (0..24).map(|_| Kv::new(cap)).collect(), fast_kv: (0..4).map(|_| Kv::new(NCB)).collect(), pos: 0 }
    }
    /// Starts this sequence from the first `n` positions of `src` (a shared prompt prefix).
    pub fn copy_prefix(&mut self, src: &Seq, n: usize) {
        for (d, s) in self.slow_kv.iter_mut().zip(&src.slow_kv) {
            for h in 0..KV_HEADS {
                let (a, b) = (d.at(h, 0), s.at(h, 0));
                d.k[a..a + n * HD].copy_from_slice(&s.k[b..b + n * HD]);
                d.v[a..a + n * HD].copy_from_slice(&s.v[b..b + n * HD]);
            }
        }
        self.pos = n;
    }
}

/// Per-call scratch for `nb` sequences.
struct Scratch {
    h: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    g: Vec<f32>,
    /// the current product's input vectors in the kernel's layout
    xp: Vec<f32>,
}
impl Scratch {
    fn new(nb: usize) -> Scratch {
        Scratch { h: vec![0.0; nb * DIM], qkv: vec![0.0; nb * QKV], att: vec![0.0; nb * DIM], g: vec![0.0; nb * 2 * FFN], xp: Vec::with_capacity(nb * FFN) }
    }
}

/// One prompt / input position: the text-or-semantic token and the 10 codebook codes.
pub type Column = [u32; NCB + 1];

impl<'a> Model<'a> {
    pub fn load(s: &'a Store, q8: bool) -> Res<Model<'a>> {
        let slow = (0..24).map(|i| Layer::load(s, &format!("layers.{i}"), q8)).collect::<Res<Vec<_>>>()?;
        let fast = (0..4).map(|i| Layer::load(s, &format!("fast_layers.{i}"), q8)).collect::<Res<Vec<_>>>()?;
        Ok(Model {
            slow,
            fast,
            norm: s.vec_f32("norm.weight")?,
            fast_norm: s.vec_f32("fast_norm.weight")?,
            emb: s.bf16("embeddings.weight")?,
            cb_emb: s.bf16("codebook_embeddings.weight")?,
            fast_emb: s.bf16("fast_embeddings.weight")?,
            sem_head: s.bf16("semantic_head")?,
            fast_out: Mat::load(s, "fast_output.weight", q8)?,
            rope_slow: rope_table(MAX_SEQ),
            rope_fast: rope_table(NCB),
            seq: Seq::new(1),
        })
    }

    pub fn reset(&mut self, capacity: usize) {
        if self.seq.slow_kv[0].cap != capacity.clamp(1, MAX_SEQ) {
            self.seq = Seq::new(capacity);
        }
        self.seq.pos = 0;
    }

    fn embed(&self, col: &Column, out: &mut [f32]) {
        let t = col[0] as usize;
        let row = &self.emb[t * DIM..(t + 1) * DIM];
        let mut cb = [0f32; DIM];
        if (SEM_BEGIN..=SEM_END).contains(&t) {
            for i in 0..NCB {
                let r = (col[i + 1] as usize) + i * CB;
                for (a, &b) in cb.iter_mut().zip(&self.cb_emb[r * DIM..(r + 1) * DIM]) {
                    *a += bf16_to_f32(b);
                }
            }
        }
        for j in 0..DIM {
            out[j] = bf16_to_f32(row[j]) + cb[j];
        }
    }

    /// One transformer layer for `nb` sequences, one token each (sequence b at cache index ps[b]).
    /// Each worker takes a ~32 KiB tile of weight rows and applies it to every sequence while it
    /// is in cache, so the weights cross DRAM once per step however many sequences run. With one
    /// sequence this is exactly the single-token decode path.
    #[allow(clippy::too_many_arguments)]
    fn layer_batch(pool: &Pool, l: &Layer, kvs: &mut [&mut Kv], rope: &[f32], ps: &[usize], x: &mut [f32], s: &mut Scratch, kv_only: bool) {
        let nb = ps.len();
        for b in 0..nb {
            k::rmsnorm(&x[b * DIM..(b + 1) * DIM], &l.attn_norm, EPS, &mut s.h[b * DIM..(b + 1) * DIM]);
        }
        {
            k::prep(l.wqkv.prep(), &s.h[..nb * DIM], DIM, &mut s.xp);
            let o = SyncPtr::new(&mut s.qkv);
            let xp = &s.xp;
            pool.run_rows(QKV, chunk_rows(DIM), |r| {
                unsafe { l.wqkv.matvec_n(DIM, r.clone(), xp, nb, o.ptr().add(r.start), QKV) };
                if let Some(bias) = &l.bqkv {
                    for b in 0..nb {
                        let out = unsafe { o.slice(b * QKV + r.start..b * QKV + r.end) };
                        for (v, bb) in out.iter_mut().zip(&bias[r.clone()]) { *v += bb; }
                    }
                }
            });
        }
        for b in 0..nb {
            let p = ps[b];
            let qkv = &mut s.qkv[b * QKV..(b + 1) * QKV];
            let rp = &rope[p * HD..(p + 1) * HD];
            for hh in 0..HEADS + KV_HEADS {
                apply_rope(&mut qkv[hh * HD..(hh + 1) * HD], rp);
            }
            let kv = &mut *kvs[b];
            for kh in 0..KV_HEADS {
                let a = kv.at(kh, p);
                kv.k[a..a + HD].copy_from_slice(&qkv[(HEADS + kh) * HD..(HEADS + kh + 1) * HD]);
                kv.v[a..a + HD].copy_from_slice(&qkv[(HEADS + KV_HEADS + kh) * HD..(HEADS + KV_HEADS + kh + 1) * HD]);
            }
        }
        if kv_only {
            return;
        }
        {
            let o = SyncPtr::new(&mut s.att);
            let kvs: Vec<&Kv> = kvs.iter().map(|k| &**k).collect();
            let qkv = &s.qkv;
            pool.run(|t, n| {
                let mut buf = [0f32; MAX_SEQ];
                for job in split(HEADS * nb, t, n, 1) {
                    let (b, hh) = (job / HEADS, job % HEADS);
                    let (kv, p) = (kvs[b], ps[b]);
                    let sc = &mut buf[..p + 1];
                    let kh = hh / (HEADS / KV_HEADS);
                    let q = &qkv[b * QKV + hh * HD..b * QKV + (hh + 1) * HD];
                    for (j, sv) in sc.iter_mut().enumerate() {
                        let a = kv.at(kh, j);
                        *sv = k::dot(q, &kv.k[a..a + HD]) * 0.125;
                    }
                    k::softmax_inplace(sc);
                    let out = unsafe { o.slice(b * DIM + hh * HD..b * DIM + (hh + 1) * HD) };
                    out.fill(0.0);
                    for (j, &w) in sc.iter().enumerate() {
                        let a = kv.at(kh, j);
                        k::axpy(w, &kv.v[a..a + HD], out);
                    }
                }
            });
        }
        {
            k::prep(l.wo.prep(), &s.att[..nb * DIM], DIM, &mut s.xp);
            let xo = SyncPtr::new(x);
            let xp = &s.xp;
            pool.run_rows(DIM, chunk_rows(DIM), |r| {
                let n = r.len();
                let mut tmp = vec![0f32; nb * n];
                unsafe { l.wo.matvec_n(DIM, r.clone(), xp, nb, tmp.as_mut_ptr(), n) };
                for b in 0..nb {
                    let xs = unsafe { xo.slice(b * DIM + r.start..b * DIM + r.end) };
                    for (a, v) in xs.iter_mut().zip(&tmp[b * n..(b + 1) * n]) { *a += v; }
                }
            });
        }
        for b in 0..nb {
            k::rmsnorm(&x[b * DIM..(b + 1) * DIM], &l.ffn_norm, EPS, &mut s.h[b * DIM..(b + 1) * DIM]);
        }
        {
            k::prep(l.w1.prep(), &s.h[..nb * DIM], DIM, &mut s.xp);
            let go = SyncPtr::new(&mut s.g);
            let xp = &s.xp;
            pool.run_rows(FFN, chunk_rows(2 * DIM), |r| {
                unsafe {
                    l.w1.matvec_n(DIM, r.clone(), xp, nb, go.ptr().add(r.start), 2 * FFN);
                    l.w3.matvec_n(DIM, r.clone(), xp, nb, go.ptr().add(FFN + r.start), 2 * FFN);
                }
                for b in 0..nb {
                    let g0 = b * 2 * FFN;
                    let a = unsafe { go.slice(g0 + r.start..g0 + r.end) };
                    let c = unsafe { go.slice(g0 + FFN + r.start..g0 + FFN + r.end) };
                    for (u, v) in a.iter_mut().zip(c.iter()) { *u = k::silu(*u) * v; }
                }
            });
        }
        {
            let gs: Vec<f32> = (0..nb).flat_map(|b| s.g[b * 2 * FFN..b * 2 * FFN + FFN].iter().copied()).collect();
            k::prep(l.w2.prep(), &gs, FFN, &mut s.xp);
            let xo = SyncPtr::new(x);
            let xp = &s.xp;
            pool.run_rows(DIM, chunk_rows(FFN), |r| {
                let n = r.len();
                let mut tmp = vec![0f32; nb * n];
                unsafe { l.w2.matvec_n(FFN, r.clone(), xp, nb, tmp.as_mut_ptr(), n) };
                for b in 0..nb {
                    let xs = unsafe { xo.slice(b * DIM + r.start..b * DIM + r.end) };
                    for (a, v) in xs.iter_mut().zip(&tmp[b * n..(b + 1) * n]) { *a += v; }
                }
            });
        }
    }

    /// Semantic logits [4096 semantic tokens, EOS] from `nb` normalised hidden states.
    fn semantic_logits(&self, pool: &Pool, hn: &[f32], out: &mut [f32]) {
        let nb = hn.len() / DIM;
        let n = SEM_N + 1;
        let mut xp = Vec::new();
        k::prep(k::prep_kind(false), hn, DIM, &mut xp);
        let o = SyncPtr::new(out);
        let xp = &xp;
        pool.run_rows(n, chunk_rows(DIM), |r| unsafe {
            k::matvec_bf16_n(self.sem_head, DIM, r.clone(), xp, nb, o.ptr().add(r.start), n);
        });
    }

    /// Feeds one column to each sequence at its next position; writes each sequence's semantic
    /// logits (SEM_N + 1 each) and fast-AR input (DIM each).
    pub fn step_batch(&self, pool: &Pool, seqs: &mut [&mut Seq], cols: &[Column], logits: &mut [f32], fast_in: &mut [f32]) {
        let nb = seqs.len();
        let mut x = vec![0f32; nb * DIM];
        for b in 0..nb {
            self.embed(&cols[b], &mut x[b * DIM..(b + 1) * DIM]);
        }
        let ps: Vec<usize> = seqs.iter().map(|s| s.pos).collect();
        let mut s = Scratch::new(nb);
        for li in 0..self.slow.len() {
            let mut kvs: Vec<&mut Kv> = seqs.iter_mut().map(|q| &mut q.slow_kv[li]).collect();
            Self::layer_batch(pool, &self.slow[li], &mut kvs, &self.rope_slow, &ps, &mut x, &mut s, false);
        }
        for (b, q) in seqs.iter_mut().enumerate() {
            q.pos += 1;
            k::rmsnorm(&x[b * DIM..(b + 1) * DIM], &self.norm, EPS, &mut fast_in[b * DIM..(b + 1) * DIM]);
        }
        self.semantic_logits(pool, &fast_in[..nb * DIM], logits);
    }

    /// Fast transformer step at codebook position `p` (0..10) for each sequence (inputs DIM each);
    /// writes CB logits per sequence when p > 0.
    pub fn fast_step_batch(&self, pool: &Pool, seqs: &mut [&mut Seq], x_in: &[f32], p: usize, logits: Option<&mut [f32]>) {
        let nb = seqs.len();
        let mut x = x_in[..nb * DIM].to_vec();
        let ps = vec![p; nb];
        let mut s = Scratch::new(nb);
        let last = self.fast.len() - 1;
        for li in 0..self.fast.len() {
            let mut kvs: Vec<&mut Kv> = seqs.iter_mut().map(|q| &mut q.fast_kv[li]).collect();
            Self::layer_batch(pool, &self.fast[li], &mut kvs, &self.rope_fast, &ps, &mut x, &mut s, p == 0 && li == last && logits.is_none());
        }
        if let Some(out) = logits {
            for b in 0..nb {
                k::rmsnorm(&x[b * DIM..(b + 1) * DIM], &self.fast_norm, EPS, &mut s.h[b * DIM..(b + 1) * DIM]);
            }
            let fo = &self.fast_out;
            k::prep(fo.prep(), &s.h[..nb * DIM], DIM, &mut s.xp);
            let o = SyncPtr::new(out);
            let xp = &s.xp;
            pool.run_rows(CB, chunk_rows(DIM), |r| unsafe {
                fo.matvec_n(DIM, r.clone(), xp, nb, o.ptr().add(r.start), CB);
            });
        }
    }

    /// Single-stream API over the model's own sequence.
    pub fn step(&mut self, pool: &Pool, col: &Column, logits: &mut [f32], fast_in: &mut [f32]) {
        let mut seq = std::mem::replace(&mut self.seq, Seq { slow_kv: Vec::new(), fast_kv: Vec::new(), pos: 0 });
        self.step_batch(pool, &mut [&mut seq], std::slice::from_ref(col), logits, fast_in);
        self.seq = seq;
    }

    pub fn prefill(&mut self, pool: &Pool, cols: &[Column], logits: &mut [f32], fast_in: &mut [f32]) {
        let mut seq = std::mem::replace(&mut self.seq, Seq { slow_kv: Vec::new(), fast_kv: Vec::new(), pos: 0 });
        self.prefill_seq(pool, &mut seq, cols, logits, fast_in);
        self.seq = seq;
    }

    pub fn fast_step(&mut self, pool: &Pool, x_in: &[f32], p: usize, logits: Option<&mut [f32]>) {
        let mut seq = std::mem::replace(&mut self.seq, Seq { slow_kv: Vec::new(), fast_kv: Vec::new(), pos: 0 });
        self.fast_step_batch(pool, &mut [&mut seq], x_in, p, logits);
        self.seq = seq;
    }

    /// Batched prompt pass (weights widened to f32 per thread slice, products by gemm).
    pub fn prefill_seq(&self, pool: &Pool, seq: &mut Seq, cols: &[Column], logits: &mut [f32], fast_in: &mut [f32]) {
        let t_len = cols.len();
        let p0 = seq.pos;
        let mut x = vec![0f32; t_len * DIM];
        for (i, c) in cols.iter().enumerate() {
            self.embed(c, &mut x[i * DIM..(i + 1) * DIM]);
        }
        let mut hbuf = vec![0f32; t_len * DIM];
        let mut qkv = vec![0f32; t_len * QKV];
        let mut att = vec![0f32; t_len * DIM];
        let mut g = vec![0f32; t_len * 2 * FFN];
        // dst[T x rows(out)] (+)= src[T x cols] * W[rows x cols]^T, split over output rows
        // weights are widened to f32 one L2-sized tile at a time, so they cross DRAM once, as bf16
        fn proj(pool: &Pool, w: &Mat, cols: usize, rows: usize, src: &[f32], t_len: usize, dst: &mut [f32], dst_stride: usize, dst_off: usize, acc: bool) {
            let d = SyncPtr(dst.as_mut_ptr());
            let tile = (65536 / cols).clamp(16, 128) / 16 * 16;
            pool.run_rows(rows, tile, |r| {
                let mut wf = Vec::with_capacity(r.len() * cols);
                w.rows_f32(cols, r.clone(), &mut wf);
                unsafe {
                    k::sgemm(t_len, r.len(), cols,
                        d.ptr().add(dst_off + r.start), dst_stride as isize, 1, acc,
                        src.as_ptr(), cols as isize, 1,
                        wf.as_ptr(), 1, cols as isize);
                }
            });
        }
        for (li, l) in self.slow.iter().enumerate() {
            for i in 0..t_len {
                k::rmsnorm(&x[i * DIM..(i + 1) * DIM], &l.attn_norm, EPS, &mut hbuf[i * DIM..(i + 1) * DIM]);
            }
            proj(pool, &l.wqkv, DIM, QKV, &hbuf, t_len, &mut qkv, QKV, 0, false);
            let kv = &mut seq.slow_kv[li];
            for i in 0..t_len {
                let row = &mut qkv[i * QKV..(i + 1) * QKV];
                if let Some(b) = &l.bqkv { for (v, bb) in row.iter_mut().zip(b) { *v += bb; } }
                let rp = &self.rope_slow[(p0 + i) * HD..(p0 + i + 1) * HD];
                for hh in 0..HEADS + KV_HEADS { apply_rope(&mut row[hh * HD..(hh + 1) * HD], rp); }
                for kh in 0..KV_HEADS {
                    let a = kv.at(kh, p0 + i);
                    kv.k[a..a + HD].copy_from_slice(&row[(HEADS + kh) * HD..(HEADS + kh + 1) * HD]);
                    kv.v[a..a + HD].copy_from_slice(&row[(HEADS + KV_HEADS + kh) * HD..(HEADS + KV_HEADS + kh + 1) * HD]);
                }
            }
            {
                let o = SyncPtr::new(&mut att);
                let kv = &*kv;
                let qkv = &qkv;
                pool.run(|t, n| {
                    let mut sc = vec![0f32; p0 + t_len];
                    for job in split(HEADS * t_len, t, n, 1) {
                        let (hh, i) = (job / t_len, job % t_len);
                        let kh = hh / (HEADS / KV_HEADS);
                        let q = &qkv[i * QKV + hh * HD..i * QKV + (hh + 1) * HD];
                        let s = &mut sc[..p0 + i + 1];
                        for (j, sv) in s.iter_mut().enumerate() {
                            let a = kv.at(kh, j);
                            *sv = k::dot(q, &kv.k[a..a + HD]) * 0.125;
                        }
                        k::softmax_inplace(s);
                        let out = unsafe { o.slice(i * DIM + hh * HD..i * DIM + (hh + 1) * HD) };
                        out.fill(0.0);
                        for (j, &w) in s.iter().enumerate() {
                            let a = kv.at(kh, j);
                            k::axpy(w, &kv.v[a..a + HD], out);
                        }
                    }
                });
            }
            proj(pool, &l.wo, DIM, DIM, &att, t_len, &mut x, DIM, 0, true);
            for i in 0..t_len {
                k::rmsnorm(&x[i * DIM..(i + 1) * DIM], &l.ffn_norm, EPS, &mut hbuf[i * DIM..(i + 1) * DIM]);
            }
            proj(pool, &l.w1, DIM, FFN, &hbuf, t_len, &mut g, 2 * FFN, 0, false);
            proj(pool, &l.w3, DIM, FFN, &hbuf, t_len, &mut g, 2 * FFN, FFN, false);
            for i in 0..t_len {
                let row = &mut g[i * 2 * FFN..(i + 1) * 2 * FFN];
                let (a, b) = row.split_at_mut(FFN);
                for (u, v) in a.iter_mut().zip(b.iter()) { *u = k::silu(*u) * v; }
            }
            // w2 consumes the first FFN entries of each 2*FFN row
            {
                let d = SyncPtr(x.as_mut_ptr());
                let w2 = &l.w2;
                let g = &g;
                pool.run_rows(DIM, 16, |r| {
                    let mut wf = Vec::with_capacity(r.len() * FFN);
                    w2.rows_f32(FFN, r.clone(), &mut wf);
                    unsafe {
                        k::sgemm(t_len, r.len(), FFN, d.ptr().add(r.start), DIM as isize, 1, true,
                            g.as_ptr(), (2 * FFN) as isize, 1, wf.as_ptr(), 1, FFN as isize);
                    }
                });
            }
        }
        seq.pos += t_len;
        k::rmsnorm(&x[(t_len - 1) * DIM..], &self.norm, EPS, fast_in);
        self.semantic_logits(pool, fast_in, logits);
    }

    pub fn fast_embed(&self, code: usize, out: &mut [f32]) {
        for (o, &v) in out.iter_mut().zip(&self.fast_emb[code * DIM..(code + 1) * DIM]) {
            *o = bf16_to_f32(v);
        }
    }
}

pub const EOS_TOKEN: u32 = EOS as u32;
pub const SEM_BEGIN_TOKEN: u32 = SEM_BEGIN as u32;
