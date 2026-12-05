//! The Audio8 "Air" neural audio codec (44.1 kHz, 2048 samples per frame of 10 codes), ported from
//! modeling_arktts_codec.py. Everything is causal, so both directions run as exact streams: each
//! layer keeps its own left context (conv history, conv-transpose overlap row, the attention KV of
//! the last window-1 positions and the absolute RoPE position), and any chunking of the input gives
//! the same samples (up to f32 summation order when a push takes a different kernel path).
//! Activations are time-major [time, channels]. Weights are read in place from the mmap'd f32
//! tensors, each element once per product: convs run as one GEMM over im2col columns against the
//! contiguous [co, ci*k] rows, conv-transposes as one GEMM against [ci, co*k] plus an overlap-add
//! (or per-tap GEMMs when the weight is small), and products with few time rows (streaming) use
//! skinny register-blocked kernels instead of the packing gemm.

use crate::kernels;
use crate::pool::{split, Pool, SyncPtr};
use crate::store::{Res, SafeTensors, Store};
use std::ops::Range;
use std::path::Path;

pub const FRAME: usize = 2048;
pub const SAMPLE_RATE: usize = 44100;
const D: usize = 1024;
const HD: usize = 64;
/// Frames per internal step: bounds scratch memory (~5 MB per frame decoded, ~16 MB per frame
/// encoded) while keeping the weight-heavy layers efficient.
const DEC_CHUNK: usize = 8;
const ENC_CHUNK: usize = 16;

/// torch's f32 RoPE frequencies, 1 / 10000^(2i/64), bit-exact (torch's pow is not correctly
/// rounded, and the table is rounded to bf16, so the exact inputs matter).
const FREQ_BITS: [u32; 32] = [
    0x3f800000, 0x3f3ff911, 0x3f0ff59a, 0x3ed7e89b, 0x3ea1e89b, 0x3e72d423, 0x3e361887, 0x3e088d77,
    0x3dcccccd, 0x3d99940d, 0x3d6655c2, 0x3d2cba15, 0x3d0186e3, 0x3cc2434f, 0x3c91ad39, 0x3c5a7bf2,
    0x3c23d70a, 0x3bf5b9b0, 0x3bb8449c, 0x3b8a2e77, 0x3b4f3e38, 0x3b1b690d, 0x3ae91528, 0x3aaec98e,
    0x3a83126f, 0x3a44948c, 0x3a136a16, 0x39dd1725, 0x39a5cb60, 0x3978a815, 0x393a7753, 0x390bd472,
];

// ------------------------------------------------------------------ dev profiling

// Per-stage wall time, summed over calls; dev-parity-codec prints and resets it.
static PROF: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];
const PROF_NAMES: [&str; 12] = ["quant+post", "upsample", "conv0", "block1", "block2", "block3", "block4", "final", "enc-convs", "enc-tf", "enc-down+pre", "enc-quant"];

struct Tick(std::time::Instant);
impl Tick {
    fn new() -> Tick {
        Tick(std::time::Instant::now())
    }
    fn lap(&mut self, slot: usize) {
        let now = std::time::Instant::now();
        PROF[slot].fetch_add((now - self.0).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        self.0 = now;
    }
}

fn prof_take() -> String {
    PROF_NAMES
        .iter()
        .enumerate()
        .map(|(i, n)| format!("{n} {:.0}", PROF[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join(", ")
}

// ------------------------------------------------------------------ parallel helpers

#[derive(Clone, Copy)]
struct Cp(*const f32);
unsafe impl Sync for Cp {}
unsafe impl Send for Cp {}
impl Cp {
    #[inline(always)]
    fn p(&self) -> *const f32 {
        self.0
    }
}

/// Runs f over row ranges on all threads (or inline when the job is small).
fn par_rows<F: Fn(Range<usize>) + Sync>(pool: &Pool, rows: usize, cost_per_row: usize, f: F) {
    if rows == 0 {
        return;
    }
    if pool.threads() == 1 || rows < 2 || rows * cost_per_row < 1 << 14 {
        f(0..rows);
        return;
    }
    pool.run(|tid, nt| {
        let r = split(rows, tid, nt, 1);
        if !r.is_empty() {
            f(r)
        }
    });
}

/// One multi-tap product: dst(i, j) (+)= sum over taps of lhs_tap(i, :) . rhs_tap(:, j), with
/// dst row stride 1 (i = output channel) and column stride dst_cs (j = time).
#[derive(Clone, Copy)]
struct Mm {
    m: usize,
    n: usize,
    k: usize,
    lhs: Cp,
    lhs_rs: isize,
    lhs_cs: isize,
    rhs: Cp,
    rhs_rs: isize,
    rhs_cs: isize,
    dst: SyncPtr<f32>,
    dst_cs: isize,
}

#[derive(Clone, Copy)]
struct Tap {
    l: isize,
    r: isize,
    d: isize,
}

/// Splits the product over threads along whichever side is larger (so the redundant packing of
/// the other operand is the smaller one), initialises every touched dst column at the offsets in
/// inits with the bias (or zero; or adds the bias when accumulating), then accumulates the taps.
fn mm(pool: &Pool, g: Mm, taps: &[Tap], inits: &[isize], bias: Option<&[f32]>, acc: bool) {
    let flops = g.m * g.n * g.k * taps.len();
    let split_m = g.m >= g.n;
    let work = |tid: usize, nt: usize| {
        let (mr, nr) = if split_m {
            (split(g.m, tid, nt, if g.m >= 32 * nt { 16 } else { 4 }), 0..g.n)
        } else {
            (0..g.m, split(g.n, tid, nt, 4))
        };
        if mr.is_empty() || nr.is_empty() {
            return;
        }
        unsafe {
            if !acc || bias.is_some() {
                for &d in inits {
                    for t in nr.clone() {
                        let row = std::slice::from_raw_parts_mut(g.dst.ptr().offset(d + t as isize * g.dst_cs).add(mr.start), mr.len());
                        match (bias, acc) {
                            (Some(b), true) => row.iter_mut().zip(&b[mr.clone()]).for_each(|(o, &v)| *o += v),
                            (Some(b), false) => row.copy_from_slice(&b[mr.clone()]),
                            (None, _) => row.fill(0.0),
                        }
                    }
                }
            }
            for tp in taps {
                kernels::sgemm(
                    mr.len(), nr.len(), g.k,
                    g.dst.ptr().offset(tp.d + nr.start as isize * g.dst_cs + mr.start as isize), 1, g.dst_cs, true,
                    g.lhs.p().offset(tp.l + mr.start as isize * g.lhs_rs), g.lhs_rs, g.lhs_cs,
                    g.rhs.p().offset(tp.r + nr.start as isize * g.rhs_cs), g.rhs_rs, g.rhs_cs,
                );
            }
        }
    };
    if pool.threads() == 1 || flops < 1 << 16 {
        work(0, 1)
    } else {
        pool.run(work)
    }
}

/// out[n x o] (+)= x[n x i] . w[o x i]^T (+ bias): a torch Linear on time-major rows.
#[allow(clippy::too_many_arguments)]
fn linear(pool: &Pool, x: &[f32], n: usize, w: &[f32], o: usize, bias: Option<&[f32]>, out: &mut [f32], acc: bool) {
    let i = w.len() / o;
    debug_assert!(x.len() >= n * i && out.len() >= n * o);
    if n <= SKINNY {
        return skinny_dot(pool, o, n, i, w, i, x, i, out, o, bias, acc);
    }
    let g = Mm {
        m: o, n, k: i,
        lhs: Cp(w.as_ptr()), lhs_rs: i as isize, lhs_cs: 1,
        rhs: Cp(x.as_ptr()), rhs_rs: 1, rhs_cs: i as isize,
        dst: SyncPtr::new(out), dst_cs: o as isize,
    };
    mm(pool, g, &[Tap { l: 0, r: 0, d: 0 }], &[0], bias, acc);
}

// ------------------------------------------------------------------ skinny products
// Few time rows against a big weight: the gemm crate's packing costs more than the math there, so
// these stream each weight element once from memory with register-blocked FMA tiles. Written for
// auto-vectorisation (8-lane arrays); x86 gets an AVX2+FMA compiled copy.

/// Below this many time rows, products go to the skinny kernels.
const SKINNY: usize = 48;
const L: usize = 8;
type V = [f32; L];
const KC: usize = 4096;

#[inline(always)]
fn madd<const F: bool>(a: f32, b: f32, c: f32) -> f32 {
    if F { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
unsafe fn ldv(p: *const f32) -> V {
    std::ptr::read_unaligned(p as *const V)
}

/// out[t*ldo + o] += sum_k a[o*lda + k] * b[t*ldb + k] for o in os, t in 0..n.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_tile<const F: bool>(os: Range<usize>, n: usize, k: usize, a: *const f32, lda: usize, b: *const f32, ldb: usize, out: *mut f32, ldo: usize) {
    let mut k0 = 0;
    while k0 < k {
        let k1 = (k0 + KC).min(k);
        let mut o = os.start;
        while o < os.end {
            let op: [usize; 4] = std::array::from_fn(|p| (o + p).min(os.end - 1));
            let ap: [*const f32; 4] = std::array::from_fn(|p| a.add(op[p] * lda));
            let mut t = 0;
            while t < n {
                let tp: [usize; 2] = std::array::from_fn(|q| (t + q).min(n - 1));
                let bp: [*const f32; 2] = std::array::from_fn(|q| b.add(tp[q] * ldb));
                let mut s = [[[0f32; L]; 2]; 4];
                let mut i = k0;
                while i + L <= k1 {
                    let av: [V; 4] = std::array::from_fn(|p| ldv(ap[p].add(i)));
                    let bv: [V; 2] = std::array::from_fn(|q| ldv(bp[q].add(i)));
                    for p in 0..4 {
                        for q in 0..2 {
                            for l in 0..L {
                                s[p][q][l] = madd::<F>(av[p][l], bv[q][l], s[p][q][l]);
                            }
                        }
                    }
                    i += L;
                }
                for p in 0..4 {
                    if o + p >= os.end {
                        break;
                    }
                    for q in 0..2 {
                        if t + q >= n {
                            break;
                        }
                        let h = &s[p][q];
                        let mut v = ((h[0] + h[4]) + (h[2] + h[6])) + ((h[1] + h[5]) + (h[3] + h[7]));
                        for j in i..k1 {
                            v += *ap[p].add(j) * *bp[q].add(j);
                        }
                        *out.add(tp[q] * ldo + op[p]) += v;
                    }
                }
                t += 2;
            }
            o += 4;
        }
        k0 = k1;
    }
}

/// y[t*ldy + r] = sum_c x[t*ldx + c] * w[c*ldw + r] for r in rs (multiple of 16), t in 0..n.
/// Sweeps ci in tiles of CT rows; within a tile, adjacent 16-wide r-blocks walk each weight row
/// sequentially, the CT x 16 block stays in L1 for all time rows, and partial sums live in y.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn axpy_tile<const F: bool>(rs: Range<usize>, n: usize, ci: usize, x: *const f32, ldx: usize, w: *const f32, ldw: usize, y: *mut f32, ldy: usize) {
    const CT: usize = 64;
    let mut c0 = 0;
    while c0 < ci {
        let c1 = (c0 + CT).min(ci);
        let mut r = rs.start;
        while r < rs.end {
            let mut t = 0;
            while t < n {
                let tp: [usize; 4] = std::array::from_fn(|p| (t + p).min(n - 1));
                let xp: [*const f32; 4] = std::array::from_fn(|p| x.add(tp[p] * ldx));
                let mut s = [[[0f32; L]; 2]; 4];
                if c0 > 0 {
                    for p in 0..4 {
                        let yp = y.add(tp[p] * ldy + r);
                        s[p][0] = ldv(yp);
                        s[p][1] = ldv(yp.add(L));
                    }
                }
                let mut wp = w.add(c0 * ldw + r);
                for c in c0..c1 {
                    let w0 = ldv(wp);
                    let w1 = ldv(wp.add(L));
                    for p in 0..4 {
                        let xv = *xp[p].add(c);
                        for l in 0..L {
                            s[p][0][l] = madd::<F>(xv, w0[l], s[p][0][l]);
                            s[p][1][l] = madd::<F>(xv, w1[l], s[p][1][l]);
                        }
                    }
                    wp = wp.add(ldw);
                }
                for p in 0..4 {
                    if t + p >= n {
                        break;
                    }
                    let yp = y.add(tp[p] * ldy + r);
                    std::ptr::write_unaligned(yp as *mut V, s[p][0]);
                    std::ptr::write_unaligned(yp.add(L) as *mut V, s[p][1]);
                }
                t += 4;
            }
            r += 16;
        }
        c0 = c1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_tile_avx2(os: Range<usize>, n: usize, k: usize, a: *const f32, lda: usize, b: *const f32, ldb: usize, out: *mut f32, ldo: usize) {
    dot_tile::<true>(os, n, k, a, lda, b, ldb, out, ldo)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn axpy_tile_avx2(rs: Range<usize>, n: usize, ci: usize, x: *const f32, ldx: usize, w: *const f32, ldw: usize, y: *mut f32, ldy: usize) {
    axpy_tile::<true>(rs, n, ci, x, ldx, w, ldw, y, ldy)
}

#[allow(clippy::too_many_arguments)]
unsafe fn dot_any(os: Range<usize>, n: usize, k: usize, a: *const f32, lda: usize, b: *const f32, ldb: usize, out: *mut f32, ldo: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if kernels::isa() == kernels::Isa::Avx2 {
            return dot_tile_avx2(os, n, k, a, lda, b, ldb, out, ldo);
        }
        dot_tile::<false>(os, n, k, a, lda, b, ldb, out, ldo)
    }
    #[cfg(not(target_arch = "x86_64"))]
    dot_tile::<true>(os, n, k, a, lda, b, ldb, out, ldo)
}

#[allow(clippy::too_many_arguments)]
unsafe fn axpy_any(rs: Range<usize>, n: usize, ci: usize, x: *const f32, ldx: usize, w: *const f32, ldw: usize, y: *mut f32, ldy: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if kernels::isa() == kernels::Isa::Avx2 {
            return axpy_tile_avx2(rs, n, ci, x, ldx, w, ldw, y, ldy);
        }
        axpy_tile::<false>(rs, n, ci, x, ldx, w, ldw, y, ldy)
    }
    #[cfg(not(target_arch = "x86_64"))]
    axpy_tile::<true>(rs, n, ci, x, ldx, w, ldw, y, ldy)
}

/// out[t, o] (= bias | += bias) += a[o, :] . b[t, :] for t < n, o < m; split over o.
#[allow(clippy::too_many_arguments)]
fn skinny_dot(pool: &Pool, m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], ldb: usize, out: &mut [f32], ldo: usize, bias: Option<&[f32]>, acc: bool) {
    debug_assert!(a.len() >= (m - 1) * lda + k && b.len() >= (n - 1) * ldb + k && out.len() >= (n - 1) * ldo + m);
    let (ap, bp, op) = (Cp(a.as_ptr()), Cp(b.as_ptr()), SyncPtr::new(out));
    let work = |tid: usize, nt: usize| {
        let os = split(m, tid, nt, 4);
        if os.is_empty() {
            return;
        }
        unsafe {
            for t in 0..n {
                let row = std::slice::from_raw_parts_mut(op.ptr().add(t * ldo + os.start), os.len());
                match (bias, acc) {
                    (Some(bv), true) => row.iter_mut().zip(&bv[os.clone()]).for_each(|(o, &v)| *o += v),
                    (Some(bv), false) => row.copy_from_slice(&bv[os.clone()]),
                    (None, false) => row.fill(0.0),
                    (None, true) => {}
                }
            }
            dot_any(os, n, k, ap.p(), lda, bp.p(), ldb, op.ptr(), ldo);
        }
    };
    if pool.threads() == 1 || m * n * k < 1 << 16 {
        work(0, 1)
    } else {
        pool.run(work)
    }
}

/// y[t, r] = x[t, :] . w[:, r] for t < n, r < mk (mk % 16 == 0); split over r.
#[allow(clippy::too_many_arguments)]
fn skinny_axpy(pool: &Pool, mk: usize, n: usize, ci: usize, x: &[f32], ldx: usize, w: &[f32], y: &mut [f32]) {
    debug_assert!(mk.is_multiple_of(16) && w.len() >= ci * mk && y.len() >= n * mk);
    let (xp, wp, yp) = (Cp(x.as_ptr()), Cp(w.as_ptr()), SyncPtr::new(y));
    let work = |tid: usize, nt: usize| {
        let rs = split(mk, tid, nt, 16);
        if !rs.is_empty() {
            unsafe { axpy_any(rs, n, ci, xp.p(), ldx, wp.p(), mk, yp.ptr(), mk) }
        }
    };
    if pool.threads() == 1 || mk * n * ci < 1 << 16 {
        work(0, 1)
    } else {
        pool.run(work)
    }
}

// ------------------------------------------------------------------ elementwise math

/// sin(v)^2 in f32, vectorisable: v = k*pi + r (Cody-Waite, exact for |v| < ~1e4), sin(r) by its
/// Taylor series through r^13 on [-pi/2, pi/2]; the sign of sin is irrelevant once squared.
#[inline(always)]
fn sin2(v: f32) -> f32 {
    const INV_PI: f32 = std::f32::consts::FRAC_1_PI;
    const MAGIC: f32 = 12582912.0;
    const PI_A: f32 = 3.140625;
    const PI_B: f32 = f32::from_bits(0x3a7d_a000); // 0.00096750259399414, 12 significant bits
    const PI_C: f32 = 1.509_958e-7;
    let k = (v * INV_PI + MAGIC) - MAGIC;
    let r = ((v - k * PI_A) - k * PI_B) - k * PI_C;
    let r2 = r * r;
    let p = 1.0 / 6227020800.0f32;
    let p = -1.0 / 39916800.0 + r2 * p;
    let p = 1.0 / 362880.0 + r2 * p;
    let p = -1.0 / 5040.0 + r2 * p;
    let p = 1.0 / 120.0 + r2 * p;
    let p = -1.0 / 6.0 + r2 * p;
    let s = r + r * r2 * p;
    s * s
}

/// Returns false when some |alpha*x| is beyond the range where sin2 is exact; the caller then
/// recomputes the row with snake_row_exact.
#[inline(always)]
fn snake_row_impl(x: &[f32], a: &[f32], inv: &[f32], out: &mut [f32]) -> bool {
    let mut big = 0u32;
    for (((o, &v), &al), &iv) in out.iter_mut().zip(x).zip(a).zip(inv) {
        let u = al * v;
        big |= (u.abs() > 8192.0) as u32;
        *o = v + iv * sin2(u);
    }
    big == 0
}

#[cold]
fn snake_row_exact(x: &[f32], a: &[f32], inv: &[f32], out: &mut [f32]) {
    for (((o, &v), &al), &iv) in out.iter_mut().zip(x).zip(a).zip(inv) {
        let s = ((al * v) as f64).sin() as f32;
        *o = v + iv * (s * s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn snake_row_avx2(x: &[f32], a: &[f32], inv: &[f32], out: &mut [f32]) -> bool {
    snake_row_impl(x, a, inv, out)
}

/// out = x + 1/(alpha + 1e-9) * sin(alpha * x)^2 per channel.
#[inline]
fn snake_row(x: &[f32], a: &[f32], inv: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    let ok = if kernels::isa() == kernels::Isa::Avx2 { unsafe { snake_row_avx2(x, a, inv, out) } } else { snake_row_impl(x, a, inv, out) };
    #[cfg(not(target_arch = "x86_64"))]
    let ok = snake_row_impl(x, a, inv, out);
    if !ok {
        snake_row_exact(x, a, inv, out);
    }
}

/// erf in f64 (|err| < 1e-14): Maclaurin series below 2.5, the Laplace continued fraction above.
fn erf64(x: f64) -> f64 {
    let a = x.abs();
    let r = if a < 2.5 {
        let z2 = a * a;
        let (mut term, mut s) = (a, a);
        for n in 1..90 {
            term *= -z2 / n as f64;
            let t = term / (2 * n + 1) as f64;
            s += t;
            if t.abs() < 1e-17 * s.abs() {
                break;
            }
        }
        s * std::f64::consts::FRAC_2_SQRT_PI
    } else {
        let mut t = a;
        for k in (1..=60).rev() {
            t = a + (k as f64 * 0.5) / t;
        }
        1.0 - (-a * a).exp() / (std::f64::consts::PI.sqrt() * t)
    };
    if x < 0.0 { -r } else { r }
}

#[inline]
fn gelu(v: f32) -> f32 {
    let x = v as f64;
    (0.5 * x * (1.0 + erf64(x * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

fn rmsnorm_rows(pool: &Pool, x: &mut [f32], n: usize, w: &[f32]) {
    let c = w.len();
    let p = SyncPtr::new(x);
    par_rows(pool, n, c * 4, |r| {
        let xs = unsafe { p.slice(r.start * c..r.end * c) };
        let mut tmp = vec![0f32; c];
        for row in xs.chunks_exact_mut(c) {
            rms_one(row, w, &mut tmp);
            row.copy_from_slice(&tmp);
        }
    });
}

#[inline]
fn rms_one(x: &[f32], w: &[f32], out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + 1e-5).sqrt();
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = v * r * g;
    }
}

// ------------------------------------------------------------------ layers

struct Snake {
    a: Vec<f32>,
    inv: Vec<f32>,
}
impl Snake {
    fn load(s: &Store, name: &str) -> Res<Snake> {
        let a = s.f32(name)?.to_vec();
        let inv = a.iter().map(|&v| 1.0 / (v + 1e-9f32)).collect();
        Ok(Snake { a, inv })
    }
    /// out[t] = snake(x[t]) for n rows.
    fn apply(&self, pool: &Pool, x: &[f32], n: usize, out: &mut [f32]) {
        let c = self.a.len();
        let (xp, op) = (Cp(x.as_ptr()), SyncPtr::new(out));
        par_rows(pool, n, c * 24, |r| unsafe {
            let xs = std::slice::from_raw_parts(xp.p().add(r.start * c), r.len() * c);
            let os = op.slice(r.start * c..r.end * c);
            for (xr, or) in xs.chunks_exact(c).zip(os.chunks_exact_mut(c)) {
                snake_row(xr, &self.a, &self.inv, or);
            }
        });
    }
    fn apply_inplace(&self, pool: &Pool, x: &mut [f32], n: usize) {
        let c = self.a.len();
        let p = SyncPtr::new(x);
        par_rows(pool, n, c * 24, |r| {
            let xs = unsafe { p.slice(r.start * c..r.end * c) };
            let mut tmp = vec![0f32; c];
            for row in xs.chunks_exact_mut(c) {
                snake_row(row, &self.a, &self.inv, &mut tmp);
                row.copy_from_slice(&tmp);
            }
        });
    }
}

/// Causal Conv1d (torch weight [co, ci, k]), left padding (k-1)*dil + 1 - stride.
struct Conv<'a> {
    w: &'a [f32],
    b: &'a [f32],
    ci: usize,
    co: usize,
    k: usize,
    dil: usize,
    stride: usize,
}
impl<'a> Conv<'a> {
    fn load(s: &'a Store, p: &str, stride: usize, dil: usize) -> Res<Conv<'a>> {
        let sh = s.shape(&format!("{p}.weight"))?;
        Ok(Conv { w: s.f32(&format!("{p}.weight"))?, b: s.f32(&format!("{p}.bias"))?, co: sh[0], ci: sh[1], k: sh[2], dil, stride })
    }
    fn ctx(&self) -> usize {
        (self.k - 1) * self.dil + 1 - self.stride
    }
    /// xp: ctx + n_out*stride rows of ci (left context first) -> out: n_out rows of co.
    /// k > 1 runs as one GEMM over im2col columns against the contiguous [co, ci*k] weight rows,
    /// so every weight is read once per call.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, pool: &Pool, xp: &[f32], n_out: usize, out: &mut [f32], acc: bool, col: &mut Vec<f32>) {
        let (ci, k, co) = (self.ci, self.k, self.co);
        debug_assert!(xp.len() >= (self.ctx() + n_out * self.stride) * ci);
        debug_assert!(out.len() >= n_out * co);
        if n_out == 0 {
            return;
        }
        let dst = SyncPtr::new(out);
        if k == 1 && self.stride == 1 && n_out <= SKINNY {
            return skinny_dot(pool, co, n_out, ci, self.w, ci, xp, ci, out, co, Some(self.b), acc);
        }
        if ci == 1 || k == 1 {
            // ci == 1: taps are the inner dimension, rhs(tap, t) = xp[t*stride + tap*dil];
            // k == 1: a plain product over channels.
            let (kk, rrs, rcs) = if ci == 1 { (k, self.dil, self.stride) } else { (ci, 1, self.stride * ci) };
            let g = Mm {
                m: co, n: n_out, k: kk,
                lhs: Cp(self.w.as_ptr()), lhs_rs: kk as isize, lhs_cs: 1,
                rhs: Cp(xp.as_ptr()), rhs_rs: rrs as isize, rhs_cs: rcs as isize,
                dst, dst_cs: co as isize,
            };
            return mm(pool, g, &[Tap { l: 0, r: 0, d: 0 }], &[0], Some(self.b), acc);
        }
        let kk = ci * k;
        let (stride, dil) = (self.stride, self.dil);
        let fill = |t0: usize, t1: usize, colp: *mut f32| unsafe {
            for t in t0..t1 {
                let row = std::slice::from_raw_parts_mut(colp.add((t - t0) * kk), kk);
                for tap in 0..k {
                    let src = &xp[(t * stride + tap * dil) * ci..][..ci];
                    for (c, &v) in src.iter().enumerate() {
                        *row.get_unchecked_mut(c * k + tap) = v;
                    }
                }
            }
        };
        let bias = self.b;
        let init = |t0: usize, t1: usize| unsafe {
            for t in t0..t1 {
                let row = std::slice::from_raw_parts_mut(dst.ptr().add(t * co), co);
                if acc {
                    row.iter_mut().zip(bias).for_each(|(o, &v)| *o += v);
                } else {
                    row.copy_from_slice(bias);
                }
            }
        };
        let wp = Cp(self.w.as_ptr());
        if co >= n_out {
            // weight-heavy: shared im2col, threads split the output channels
            ensure(col, n_out * kk);
            let cp = SyncPtr::new(col);
            par_rows(pool, n_out, kk, |r| fill(r.start, r.end, unsafe { cp.ptr().add(r.start * kk) }));
            if n_out <= SKINNY {
                return skinny_dot(pool, co, n_out, kk, self.w, kk, &col[..n_out * kk], kk, out, co, Some(self.b), acc);
            }
            init(0, n_out);
            let g = Mm {
                m: co, n: n_out, k: kk,
                lhs: wp, lhs_rs: kk as isize, lhs_cs: 1,
                rhs: Cp(cp.ptr()), rhs_rs: 1, rhs_cs: kk as isize,
                dst, dst_cs: co as isize,
            };
            return mm(pool, g, &[Tap { l: 0, r: 0, d: 0 }], &[], None, true);
        }
        // activation-heavy: threads take time ranges, im2col tile by tile into private scratch
        let tn = (262144 / kk).clamp(32, 256) / 8 * 8;
        let nt = pool.threads();
        ensure(col, nt * tn * kk);
        let cp = SyncPtr::new(col);
        pool.run(|tid, nt| {
            let r = split(n_out, tid, nt, 8);
            let mine = unsafe { cp.ptr().add(tid * tn * kk) };
            let mut t0 = r.start;
            while t0 < r.end {
                let t1 = (t0 + tn).min(r.end);
                fill(t0, t1, mine);
                init(t0, t1);
                unsafe {
                    kernels::sgemm(co, t1 - t0, kk, dst.ptr().add(t0 * co), 1, co as isize, true, wp.p(), kk as isize, 1, mine, 1, kk as isize);
                }
                t0 = t1;
            }
        });
    }
}

/// Causal ConvTranspose1d (torch weight [ci, co, k], k = s or 2s), cropping the last k - s outputs:
/// out[t*s + j] = b + x[t] W[:, :, j] + x[t-1] W[:, :, j+s].
struct ConvT<'a> {
    w: &'a [f32],
    b: &'a [f32],
    ci: usize,
    co: usize,
    k: usize,
    s: usize,
    /// Small (cache-resident) weights: per-tap GEMMs written straight into the strided output,
    /// carrying the previous input row; otherwise the Y form, carrying the previous Y row.
    direct: bool,
}
impl<'a> ConvT<'a> {
    fn load(s: &'a Store, p: &str, stride: usize) -> Res<ConvT<'a>> {
        let sh = s.shape(&format!("{p}.weight"))?;
        let direct = sh[2] > stride && sh.iter().product::<usize>() * 4 <= 4 << 20;
        Ok(ConvT { w: s.f32(&format!("{p}.weight"))?, b: s.f32(&format!("{p}.bias"))?, ci: sh[0], co: sh[1], k: sh[2], s: stride, direct })
    }
    /// Streaming state size: the previous input row (direct) or Y row when the kernel overlaps
    /// the next frame.
    fn carry(&self) -> usize {
        match (self.k > self.s, self.direct) {
            (false, _) => 0,
            (true, true) => self.ci,
            (true, false) => self.co * self.k,
        }
    }
    /// Direct form. xp: the carried input row, then n rows of ci -> out: n*s rows of co.
    fn run_direct(&self, pool: &Pool, xp: &[f32], n: usize, out: &mut [f32]) {
        let (ci, co, k, s) = (self.ci, self.co, self.k, self.s);
        debug_assert!(xp.len() >= (1 + n) * ci && out.len() >= n * s * co && k == 2 * s);
        let g = Mm {
            m: co, n, k: ci,
            lhs: Cp(self.w.as_ptr()), lhs_rs: k as isize, lhs_cs: (co * k) as isize,
            rhs: Cp(xp.as_ptr()), rhs_rs: 1, rhs_cs: ci as isize,
            dst: SyncPtr::new(out), dst_cs: (s * co) as isize,
        };
        let mut taps = Vec::with_capacity(k);
        let mut inits = Vec::with_capacity(s);
        for j in 0..s {
            inits.push((j * co) as isize);
            taps.push(Tap { l: j as isize, r: ci as isize, d: (j * co) as isize });
            taps.push(Tap { l: (j + s) as isize, r: 0, d: (j * co) as isize });
        }
        mm(pool, g, &taps, &inits, Some(self.b), false);
    }
    /// x: n rows of ci -> out: n*s rows of co.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, pool: &Pool, x: &[f32], n: usize, out: &mut [f32], carry: &mut [f32], y: &mut Vec<f32>) {
        let (ci, co, k, s) = (self.ci, self.co, self.k, self.s);
        let mk = co * k;
        debug_assert!(x.len() >= n * ci && out.len() >= n * s * co);
        if n == 0 {
            return;
        }
        ensure(y, n * mk);
        let g = Mm {
            m: mk, n, k: ci,
            lhs: Cp(self.w.as_ptr()), lhs_rs: 1, lhs_cs: mk as isize,
            rhs: Cp(x.as_ptr()), rhs_rs: 1, rhs_cs: ci as isize,
            dst: SyncPtr::new(y), dst_cs: mk as isize,
        };
        if n <= SKINNY && mk % 16 == 0 {
            skinny_axpy(pool, mk, n, ci, x, ci, self.w, y);
        } else {
            mm(pool, g, &[Tap { l: 0, r: 0, d: 0 }], &[0], None, false);
        }
        let (yp, op) = (Cp(y.as_ptr()), SyncPtr::new(out));
        let cr = Cp(carry.as_ptr());
        let overlap = k > s;
        par_rows(pool, n, s * co * 2, |r| unsafe {
            for t in r {
                let cur = std::slice::from_raw_parts(yp.p().add(t * mk), mk);
                let prev = if !overlap { cur } else if t == 0 { std::slice::from_raw_parts(cr.p(), mk) } else { std::slice::from_raw_parts(yp.p().add((t - 1) * mk), mk) };
                for j in 0..s {
                    let o = op.slice((t * s + j) * co..(t * s + j + 1) * co);
                    if overlap {
                        for (c, ov) in o.iter_mut().enumerate() {
                            *ov = self.b[c] + (cur[c * k + j] + prev[c * k + j + s]);
                        }
                    } else {
                        for (c, ov) in o.iter_mut().enumerate() {
                            *ov = self.b[c] + cur[c * k + j];
                        }
                    }
                }
            }
        });
        if overlap {
            carry.copy_from_slice(&y[(n - 1) * mk..n * mk]);
        }
    }
}

/// Fills xp = [state; snake(x) or x], the input of a conv with ctx rows of left context.
fn stage(pool: &Pool, st: &[f32], x: &[f32], n: usize, c: usize, snake: Option<&Snake>, xp: &mut Vec<f32>) {
    let ctx = st.len() / c;
    ensure(xp, (ctx + n) * c);
    xp[..ctx * c].copy_from_slice(st);
    match snake {
        Some(sn) => sn.apply(pool, x, n, &mut xp[ctx * c..(ctx + n) * c]),
        None => xp[ctx * c..(ctx + n) * c].copy_from_slice(&x[..n * c]),
    }
}

/// Keeps the last ctx rows of xp (ctx + n rows) as the new state.
fn keep(st: &mut [f32], xp: &[f32], n: usize, c: usize) {
    let ctx = st.len() / c;
    st.copy_from_slice(&xp[n * c..(n + ctx) * c]);
}

fn ensure(v: &mut Vec<f32>, n: usize) {
    if v.len() < n {
        v.resize(n, 0.0);
    }
}

/// (snake) + causal conv with persistent left context: n_in rows of x -> n_in/stride rows of out.
#[allow(clippy::too_many_arguments)]
fn conv_layer(pool: &Pool, conv: &Conv, snake: Option<&Snake>, x: &[f32], n_in: usize, st: &mut [f32], b: &mut Bufs, out: &mut [f32], acc: bool) {
    let n_out = n_in / conv.stride;
    if st.is_empty() && snake.is_none() {
        return conv.run(pool, x, n_out, out, acc, &mut b.col);
    }
    stage(pool, st, x, n_in, conv.ci, snake, &mut b.xp);
    conv.run(pool, &b.xp, n_out, out, acc, &mut b.col);
    keep(st, &b.xp, n_in, conv.ci);
}

#[allow(clippy::too_many_arguments)]
fn convt_layer(pool: &Pool, conv: &ConvT, snake: Option<&Snake>, x: &[f32], n: usize, carry: &mut [f32], b: &mut Bufs, out: &mut [f32]) {
    if conv.direct {
        stage(pool, carry, x, n, conv.ci, snake, &mut b.xp);
        conv.run_direct(pool, &b.xp, n, out);
        keep(carry, &b.xp, n, conv.ci);
        return;
    }
    match snake {
        None => conv.run(pool, x, n, out, carry, &mut b.col),
        Some(_) => {
            stage(pool, &[], x, n, conv.ci, snake, &mut b.xp);
            conv.run(pool, &b.xp, n, out, carry, &mut b.col);
        }
    }
}

struct ResUnit<'a> {
    s1: Snake,
    c1: Conv<'a>,
    s2: Snake,
    c2: Conv<'a>,
}
impl<'a> ResUnit<'a> {
    fn load(s: &'a Store, p: &str, dil: usize) -> Res<ResUnit<'a>> {
        Ok(ResUnit {
            s1: Snake::load(s, &format!("{p}.block.0.alpha"))?,
            c1: Conv::load(s, &format!("{p}.block.1.conv"), 1, dil)?,
            s2: Snake::load(s, &format!("{p}.block.2.alpha"))?,
            c2: Conv::load(s, &format!("{p}.block.3.conv"), 1, 1)?,
        })
    }
    fn state(&self) -> Vec<f32> {
        vec![0.0; self.c1.ctx() * self.c1.ci]
    }
    /// x += conv1x1(snake(conv7(snake(x)))), in place.
    fn run(&self, pool: &Pool, x: &mut [f32], n: usize, st: &mut [f32], b: &mut Bufs) {
        let c = self.c1.co;
        let mut h = std::mem::take(&mut b.h);
        ensure(&mut h, n * c);
        conv_layer(pool, &self.c1, Some(&self.s1), x, n, st, b, &mut h[..n * c], false);
        self.s2.apply_inplace(pool, &mut h[..n * c], n);
        self.c2.run(pool, &h[..n * c], n, x, true, &mut b.col);
        b.h = h;
    }
}

struct ConvNext<'a> {
    dw: Vec<f32>, // [7][D], transposed from [D, 1, 7]
    dw_b: &'a [f32],
    ln_w: &'a [f32],
    ln_b: &'a [f32],
    w1: &'a [f32],
    b1: &'a [f32],
    w2: &'a [f32],
    b2: &'a [f32],
    gamma: &'a [f32],
}
impl<'a> ConvNext<'a> {
    fn load(s: &'a Store, p: &str) -> Res<ConvNext<'a>> {
        let w = s.f32(&format!("{p}.dwconv.conv.weight"))?;
        let mut dw = vec![0f32; 7 * D];
        for c in 0..D {
            for t in 0..7 {
                dw[t * D + c] = w[c * 7 + t];
            }
        }
        Ok(ConvNext {
            dw,
            dw_b: s.f32(&format!("{p}.dwconv.conv.bias"))?,
            ln_w: s.f32(&format!("{p}.norm.weight"))?,
            ln_b: s.f32(&format!("{p}.norm.bias"))?,
            w1: s.f32(&format!("{p}.pwconv1.weight"))?,
            b1: s.f32(&format!("{p}.pwconv1.bias"))?,
            w2: s.f32(&format!("{p}.pwconv2.weight"))?,
            b2: s.f32(&format!("{p}.pwconv2.bias"))?,
            gamma: s.f32(&format!("{p}.gamma"))?,
        })
    }
    /// x += gamma * pw2(gelu(pw1(layernorm(dwconv7(x))))), in place; st: 6 rows of history.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, pool: &Pool, x: &mut [f32], n: usize, st: &mut [f32], b: &mut Bufs) {
        let (xp, y, h) = (&mut b.xp, &mut b.t, &mut b.h);
        stage(pool, st, x, n, D, None, xp);
        ensure(y, n * D);
        {
            let (xpp, yp) = (Cp(xp.as_ptr()), SyncPtr::new(&mut y[..n * D]));
            par_rows(pool, n, D * 16, |r| unsafe {
                for t in r {
                    let o = yp.slice(t * D..(t + 1) * D);
                    o.copy_from_slice(self.dw_b);
                    for tap in 0..7 {
                        let xr = std::slice::from_raw_parts(xpp.p().add((t + tap) * D), D);
                        let w = &self.dw[tap * D..(tap + 1) * D];
                        for ((ov, &xv), &wv) in o.iter_mut().zip(xr).zip(w) {
                            *ov += wv * xv;
                        }
                    }
                    // LayerNorm (eps 1e-6, biased variance)
                    let mean = o.iter().sum::<f32>() / D as f32;
                    let var = o.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / D as f32;
                    let rstd = 1.0 / (var + 1e-6).sqrt();
                    for ((ov, &g), &b) in o.iter_mut().zip(self.ln_w).zip(self.ln_b) {
                        *ov = (*ov - mean) * rstd * g + b;
                    }
                }
            });
        }
        keep(st, xp, n, D);
        let f = 4 * D;
        ensure(h, n * f);
        linear(pool, &y[..n * D], n, self.w1, f, Some(self.b1), &mut h[..n * f], false);
        {
            let hp = SyncPtr::new(&mut h[..n * f]);
            par_rows(pool, n, f * 40, |r| {
                for v in unsafe { hp.slice(r.start * f..r.end * f) } {
                    *v = gelu(*v);
                }
            });
        }
        linear(pool, &h[..n * f], n, self.w2, D, Some(self.b2), &mut y[..n * D], false);
        for (row, orow) in x[..n * D].chunks_exact_mut(D).zip(y[..n * D].chunks_exact(D)) {
            for ((v, &o), &g) in row.iter_mut().zip(orow).zip(self.gamma) {
                *v += g * o;
            }
        }
    }
}

struct TfLayer<'a> {
    attn_norm: &'a [f32],
    wqkv: &'a [f32],
    wo: &'a [f32],
    g_attn: &'a [f32],
    ffn_norm: &'a [f32],
    w1: &'a [f32],
    w2: &'a [f32],
    w3: &'a [f32],
    g_ffn: &'a [f32],
}

/// Causal sliding-window transformer (ArkttsCodecWindowTransformer with dim == input_dim).
struct Transformer<'a> {
    layers: Vec<TfLayer<'a>>,
    norm: &'a [f32],
    heads: usize,
    kv_heads: usize,
    ffn: usize,
    window: usize,
}

struct TfState {
    pos: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl<'a> Transformer<'a> {
    fn load(s: &'a Store, p: &str, heads: usize, window: usize) -> Res<Transformer<'a>> {
        let mut layers = Vec::new();
        while s.has(&format!("{p}.layers.{}.attention.wo.weight", layers.len())) {
            let l = format!("{p}.layers.{}", layers.len());
            let g = |n: &str| s.f32(&format!("{l}.{n}"));
            layers.push(TfLayer {
                attn_norm: g("attention_norm.weight")?,
                wqkv: g("attention.wqkv.weight")?,
                wo: g("attention.wo.weight")?,
                g_attn: g("attention_layer_scale.gamma")?,
                ffn_norm: g("ffn_norm.weight")?,
                w1: g("feed_forward.w1.weight")?,
                w2: g("feed_forward.w2.weight")?,
                w3: g("feed_forward.w3.weight")?,
                g_ffn: g("ffn_layer_scale.gamma")?,
            });
        }
        if layers.is_empty() {
            return Err(format!("model file lacks {p}"));
        }
        let qkv = s.shape(&format!("{p}.layers.0.attention.wqkv.weight"))?[0];
        let kv_heads = (qkv / HD - heads) / 2;
        let ffn = s.shape(&format!("{p}.layers.0.feed_forward.w1.weight"))?[0];
        Ok(Transformer { layers, norm: s.f32(&format!("{p}.norm.weight"))?, heads, kv_heads, ffn, window })
    }

    fn state(&self) -> TfState {
        TfState { pos: 0, k: vec![Vec::new(); self.layers.len()], v: vec![Vec::new(); self.layers.len()] }
    }

    /// n new positions of x (time-major, D wide), in place.
    fn forward(&self, pool: &Pool, x: &mut [f32], n: usize, st: &mut TfState) {
        let (hq, hk) = (self.heads, self.kv_heads);
        let (qd, kvd) = (hq * HD, hk * HD);
        let fq = qd + 2 * kvd;
        // RoPE values for the absolute positions of this chunk, as torch builds them: f32 phase,
        // f32 cos/sin, rounded to bf16.
        let mut rope = vec![0f32; n * HD];
        for t in 0..n {
            let p = (st.pos + t) as f32;
            for i in 0..HD / 2 {
                let ph = p * f32::from_bits(FREQ_BITS[i]);
                rope[t * HD + 2 * i] = kernels::round_bf16((ph as f64).cos() as f32);
                rope[t * HD + 2 * i + 1] = kernels::round_bf16((ph as f64).sin() as f32);
            }
        }
        let mut h = vec![0f32; n * D];
        let mut qkv = vec![0f32; n * fq];
        let mut att = vec![0f32; n * qd];
        let mut o = vec![0f32; n * D];
        let mut a1 = vec![0f32; n * self.ffn];
        let mut a3 = vec![0f32; n * self.ffn];
        for (li, l) in self.layers.iter().enumerate() {
            h.copy_from_slice(&x[..n * D]);
            rmsnorm_rows(pool, &mut h, n, l.attn_norm);
            linear(pool, &h, n, l.wqkv, fq, None, &mut qkv, false);
            for t in 0..n {
                let rv = &rope[t * HD..(t + 1) * HD];
                let row = &mut qkv[t * fq..t * fq + qd + kvd];
                for head in row.chunks_exact_mut(HD) {
                    for (pair, cs) in head.chunks_exact_mut(2).zip(rv.chunks_exact(2)) {
                        let (x0, x1) = (pair[0], pair[1]);
                        pair[0] = x0 * cs[0] - x1 * cs[1];
                        pair[1] = x1 * cs[0] + x0 * cs[1];
                    }
                }
            }
            let c = st.k[li].len() / kvd;
            let mut kc = std::mem::take(&mut st.k[li]);
            let mut vc = std::mem::take(&mut st.v[li]);
            kc.reserve(n * kvd);
            vc.reserve(n * kvd);
            for t in 0..n {
                kc.extend_from_slice(&qkv[t * fq + qd..t * fq + qd + kvd]);
                vc.extend_from_slice(&qkv[t * fq + qd + kvd..(t + 1) * fq]);
            }
            {
                let (qp, kp, vp) = (Cp(qkv.as_ptr()), Cp(kc.as_ptr()), Cp(vc.as_ptr()));
                let ap = SyncPtr::new(&mut att);
                let win = self.window;
                par_rows(pool, n * hq, (c + n).min(win) * HD * 4, |r| unsafe {
                    let mut sc = vec![0f32; win];
                    for task in r {
                        let (t, hh) = (task / hq, task % hq);
                        let kh = hh / (hq / hk);
                        let q = std::slice::from_raw_parts(qp.p().add(t * fq + hh * HD), HD);
                        let row = c + t;
                        let lo = (row + 1).saturating_sub(win);
                        let len = row + 1 - lo;
                        for (j, s) in sc[..len].iter_mut().enumerate() {
                            let kr = std::slice::from_raw_parts(kp.p().add((lo + j) * kvd + kh * HD), HD);
                            *s = kernels::dot(q, kr) * 0.125;
                        }
                        kernels::softmax_inplace(&mut sc[..len]);
                        let out = ap.slice(t * qd + hh * HD..t * qd + (hh + 1) * HD);
                        out.fill(0.0);
                        for (j, &w) in sc[..len].iter().enumerate() {
                            let vr = std::slice::from_raw_parts(vp.p().add((lo + j) * kvd + kh * HD), HD);
                            kernels::axpy(w, vr, out);
                        }
                    }
                });
            }
            let keep_rows = (c + n).min(self.window - 1);
            kc.drain(..(c + n - keep_rows) * kvd);
            vc.drain(..(c + n - keep_rows) * kvd);
            st.k[li] = kc;
            st.v[li] = vc;
            linear(pool, &att, n, l.wo, D, None, &mut o, false);
            for (xr, or) in x[..n * D].chunks_exact_mut(D).zip(o.chunks_exact(D)) {
                for ((v, &ov), &g) in xr.iter_mut().zip(or).zip(l.g_attn) {
                    *v += ov * g;
                }
            }
            h.copy_from_slice(&x[..n * D]);
            rmsnorm_rows(pool, &mut h, n, l.ffn_norm);
            linear(pool, &h, n, l.w1, self.ffn, None, &mut a1, false);
            linear(pool, &h, n, l.w3, self.ffn, None, &mut a3, false);
            for (a, &b) in a1.iter_mut().zip(&a3) {
                *a = kernels::silu(*a) * b;
            }
            linear(pool, &a1, n, l.w2, D, None, &mut o, false);
            for (xr, or) in x[..n * D].chunks_exact_mut(D).zip(o.chunks_exact(D)) {
                for ((v, &ov), &g) in xr.iter_mut().zip(or).zip(l.g_ffn) {
                    *v += ov * g;
                }
            }
        }
        st.pos += n;
        rmsnorm_rows(pool, &mut x[..n * D], n, self.norm);
    }
}

/// One codebook: [size, 8] embedding + 1x1 convs 1024 -> 8 (encoder only) and 8 -> 1024.
struct Vq<'a> {
    cb: &'a [f32],
    size: usize,
    out_w: &'a [f32],
    out_b: &'a [f32],
    enc: Option<VqEnc<'a>>,
}
struct VqEnc<'a> {
    in_w: &'a [f32],
    in_b: &'a [f32],
    cbn: Vec<f32>, // L2-normalised codebook
    csq: Vec<f32>, // its squared norms
}
impl<'a> Vq<'a> {
    fn load(s: &'a Store, p: &str) -> Res<Vq<'a>> {
        let cb = s.f32(&format!("{p}.codebook.weight"))?;
        let size = cb.len() / 8;
        let enc = if s.has(&format!("{p}.in_proj.weight")) {
            let mut cbn = vec![0f32; cb.len()];
            let mut csq = vec![0f32; size];
            for i in 0..size {
                let row = &cb[i * 8..(i + 1) * 8];
                let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                for d in 0..8 {
                    cbn[i * 8 + d] = row[d] / norm;
                }
                csq[i] = cbn[i * 8..(i + 1) * 8].iter().map(|v| v * v).sum();
            }
            Some(VqEnc { in_w: s.f32(&format!("{p}.in_proj.weight"))?, in_b: s.f32(&format!("{p}.in_proj.bias"))?, cbn, csq })
        } else {
            None
        };
        Ok(Vq { cb, size, out_w: s.f32(&format!("{p}.out_proj.weight"))?, out_b: s.f32(&format!("{p}.out_proj.bias"))?, enc })
    }
    fn out_proj(&self, e: &[f32], out: &mut [f32]) {
        for (o, (w, &b)) in out.iter_mut().zip(self.out_w.chunks_exact(8).zip(self.out_b)) {
            let mut s = 0f32;
            for d in 0..8 {
                s += w[d] * e[d];
            }
            *o = s + b;
        }
    }
    fn decode(&self, code: usize, out: &mut [f32]) {
        let c = code.min(self.size - 1);
        self.out_proj(&self.cb[c * 8..(c + 1) * 8], out);
    }
    /// ArkttsVectorQuantizer.forward on one latent row: the index, and out_proj of the
    /// straight-through value p + (q - p) in out.
    fn quantize(&self, z: &[f32], out: &mut [f32]) -> usize {
        let e = self.enc.as_ref().expect("encoder weights");
        let p: [f32; 8] = std::array::from_fn(|d| kernels::dot(&e.in_w[d * D..(d + 1) * D], z) + e.in_b[d]);
        let norm = p.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        let f: [f32; 8] = std::array::from_fn(|d| p[d] / norm);
        let fsq: f32 = f.iter().map(|v| v * v).sum();
        let mut best = (f32::NEG_INFINITY, 0usize);
        for i in 0..self.size {
            let c = &e.cbn[i * 8..(i + 1) * 8];
            let mut dot = 0f32;
            for d in 0..8 {
                dot += f[d] * c[d];
            }
            let neg = -((fsq - 2.0 * dot) + e.csq[i]);
            if neg > best.0 {
                best = (neg, i);
            }
        }
        let idx = best.1;
        let q = &self.cb[idx * 8..(idx + 1) * 8];
        let st: [f32; 8] = std::array::from_fn(|d| p[d] + (q[d] - p[d]));
        self.out_proj(&st, out);
        idx
    }
}

struct DecBlock<'a> {
    snake: Snake,
    up: ConvT<'a>,
    res: [ResUnit<'a>; 3],
}

struct EncBlock<'a> {
    res: [ResUnit<'a>; 3],
    snake: Snake,
    down: Conv<'a>,
    tf: Option<Transformer<'a>>,
}

struct Enc<'a> {
    conv0: Conv<'a>,
    blocks: Vec<EncBlock<'a>>,
    snake: Snake,
    conv1: Conv<'a>,
    down: Vec<(Conv<'a>, ConvNext<'a>)>,
    pre: Transformer<'a>,
}

pub struct Codec<'a> {
    semantic: Vq<'a>,
    residual: Vec<Vq<'a>>,
    post: Transformer<'a>,
    up: Vec<(ConvT<'a>, ConvNext<'a>)>,
    conv0: Conv<'a>,
    blocks: Vec<DecBlock<'a>>,
    snake: Snake,
    conv1: Conv<'a>,
    enc: Option<Enc<'a>>,
}

fn res3<'a>(s: &'a Store, p: &str) -> Res<[ResUnit<'a>; 3]> {
    Ok([ResUnit::load(s, &format!("{p}.0"), 1)?, ResUnit::load(s, &format!("{p}.1"), 3)?, ResUnit::load(s, &format!("{p}.2"), 9)?])
}

fn res3_dec<'a>(s: &'a Store, p: &str) -> Res<[ResUnit<'a>; 3]> {
    Ok([ResUnit::load(s, &format!("{p}.2"), 1)?, ResUnit::load(s, &format!("{p}.3"), 3)?, ResUnit::load(s, &format!("{p}.4"), 9)?])
}

impl<'a> Codec<'a> {
    pub fn load(s: &'a Store) -> Res<Codec<'a>> {
        let q = "codec.quantizer";
        let mut blocks = Vec::new();
        for (i, st) in [8usize, 8, 4, 2].into_iter().enumerate() {
            let p = format!("codec.decoder.model.{}.block", i + 1);
            blocks.push(DecBlock {
                snake: Snake::load(s, &format!("{p}.0.alpha"))?,
                up: ConvT::load(s, &format!("{p}.1.conv"), st)?,
                res: res3_dec(s, &p)?,
            });
        }
        let residual = (0..9).map(|i| Vq::load(s, &format!("{q}.quantizer.quantizers.{i}"))).collect::<Res<Vec<_>>>()?;
        let semantic = Vq::load(s, &format!("{q}.semantic_quantizer.quantizers.0"))?;
        let has_enc = s.has("codec.encoder.block.0.conv.weight")
            && s.has(&format!("{q}.pre_module.norm.weight"))
            && semantic.enc.is_some()
            && residual.iter().all(|v| v.enc.is_some());
        let enc = if has_enc {
            let mut eb = Vec::new();
            for (i, st) in [2usize, 4, 8, 8].into_iter().enumerate() {
                let p = format!("codec.encoder.block.{}.block", i + 1);
                let tfp = format!("{p}.5");
                let dim = 64 << (i + 1);
                eb.push(EncBlock {
                    res: res3(s, &p)?,
                    snake: Snake::load(s, &format!("{p}.3.alpha"))?,
                    down: Conv::load(s, &format!("{p}.4.conv"), st, 1)?,
                    tf: if s.has(&format!("{tfp}.norm.weight")) { Some(Transformer::load(s, &tfp, dim / 64, 512)?) } else { None },
                });
            }
            Some(Enc {
                conv0: Conv::load(s, "codec.encoder.block.0.conv", 1, 1)?,
                blocks: eb,
                snake: Snake::load(s, "codec.encoder.block.5.alpha")?,
                conv1: Conv::load(s, "codec.encoder.block.6.conv", 1, 1)?,
                down: (0..2)
                    .map(|j| Ok((Conv::load(s, &format!("{q}.downsample.{j}.0.conv"), 2, 1)?, ConvNext::load(s, &format!("{q}.downsample.{j}.1"))?)))
                    .collect::<Res<Vec<_>>>()?,
                pre: Transformer::load(s, &format!("{q}.pre_module"), 16, 128)?,
            })
        } else {
            None
        };
        Ok(Codec {
            semantic,
            residual,
            post: Transformer::load(s, &format!("{q}.post_module"), 16, 128)?,
            up: (0..2)
                .map(|j| Ok((ConvT::load(s, &format!("{q}.upsample.{j}.0.conv"), 2)?, ConvNext::load(s, &format!("{q}.upsample.{j}.1"))?)))
                .collect::<Res<Vec<_>>>()?,
            conv0: Conv::load(s, "codec.decoder.model.0.conv", 1, 1)?,
            blocks,
            snake: Snake::load(s, "codec.decoder.model.5.alpha")?,
            conv1: Conv::load(s, "codec.decoder.model.6.conv", 1, 1)?,
            enc,
        })
    }

    pub fn has_encoder(&self) -> bool {
        self.enc.is_some()
    }

    pub fn decoder(&self) -> Decoder {
        Decoder {
            post: self.post.state(),
            up: self.up.iter().map(|_| vec![0.0; 6 * D]).collect(),
            conv0: vec![0.0; self.conv0.ctx() * self.conv0.ci],
            blocks: self
                .blocks
                .iter()
                .map(|b| (vec![0.0; b.up.carry()], b.res.iter().map(|r| r.state()).collect()))
                .collect(),
            fin: vec![0.0; self.conv1.ctx() * self.conv1.ci],
            bufs: Default::default(),
        }
    }

    /// Codes for 44.1 kHz mono audio: ceil(len / 2048) frames (ArkttsCodec.encode, batch 1).
    pub fn encode(&self, pool: &Pool, audio: &[f32]) -> Res<Vec<[u16; 10]>> {
        let e = self.enc.as_ref().ok_or("this model file was converted without the codec encoder")?;
        let nf = audio.len().div_ceil(FRAME);
        let mut st = EncState {
            conv0: vec![0.0; e.conv0.ctx()],
            blocks: e
                .blocks
                .iter()
                .map(|b| (b.res.iter().map(|r| r.state()).collect(), vec![0.0; b.down.ctx() * b.down.ci], b.tf.as_ref().map(|t| t.state())))
                .collect(),
            conv1: vec![0.0; e.conv1.ctx() * e.conv1.ci],
            down: e.down.iter().map(|_| vec![0.0; 6 * D]).collect(),
            pre: e.pre.state(),
        };
        let mut bufs = Bufs::default();
        let mut codes = Vec::with_capacity(nf);
        let mut z = Vec::new();
        let (mut sem, mut tmp, mut r) = (vec![0f32; D], vec![0f32; D], vec![0f32; D]);
        let mut start = 0;
        while start < nf {
            let fr = ENC_CHUNK.min(nf - start);
            let mut samples = vec![0f32; fr * FRAME];
            let a0 = start * FRAME;
            let a1 = (a0 + fr * FRAME).min(audio.len());
            samples[..a1 - a0].copy_from_slice(&audio[a0..a1]);
            self.encode_chunk(e, pool, &samples, fr, &mut st, &mut bufs, &mut z);
            let mut tk = Tick::new();
            for t in 0..fr {
                let zr = &z[t * D..(t + 1) * D];
                let mut frame = [0u16; 10];
                frame[0] = self.semantic.quantize(zr, &mut sem) as u16;
                // residual quantizer on z - semantic (semantic sum = 0.0 + out)
                for d in 0..D {
                    r[d] = zr[d] - sem[d];
                }
                for (i, vq) in self.residual.iter().enumerate() {
                    frame[i + 1] = vq.quantize(&r, &mut tmp) as u16;
                    for d in 0..D {
                        r[d] -= tmp[d];
                    }
                }
                codes.push(frame);
            }
            tk.lap(11);
            start += fr;
        }
        Ok(codes)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_chunk(&self, e: &Enc, pool: &Pool, samples: &[f32], fr: usize, st: &mut EncState, b: &mut Bufs, z: &mut Vec<f32>) {
        let mut n = fr * FRAME;
        let mut tk = Tick::new();
        let mut cur = std::mem::take(&mut b.a);
        let mut nxt = std::mem::take(&mut b.b);
        ensure(&mut cur, n * e.conv0.co);
        conv_layer(pool, &e.conv0, None, samples, n, &mut st.conv0, b, &mut cur[..n * e.conv0.co], false);
        for (blk, (rst, dst, tst)) in e.blocks.iter().zip(st.blocks.iter_mut()) {
            let c = blk.res[0].c1.ci;
            for (ru, s) in blk.res.iter().zip(rst.iter_mut()) {
                ru.run(pool, &mut cur[..n * c], n, s, b);
            }
            let m = n / blk.down.stride;
            ensure(&mut nxt, m * blk.down.co);
            conv_layer(pool, &blk.down, Some(&blk.snake), &cur[..n * c], n, dst, b, &mut nxt[..m * blk.down.co], false);
            tk.lap(8);
            if let (Some(tf), Some(ts)) = (&blk.tf, tst.as_mut()) {
                tf.forward(pool, &mut nxt[..m * D], m, ts);
                tk.lap(9);
            }
            std::mem::swap(&mut cur, &mut nxt);
            n = m;
        }
        ensure(&mut nxt, n * D);
        conv_layer(pool, &e.conv1, Some(&e.snake), &cur[..n * D], n, &mut st.conv1, b, &mut nxt[..n * D], false);
        std::mem::swap(&mut cur, &mut nxt);
        for ((conv, cnx), cst) in e.down.iter().zip(st.down.iter_mut()) {
            let m = n / 2;
            ensure(&mut nxt, m * D);
            conv_layer(pool, conv, None, &cur[..n * D], n, &mut [], b, &mut nxt[..m * D], false);
            cnx.run(pool, &mut nxt[..m * D], m, cst, b);
            std::mem::swap(&mut cur, &mut nxt);
            n = m;
        }
        e.pre.forward(pool, &mut cur[..n * D], n, &mut st.pre);
        tk.lap(10);
        z.clear();
        z.extend_from_slice(&cur[..n * D]);
        b.a = cur;
        b.b = nxt;
    }
}

/// Per encoder block: residual-unit histories, strided-conv history, transformer state.
type EncBlockState = (Vec<Vec<f32>>, Vec<f32>, Option<TfState>);

struct EncState {
    conv0: Vec<f32>,
    blocks: Vec<EncBlockState>,
    conv1: Vec<f32>,
    down: Vec<Vec<f32>>,
    pre: TfState,
}

#[derive(Default)]
struct Bufs {
    a: Vec<f32>,
    b: Vec<f32>,
    xp: Vec<f32>,
    h: Vec<f32>,
    t: Vec<f32>,
    col: Vec<f32>,
}

/// Streaming decode state: push frames as they are generated, get 2048 samples per frame back.
pub struct Decoder {
    post: TfState,
    up: Vec<Vec<f32>>,
    conv0: Vec<f32>,
    blocks: Vec<(Vec<f32>, Vec<Vec<f32>>)>,
    fin: Vec<f32>,
    bufs: Bufs,
}

impl Decoder {
    pub fn push(&mut self, codec: &Codec, pool: &Pool, frames: &[[u16; 10]]) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames.len() * FRAME);
        for ch in frames.chunks(DEC_CHUNK) {
            self.push_chunk(codec, pool, ch, &mut out);
        }
        out
    }

    /// Bytes held by the streaming state and scratch buffers.
    pub fn memory_bytes(&self) -> usize {
        let b = &self.bufs;
        let scratch = b.a.capacity() + b.b.capacity() + b.xp.capacity() + b.h.capacity() + b.t.capacity() + b.col.capacity();
        let kv: usize = self.post.k.iter().chain(&self.post.v).map(|v| v.capacity()).sum();
        let st: usize = self.up.iter().map(|v| v.len()).sum::<usize>()
            + self.conv0.len()
            + self.fin.len()
            + self.blocks.iter().map(|(c, r)| c.len() + r.iter().map(|v| v.len()).sum::<usize>()).sum::<usize>();
        4 * (scratch + kv + st)
    }

    /// Frames decoded so far.
    #[allow(dead_code)]
    pub fn frames(&self) -> usize {
        self.post.pos
    }

    fn push_chunk(&mut self, c: &Codec, pool: &Pool, frames: &[[u16; 10]], out: &mut Vec<f32>) {
        let n = frames.len();
        let mut tk = Tick::new();
        let b = &mut self.bufs;
        let mut cur = std::mem::take(&mut b.a);
        let mut nxt = std::mem::take(&mut b.b);
        // quantizer.decode: semantic + (((0 + r1) + r2) + ... + r9)
        ensure(&mut cur, n * D);
        {
            let cp = SyncPtr::new(&mut cur[..n * D]);
            par_rows(pool, n, D * 100, |r| {
                let mut tmp = vec![0f32; D];
                let mut res = vec![0f32; D];
                for t in r {
                    let f = &frames[t];
                    let z = unsafe { cp.slice(t * D..(t + 1) * D) };
                    c.residual[0].decode(f[1] as usize, &mut res);
                    for i in 1..9 {
                        c.residual[i].decode(f[i + 1] as usize, &mut tmp);
                        for (a, &v) in res.iter_mut().zip(&tmp) {
                            *a += v;
                        }
                    }
                    c.semantic.decode(f[0] as usize, z);
                    for (a, &v) in z.iter_mut().zip(&res) {
                        *a += v;
                    }
                }
            });
        }
        c.post.forward(pool, &mut cur[..n * D], n, &mut self.post);
        tk.lap(0);
        let mut rows = n;
        for ((ct, cnx), st) in c.up.iter().zip(self.up.iter_mut()) {
            ensure(&mut nxt, rows * 2 * D);
            convt_layer(pool, ct, None, &cur[..rows * D], rows, &mut [], b, &mut nxt[..rows * 2 * D]);
            rows *= 2;
            cnx.run(pool, &mut nxt[..rows * D], rows, st, b);
            std::mem::swap(&mut cur, &mut nxt);
        }
        tk.lap(1);
        let co = c.conv0.co;
        ensure(&mut nxt, rows * co);
        conv_layer(pool, &c.conv0, None, &cur[..rows * D], rows, &mut self.conv0, b, &mut nxt[..rows * co], false);
        std::mem::swap(&mut cur, &mut nxt);
        tk.lap(2);
        let mut ch = co;
        for (bi, (blk, (tst, rst))) in c.blocks.iter().zip(self.blocks.iter_mut()).enumerate() {
            let (m, co) = (rows * blk.up.s, blk.up.co);
            ensure(&mut nxt, m * co);
            convt_layer(pool, &blk.up, Some(&blk.snake), &cur[..rows * ch], rows, tst, b, &mut nxt[..m * co]);
            for (ru, s) in blk.res.iter().zip(rst.iter_mut()) {
                ru.run(pool, &mut nxt[..m * co], m, s, b);
            }
            std::mem::swap(&mut cur, &mut nxt);
            rows = m;
            ch = co;
            tk.lap(3 + bi);
        }
        let at = out.len();
        out.resize(at + rows, 0.0);
        conv_layer(pool, &c.conv1, Some(&c.snake), &cur[..rows * ch], rows, &mut self.fin, b, &mut out[at..], false);
        let op = SyncPtr::new(&mut out[at..]);
        par_rows(pool, rows, 64, |r| {
            for v in unsafe { op.slice(r) } {
                *v = v.tanh();
            }
        });
        tk.lap(7);
        b.a = cur;
        b.b = nxt;
    }
}

// ------------------------------------------------------------------ dev parity

fn threads() -> usize {
    std::env::var("TTE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4))
}

fn st_f32(st: &SafeTensors, name: &str) -> Res<Vec<f32>> {
    let (dt, ..) = st.tensors.get(name).ok_or_else(|| format!("reference lacks {name}"))?;
    if dt != "F32" {
        return Err(format!("{name}: expected F32, got {dt}"));
    }
    Ok(st.raw(name).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn st_codes(st: &SafeTensors, name: &str) -> Res<Vec<[u16; 10]>> {
    let (dt, shape, ..) = st.tensors.get(name).ok_or_else(|| format!("reference lacks {name}"))?;
    if dt != "I64" || shape.len() != 2 || shape[0] != 10 {
        return Err(format!("{name}: expected I64 [10, T]"));
    }
    let t = shape[1];
    let v: Vec<i64> = st.raw(name).chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
    Ok((0..t).map(|j| std::array::from_fn(|p| v[p * t + j].max(0) as u16)).collect())
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max)
}

/// tts-engine dev-parity-codec <model.tte> <ref_dir>
pub fn dev_parity(args: &[String]) -> Res<()> {
    let model = args.first().ok_or("dev-parity-codec <model.tte> <ref_dir>")?;
    let dir = Path::new(args.get(1).ok_or("dev-parity-codec <model.tte> <ref_dir>")?);
    let store = Store::open(Path::new(model))?;
    let pool = Pool::new(threads());
    let t = std::time::Instant::now();
    let codec = Codec::load(&store)?;
    println!("threads {}, isa {:?}, codec load {:.0} ms, encoder {}", pool.threads(), kernels::isa(), t.elapsed().as_secs_f64() * 1e3, codec.has_encoder());

    let g = SafeTensors::open(&dir.join("greedy.safetensors"))?;
    let frames = st_codes(&g, "codes")?;
    let wref = st_f32(&g, "wav")?;
    let secs = frames.len() as f64 * FRAME as f64 / SAMPLE_RATE as f64;
    let mut times = Vec::new();
    let mut wav = Vec::new();
    let mut mem = 0;
    // TTE_QUICK=1: one pass of each check (for slow emulated runs)
    let quick = std::env::var_os("TTE_QUICK").is_some();
    for _ in 0..if quick { 1 } else { 3 } {
        let t = std::time::Instant::now();
        let mut d = codec.decoder();
        wav = d.push(&codec, &pool, &frames);
        times.push(t.elapsed().as_secs_f64() * 1e3 / secs);
        mem = d.memory_bytes();
    }
    println!("decoder state + scratch: {:.1} MB", mem as f64 / 1e6);
    println!("profile ms (3 decodes): {}", prof_take());
    if wav.len() != wref.len() {
        return Err(format!("decode length {} != reference {}", wav.len(), wref.len()));
    }
    let md = max_diff(&wav, &wref);
    let sig: f64 = wref.iter().map(|v| (*v as f64).powi(2)).sum();
    let err: f64 = wav.iter().zip(&wref).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum();
    println!("decode: {} frames ({:.2} s audio), max|diff| {md:.3e}, SNR {:.1} dB vs PyTorch", frames.len(), secs, 10.0 * (sig / err.max(1e-300)).log10());
    println!("decode one-shot ms/audio-s: {:?}", times.iter().map(|t| t.round()).collect::<Vec<_>>());
    for chunk in if quick { vec![7usize] } else { vec![1usize, 7, 16] } {
        let t = std::time::Instant::now();
        let mut d = codec.decoder();
        let mut s = Vec::with_capacity(wav.len());
        for c in frames.chunks(chunk) {
            s.extend(d.push(&codec, &pool, c));
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / secs;
        println!("stream chunk {chunk:>2}: max|diff| vs one-shot {:.3e}, {ms:.0} ms/audio-s", max_diff(&s, &wav));
        let _ = prof_take();
    }

    let e = SafeTensors::open(&dir.join("encode.safetensors"))?;
    let audio = st_f32(&e, "audio")?;
    let rcodes = st_codes(&e, "codes")?;
    let esecs = audio.len() as f64 / SAMPLE_RATE as f64;
    let mut etimes = Vec::new();
    let mut codes = Vec::new();
    for _ in 0..if quick { 1 } else { 2 } {
        let t = std::time::Instant::now();
        codes = codec.encode(&pool, &audio)?;
        etimes.push(t.elapsed().as_secs_f64() * 1e3 / esecs);
    }
    println!("profile ms (2 encodes): {}", prof_take());
    if codes.len() != rcodes.len() {
        return Err(format!("encode: {} frames, reference {}", codes.len(), rcodes.len()));
    }
    let mut per = [0usize; 10];
    for (a, b) in codes.iter().zip(&rcodes) {
        for p in 0..10 {
            per[p] += (a[p] == b[p]) as usize;
        }
    }
    let total: usize = per.iter().sum();
    let first_diff = codes.iter().zip(&rcodes).position(|(a, b)| a != b);
    println!(
        "encode: {} frames, codes agree {}/{} ({:.2}%), per codebook {:?}, first differing frame {:?}",
        codes.len(), total, codes.len() * 10, total as f64 * 100.0 / (codes.len() * 10) as f64, per, first_diff
    );
    println!("encode ms/audio-s: {:?}", etimes.iter().map(|t| t.round()).collect::<Vec<_>>());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_matches_reference_values() {
        // math.erf (CPython, libm) values
        let cases = [
            (0.0, 0.0),
            (0.1, 0.1124629160182849),
            (0.5, 0.5204998778130465),
            (1.0, 0.8427007929497148),
            (2.0, 0.9953222650189527),
            (2.4999, 0.9995928300996666),
            (2.5, 0.999593047982555),
            (3.0, 0.9999779095030015),
            (4.5, 0.9999999998033839),
            (-1.5, -0.9661051464753108),        ];
        for (x, want) in cases {
            assert!((erf64(x) - want).abs() < 1e-14, "erf({x}) = {} want {want}", erf64(x));
        }
    }

    #[test]
    fn sin2_is_accurate() {
        let mut worst = 0f64;
        for i in 0..2_000_000 {
            let v = (i as f32 - 1e6) * 4.1e-3; // |v| up to ~4100
            let want = (v as f64).sin().powi(2);
            worst = worst.max((sin2(v) as f64 - want).abs());
        }
        assert!(worst < 1e-6, "worst {worst}");
    }

    #[test]
    fn snake_falls_back_for_huge_arguments() {
        let x = [1e5f32, -3.0, 2e4];
        let a = [1.0f32; 3];
        let inv = [1.0f32; 3];
        let mut out = [0f32; 3];
        snake_row(&x, &a, &inv, &mut out);
        for i in 0..3 {
            let s = (x[i] as f64).sin() as f32;
            assert_eq!(out[i], x[i] + s * s);
        }
    }
}
