//! Numerical kernels of the codec: parallel GEMM-style products, snake, erf/GELU, RMSNorm.

use super::*;

// ------------------------------------------------------------------ parallel helpers

#[derive(Clone, Copy)]
pub(super) struct Cp(pub(super) *const f32);
unsafe impl Sync for Cp {}
unsafe impl Send for Cp {}
impl Cp {
    #[inline(always)]
    pub(super) fn p(&self) -> *const f32 {
        self.0
    }
}

/// Runs f over row ranges on all threads (or inline when the job is small).
pub(super) fn par_rows<F: Fn(Range<usize>) + Sync>(pool: &Pool, rows: usize, cost_per_row: usize, f: F) {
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
pub(super) struct Mm {
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) lhs: Cp,
    pub(super) lhs_rs: isize,
    pub(super) lhs_cs: isize,
    pub(super) rhs: Cp,
    pub(super) rhs_rs: isize,
    pub(super) rhs_cs: isize,
    pub(super) dst: SyncPtr<f32>,
    pub(super) dst_cs: isize,
}

#[derive(Clone, Copy)]
pub(super) struct Tap {
    pub(super) l: isize,
    pub(super) r: isize,
    pub(super) d: isize,
}

/// Splits the product over threads along whichever side is larger (so the redundant packing of
/// the other operand is the smaller one), initialises every touched dst column at the offsets in
/// inits with the bias (or zero; or adds the bias when accumulating), then accumulates the taps.
pub(super) fn mm(pool: &Pool, g: Mm, taps: &[Tap], inits: &[isize], bias: Option<&[f32]>, acc: bool) {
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
pub(super) fn linear(pool: &Pool, x: &[f32], n: usize, w: &[f32], o: usize, bias: Option<&[f32]>, out: &mut [f32], acc: bool) {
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
pub(super) const SKINNY: usize = 48;
pub(super) const L: usize = 8;
type V = [f32; L];
pub(super) const KC: usize = 4096;

#[inline(always)]
pub(super) fn madd<const F: bool>(a: f32, b: f32, c: f32) -> f32 {
    if F { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
pub(super) unsafe fn ldv(p: *const f32) -> V {
    std::ptr::read_unaligned(p as *const V)
}

/// out[t*ldo + o] += sum_k a[o*lda + k] * b[t*ldb + k] for o in os, t in 0..n.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dot_tile<const F: bool>(os: Range<usize>, n: usize, k: usize, a: *const f32, lda: usize, b: *const f32, ldb: usize, out: *mut f32, ldo: usize) {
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
pub(super) unsafe fn axpy_tile<const F: bool>(rs: Range<usize>, n: usize, ci: usize, x: *const f32, ldx: usize, w: *const f32, ldw: usize, y: *mut f32, ldy: usize) {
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
pub(super) unsafe fn dot_tile_avx2(os: Range<usize>, n: usize, k: usize, a: *const f32, lda: usize, b: *const f32, ldb: usize, out: *mut f32, ldo: usize) {
    dot_tile::<true>(os, n, k, a, lda, b, ldb, out, ldo)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn axpy_tile_avx2(rs: Range<usize>, n: usize, ci: usize, x: *const f32, ldx: usize, w: *const f32, ldw: usize, y: *mut f32, ldy: usize) {
    axpy_tile::<true>(rs, n, ci, x, ldx, w, ldw, y, ldy)
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dot_any(os: Range<usize>, n: usize, k: usize, a: *const f32, lda: usize, b: *const f32, ldb: usize, out: *mut f32, ldo: usize) {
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
pub(super) unsafe fn axpy_any(rs: Range<usize>, n: usize, ci: usize, x: *const f32, ldx: usize, w: *const f32, ldw: usize, y: *mut f32, ldy: usize) {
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
pub(super) fn skinny_dot(pool: &Pool, m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], ldb: usize, out: &mut [f32], ldo: usize, bias: Option<&[f32]>, acc: bool) {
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
pub(super) fn skinny_axpy(pool: &Pool, mk: usize, n: usize, ci: usize, x: &[f32], ldx: usize, w: &[f32], y: &mut [f32]) {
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
pub(super) fn sin2(v: f32) -> f32 {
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
pub(super) fn snake_row_impl(x: &[f32], a: &[f32], inv: &[f32], out: &mut [f32]) -> bool {
    let mut big = 0u32;
    for (((o, &v), &al), &iv) in out.iter_mut().zip(x).zip(a).zip(inv) {
        let u = al * v;
        big |= (u.abs() > 8192.0) as u32;
        *o = v + iv * sin2(u);
    }
    big == 0
}

#[cold]
pub(super) fn snake_row_exact(x: &[f32], a: &[f32], inv: &[f32], out: &mut [f32]) {
    for (((o, &v), &al), &iv) in out.iter_mut().zip(x).zip(a).zip(inv) {
        let s = ((al * v) as f64).sin() as f32;
        *o = v + iv * (s * s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn snake_row_avx2(x: &[f32], a: &[f32], inv: &[f32], out: &mut [f32]) -> bool {
    snake_row_impl(x, a, inv, out)
}

/// out = x + 1/(alpha + 1e-9) * sin(alpha * x)^2 per channel.
#[inline]
pub(super) fn snake_row(x: &[f32], a: &[f32], inv: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    let ok = if kernels::isa() == kernels::Isa::Avx2 { unsafe { snake_row_avx2(x, a, inv, out) } } else { snake_row_impl(x, a, inv, out) };
    #[cfg(not(target_arch = "x86_64"))]
    let ok = snake_row_impl(x, a, inv, out);
    if !ok {
        snake_row_exact(x, a, inv, out);
    }
}

/// erf in f64 (|err| < 1e-14): Maclaurin series below 2.5, the Laplace continued fraction above.
pub(super) fn erf64(x: f64) -> f64 {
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
pub(super) fn gelu(v: f32) -> f32 {
    let x = v as f64;
    (0.5 * x * (1.0 + erf64(x * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

pub(super) fn rmsnorm_rows(pool: &Pool, x: &mut [f32], n: usize, w: &[f32]) {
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
pub(super) fn rms_one(x: &[f32], w: &[f32], out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + 1e-5).sqrt();
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = v * r * g;
    }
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
