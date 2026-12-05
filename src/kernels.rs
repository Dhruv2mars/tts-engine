//! CPU kernels. Batch-1 decoding is memory-bound, so the weight matrices are streamed once per
//! token in their stored precision (bf16 = the release precision, or int8 with per-64 scales)
//! and widened to f32 in registers; all arithmetic is f32. Larger products go to `gemm`.

use std::sync::atomic::{AtomicU8, Ordering};

#[inline(always)]
pub fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

/// Round-to-nearest-even f32 -> bf16 (as torch does).
#[inline(always)]
pub fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    let r = 0x7fff + ((b >> 16) & 1);
    ((b + r) >> 16) as u16
}

#[inline(always)]
pub fn round_bf16(v: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(v))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Isa {
    Scalar,
    Neon,
    Avx2,
}

static ISA: AtomicU8 = AtomicU8::new(255);

pub fn isa() -> Isa {
    let v = ISA.load(Ordering::Relaxed);
    if v != 255 {
        return match v { 1 => Isa::Neon, 2 => Isa::Avx2, _ => Isa::Scalar };
    }
    let forced = std::env::var("TTE_ISA").ok();
    #[cfg(target_arch = "aarch64")]
    let mut detected = Isa::Neon;
    #[cfg(target_arch = "x86_64")]
    let mut detected = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") { Isa::Avx2 } else { Isa::Scalar };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let mut detected = Isa::Scalar;
    if forced.as_deref() == Some("scalar") {
        detected = Isa::Scalar;
    }
    ISA.store(match detected { Isa::Scalar => 0, Isa::Neon => 1, Isa::Avx2 => 2 }, Ordering::Relaxed);
    detected
}

// ---------------------------------------------------------------- bf16 matvec

/// out[i] = dot(w[rows.start + i], x) for a row-major bf16 matrix with `cols` columns.
pub fn matvec_bf16(w: &[u16], cols: usize, rows: std::ops::Range<usize>, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(out.len(), rows.len());
    debug_assert!(x.len() >= cols && cols % 16 == 0);
    let base = &w[rows.start * cols..rows.end * cols];
    match isa() {
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => unsafe { neon::matvec_bf16(base, cols, x, out) },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { avx2::matvec_bf16(base, cols, x, out) },
        _ => {
            for (r, o) in out.iter_mut().enumerate() {
                let row = &base[r * cols..(r + 1) * cols];
                *o = row.iter().zip(x).map(|(&a, &b)| bf16_to_f32(a) * b).sum();
            }
        }
    }
}

// ---------------------------------------------------------------- int8 matvec
/// Q8 layout: per row, `cols` int8 values, and `cols/64` f32 scales stored separately.
pub const Q8_GROUP: usize = 64;

pub fn matvec_q8(q: &[i8], s: &[f32], cols: usize, rows: std::ops::Range<usize>, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(out.len(), rows.len());
    debug_assert!(cols % Q8_GROUP == 0);
    let g = cols / Q8_GROUP;
    let qb = &q[rows.start * cols..rows.end * cols];
    let sb = &s[rows.start * g..rows.end * g];
    match isa() {
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => unsafe { neon::matvec_q8(qb, sb, cols, x, out) },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { avx2::matvec_q8(qb, sb, cols, x, out) },
        _ => {
            for (r, o) in out.iter_mut().enumerate() {
                let mut acc = 0f32;
                for gi in 0..g {
                    let mut a = 0f32;
                    for j in 0..Q8_GROUP {
                        a += qb[r * cols + gi * Q8_GROUP + j] as f32 * x[gi * Q8_GROUP + j];
                    }
                    acc += a * sb[r * g + gi];
                }
                *o = acc;
            }
        }
    }
}

/// Symmetric per-64 quantisation of one row-major matrix.
pub fn quantize_q8(w: &[f32], cols: usize) -> (Vec<i8>, Vec<f32>) {
    let rows = w.len() / cols;
    let g = cols / Q8_GROUP;
    let mut q = vec![0i8; w.len()];
    let mut s = vec![0f32; rows * g];
    for r in 0..rows {
        for gi in 0..g {
            let off = r * cols + gi * Q8_GROUP;
            let blk = &w[off..off + Q8_GROUP];
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = amax / 127.0;
            s[r * g + gi] = scale;
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            for j in 0..Q8_GROUP {
                q[off + j] = (blk[j] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    (q, s)
}

// ---------------------------------------------------------------- gemm wrapper

/// dst[m x n] (+)= lhs[m x k] * rhs[k x n], single-threaded (the caller splits work over the pool).
/// Strides are in elements: (row stride, column stride).
#[allow(clippy::too_many_arguments)]
pub unsafe fn sgemm(
    m: usize, n: usize, k: usize,
    dst: *mut f32, dst_rs: isize, dst_cs: isize, accumulate: bool,
    lhs: *const f32, lhs_rs: isize, lhs_cs: isize,
    rhs: *const f32, rhs_rs: isize, rhs_cs: isize,
) {
    if m == 0 || n == 0 {
        return;
    }
    gemm::gemm(
        m, n, k, dst, dst_cs, dst_rs, accumulate, lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs,
        1.0, 1.0, false, false, false, gemm::Parallelism::None,
    );
}

// ---------------------------------------------------------------- small helpers

pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = v * r * g;
    }
}

#[inline(always)]
pub fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

pub fn softmax_inplace(v: &mut [f32]) {
    let m = v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut s = 0f32;
    for x in v.iter_mut() {
        *x = (*x - m).exp();
        s += *x;
    }
    let inv = 1.0 / s;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[inline(always)]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    match isa() {
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => unsafe { neon::dot(a, b) },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { avx2::dot(a, b) },
        _ => a.iter().zip(b).map(|(x, y)| x * y).sum(),
    }
}

/// y += a * x
#[inline(always)]
pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (yv, xv) in y.iter_mut().zip(x) {
        *yv += a * xv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
    #[test]
    fn matvecs_match_scalar() {
        let mut seed = 1;
        for &(rows, cols) in &[(7usize, 896usize), (13, 4864), (4, 64)] {
            let wf: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut seed)).collect();
            let wb: Vec<u16> = wf.iter().map(|&v| f32_to_bf16(v)).collect();
            let x: Vec<f32> = (0..cols).map(|_| lcg(&mut seed)).collect();
            let mut out = vec![0f32; rows];
            matvec_bf16(&wb, cols, 0..rows, &x, &mut out);
            for r in 0..rows {
                let want: f64 = (0..cols).map(|c| bf16_to_f32(wb[r * cols + c]) as f64 * x[c] as f64).sum();
                assert!((out[r] as f64 - want).abs() < 1e-3, "bf16 {rows}x{cols} row {r}: {} vs {want}", out[r]);
            }
            let (q, s) = quantize_q8(&wf, cols);
            matvec_q8(&q, &s, cols, 0..rows, &x, &mut out);
            let g = cols / Q8_GROUP;
            for r in 0..rows {
                let want: f64 = (0..cols).map(|c| q[r * cols + c] as f64 * s[r * g + c / Q8_GROUP] as f64 * x[c] as f64).sum();
                assert!((out[r] as f64 - want).abs() < 1e-3, "q8 {rows}x{cols} row {r}: {} vs {want}", out[r]);
            }
        }
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f808000)), 0x3f80); // tie -> even
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f818000)), 0x3f82);
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn widen(r: uint16x8_t) -> (float32x4_t, float32x4_t) {
        (
            vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(r))),
            vreinterpretq_f32_u32(vshll_high_n_u16::<16>(r)),
        )
    }

    pub unsafe fn matvec_bf16(w: &[u16], cols: usize, x: &[f32], out: &mut [f32]) {
        let rows = out.len();
        let xp = x.as_ptr();
        let mut r = 0;
        while r + 4 <= rows {
            let p0 = w.as_ptr().add(r * cols);
            let p1 = p0.add(cols);
            let p2 = p1.add(cols);
            let p3 = p2.add(cols);
            let z = vdupq_n_f32(0.0);
            let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
            let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
            let mut i = 0;
            while i < cols {
                let xl = vld1q_f32(xp.add(i));
                let xh = vld1q_f32(xp.add(i + 4));
                let (l, h) = widen(vld1q_u16(p0.add(i)));
                a0 = vfmaq_f32(a0, l, xl); b0 = vfmaq_f32(b0, h, xh);
                let (l, h) = widen(vld1q_u16(p1.add(i)));
                a1 = vfmaq_f32(a1, l, xl); b1 = vfmaq_f32(b1, h, xh);
                let (l, h) = widen(vld1q_u16(p2.add(i)));
                a2 = vfmaq_f32(a2, l, xl); b2 = vfmaq_f32(b2, h, xh);
                let (l, h) = widen(vld1q_u16(p3.add(i)));
                a3 = vfmaq_f32(a3, l, xl); b3 = vfmaq_f32(b3, h, xh);
                i += 8;
            }
            out[r] = vaddvq_f32(vaddq_f32(a0, b0));
            out[r + 1] = vaddvq_f32(vaddq_f32(a1, b1));
            out[r + 2] = vaddvq_f32(vaddq_f32(a2, b2));
            out[r + 3] = vaddvq_f32(vaddq_f32(a3, b3));
            r += 4;
        }
        while r < rows {
            let p0 = w.as_ptr().add(r * cols);
            let mut a = vdupq_n_f32(0.0);
            let mut b = vdupq_n_f32(0.0);
            let mut i = 0;
            while i < cols {
                let (l, h) = widen(vld1q_u16(p0.add(i)));
                a = vfmaq_f32(a, l, vld1q_f32(xp.add(i)));
                b = vfmaq_f32(b, h, vld1q_f32(xp.add(i + 4)));
                i += 8;
            }
            out[r] = vaddvq_f32(vaddq_f32(a, b));
            r += 1;
        }
    }

    #[inline(always)]
    unsafe fn q8x8(p: *const i8) -> (float32x4_t, float32x4_t) {
        let v = vmovl_s8(vld1_s8(p));
        (vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), vcvtq_f32_s32(vmovl_high_s16(v)))
    }

    pub unsafe fn matvec_q8(q: &[i8], s: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
        let g = cols / super::Q8_GROUP;
        let xp = x.as_ptr();
        let rows = out.len();
        let mut r0 = 0;
        while r0 + 4 <= rows {
            let z = vdupq_n_f32(0.0);
            let mut acc = [z; 4];
            for gi in 0..g {
                let base = gi * super::Q8_GROUP;
                let mut a = [z; 4];
                let mut b = [z; 4];
                let mut i = 0;
                while i < super::Q8_GROUP {
                    let xl = vld1q_f32(xp.add(base + i));
                    let xh = vld1q_f32(xp.add(base + i + 4));
                    for k in 0..4 {
                        let (l, h) = q8x8(q.as_ptr().add((r0 + k) * cols + base + i));
                        a[k] = vfmaq_f32(a[k], l, xl);
                        b[k] = vfmaq_f32(b[k], h, xh);
                    }
                    i += 8;
                }
                for k in 0..4 {
                    acc[k] = vfmaq_n_f32(acc[k], vaddq_f32(a[k], b[k]), *s.get_unchecked((r0 + k) * g + gi));
                }
            }
            for k in 0..4 {
                out[r0 + k] = vaddvq_f32(acc[k]);
            }
            r0 += 4;
        }
        for r in r0..rows {
            let p = q.as_ptr().add(r * cols);
            let mut acc = vdupq_n_f32(0.0);
            for gi in 0..g {
                let mut a = vdupq_n_f32(0.0);
                let mut b = vdupq_n_f32(0.0);
                let base = gi * super::Q8_GROUP;
                let mut i = 0;
                while i < super::Q8_GROUP {
                    let (l, h) = q8x8(p.add(base + i));
                    a = vfmaq_f32(a, l, vld1q_f32(xp.add(base + i)));
                    b = vfmaq_f32(b, h, vld1q_f32(xp.add(base + i + 4)));
                    i += 8;
                }
                acc = vfmaq_n_f32(acc, vaddq_f32(a, b), *s.get_unchecked(r * g + gi));
            }
            out[r] = vaddvq_f32(acc);
        }
    }

    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 8 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
            s1 = vfmaq_f32(s1, vld1q_f32(a.as_ptr().add(i + 4)), vld1q_f32(b.as_ptr().add(i + 4)));
            i += 8;
        }
        let mut s = vaddvq_f32(vaddq_f32(s0, s1));
        while i < n {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    #[inline(always)]
    unsafe fn widen(p: *const u16) -> __m256 {
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i))))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matvec_bf16(w: &[u16], cols: usize, x: &[f32], out: &mut [f32]) {
        let rows = out.len();
        let xp = x.as_ptr();
        let mut r = 0;
        while r + 4 <= rows {
            let p0 = w.as_ptr().add(r * cols);
            let p1 = p0.add(cols);
            let p2 = p1.add(cols);
            let p3 = p2.add(cols);
            let z = _mm256_setzero_ps();
            let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
            let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
            let mut i = 0;
            while i < cols {
                let x0 = _mm256_loadu_ps(xp.add(i));
                let x1 = _mm256_loadu_ps(xp.add(i + 8));
                a0 = _mm256_fmadd_ps(widen(p0.add(i)), x0, a0);
                b0 = _mm256_fmadd_ps(widen(p0.add(i + 8)), x1, b0);
                a1 = _mm256_fmadd_ps(widen(p1.add(i)), x0, a1);
                b1 = _mm256_fmadd_ps(widen(p1.add(i + 8)), x1, b1);
                a2 = _mm256_fmadd_ps(widen(p2.add(i)), x0, a2);
                b2 = _mm256_fmadd_ps(widen(p2.add(i + 8)), x1, b2);
                a3 = _mm256_fmadd_ps(widen(p3.add(i)), x0, a3);
                b3 = _mm256_fmadd_ps(widen(p3.add(i + 8)), x1, b3);
                i += 16;
            }
            out[r] = hsum(_mm256_add_ps(a0, b0));
            out[r + 1] = hsum(_mm256_add_ps(a1, b1));
            out[r + 2] = hsum(_mm256_add_ps(a2, b2));
            out[r + 3] = hsum(_mm256_add_ps(a3, b3));
            r += 4;
        }
        while r < rows {
            let p0 = w.as_ptr().add(r * cols);
            let mut a = _mm256_setzero_ps();
            let mut i = 0;
            while i < cols {
                a = _mm256_fmadd_ps(widen(p0.add(i)), _mm256_loadu_ps(xp.add(i)), a);
                i += 8;
            }
            out[r] = hsum(a);
            r += 1;
        }
    }

    #[inline(always)]
    unsafe fn q8x8(p: *const i8) -> __m256 {
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i)))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matvec_q8(q: &[i8], s: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
        let g = cols / super::Q8_GROUP;
        let xp = x.as_ptr();
        let rows = out.len();
        let mut r0 = 0;
        while r0 + 4 <= rows {
            let z = _mm256_setzero_ps();
            let mut acc = [z; 4];
            for gi in 0..g {
                let base = gi * super::Q8_GROUP;
                let mut a = [z; 4];
                let mut i = 0;
                while i < super::Q8_GROUP {
                    let x0 = _mm256_loadu_ps(xp.add(base + i));
                    let x1 = _mm256_loadu_ps(xp.add(base + i + 8));
                    for k in 0..4 {
                        let p = q.as_ptr().add((r0 + k) * cols + base + i);
                        a[k] = _mm256_fmadd_ps(q8x8(p), x0, a[k]);
                        a[k] = _mm256_fmadd_ps(q8x8(p.add(8)), x1, a[k]);
                    }
                    i += 16;
                }
                for k in 0..4 {
                    acc[k] = _mm256_fmadd_ps(a[k], _mm256_set1_ps(*s.get_unchecked((r0 + k) * g + gi)), acc[k]);
                }
            }
            for k in 0..4 {
                out[r0 + k] = hsum(acc[k]);
            }
            r0 += 4;
        }
        for r in r0..rows {
            let p = q.as_ptr().add(r * cols);
            let mut acc = _mm256_setzero_ps();
            for gi in 0..g {
                let base = gi * super::Q8_GROUP;
                let mut a = _mm256_setzero_ps();
                let mut b = _mm256_setzero_ps();
                let mut i = 0;
                while i < super::Q8_GROUP {
                    a = _mm256_fmadd_ps(q8x8(p.add(base + i)), _mm256_loadu_ps(xp.add(base + i)), a);
                    b = _mm256_fmadd_ps(q8x8(p.add(base + i + 8)), _mm256_loadu_ps(xp.add(base + i + 8)), b);
                    i += 16;
                }
                acc = _mm256_fmadd_ps(_mm256_add_ps(a, b), _mm256_set1_ps(*s.get_unchecked(r * g + gi)), acc);
            }
            out[r] = hsum(acc);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut s0 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), s0);
            i += 8;
        }
        let mut s = hsum(s0);
        while i < n {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }
}
