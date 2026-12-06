//! Winograd F(4, 7) for the codec's 7-tap stride-1 convolutions: transform matrices (exact,
//! derived in f64), transformed weights, and the tiled execution. `Conv` picks this path.

use super::*;

impl Conv<'_> {
    /// Winograd F(WM, 7) over `n_out` outputs (a multiple of WM * dil): each tile is WM outputs
    /// dil apart; inputs are transformed (BT), multiplied per transform point by the transformed
    /// weights (ALPHA GEMMs of tiles x ci x co instead of 7 of n_out x ci x co), then
    /// transformed back (AT) with the bias. Same layout as `run`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_wino(&self, pool: &Pool, u: &[f32], xp: &[f32], n_out: usize, out: &mut [f32], acc: bool, col: &mut Vec<f32>) {
        let (ci, co, d) = (self.ci, self.co, self.dil);
        let span = WM * d;
        let tiles = n_out / WM;
        let wt = wino_matrices();
        ensure(col, ALPHA * tiles * (ci + co));
        let (vbuf, mbuf) = col.split_at_mut(ALPHA * tiles * ci);
        let start = |tile: usize| (tile / d) * span + tile % d;
        {
            let vp = SyncPtr::new(vbuf);
            par_rows(pool, tiles, ALPHA * ALPHA * ci, |r| {
                for tile in r {
                    let t0 = start(tile);
                    for xi in 0..ALPHA {
                        let dst = unsafe { vp.slice((xi * tiles + tile) * ci..(xi * tiles + tile + 1) * ci) };
                        dst.fill(0.0);
                        for j in 0..ALPHA {
                            let b = wt.bt[xi * ALPHA + j];
                            if b != 0.0 {
                                kernels::axpy(b, &xp[(t0 + j * d) * ci..(t0 + j * d + 1) * ci], dst);
                            }
                        }
                    }
                }
            });
        }
        {
            let (vp, mp, up) = (Cp(vbuf.as_ptr()), SyncPtr::new(mbuf), Cp(u.as_ptr()));
            let nt = pool.threads();
            let parts = (2 * nt).div_ceil(ALPHA).max(1);
            let chunk = tiles.div_ceil(parts);
            pool.run(|tid, nt| {
                for job in split(ALPHA * parts, tid, nt, 1) {
                    let (xi, pc) = (job / parts, job % parts);
                    let (a, b) = (pc * chunk, ((pc + 1) * chunk).min(tiles));
                    if a >= b { continue; }
                    unsafe {
                        kernels::sgemm(b - a, co, ci,
                            mp.ptr().add((xi * tiles + a) * co), co as isize, 1, false,
                            vp.p().add((xi * tiles + a) * ci), ci as isize, 1,
                            up.p().add(xi * co * ci), 1, ci as isize);
                    }
                }
            });
        }
        {
            let (op, mb, bias) = (SyncPtr::new(out), &*mbuf, self.b);
            par_rows(pool, tiles, ALPHA * WM * co, |r| {
                for tile in r {
                    let t0 = start(tile);
                    for i in 0..WM {
                        let o = unsafe { op.slice((t0 + i * d) * co..(t0 + i * d + 1) * co) };
                        if acc {
                            o.iter_mut().zip(bias).for_each(|(v, &b)| *v += b);
                        } else {
                            o.copy_from_slice(bias);
                        }
                        for xi in 0..ALPHA {
                            let a = wt.at[i * ALPHA + xi];
                            if a != 0.0 {
                                kernels::axpy(a, &mb[(xi * tiles + tile) * co..(xi * tiles + tile + 1) * co], o);
                            }
                        }
                    }
                }
            });
        }
    }
}

/// Outputs per Winograd tile; ALPHA = WM + 6 transform points.
pub(super) const WM: usize = 4;
pub(super) const WR: usize = 7;
const ALPHA: usize = WM + WR - 1;
/// Toom-Cook points (ALPHA - 1 finite ones; the last point is infinity).
const WINO_POINTS: [f64; ALPHA - 1] = [0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 1.5, -1.5];

/// Whether a conv weight of this shape [co, ci, k] runs through Winograd (TTE_WINOGRAD=0 turns it off).
pub fn wino_shape(shape: &[usize], stride: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    shape.len() == 3 && shape[2] == WR && shape[1] > 1 && shape[0] >= 8 && stride == 1
        && *ON.get_or_init(|| std::env::var("TTE_WINOGRAD").map_or(true, |v| v != "0"))
}

struct WinoMatrices {
    /// [WM][ALPHA]
    at: Vec<f32>,
    /// [ALPHA][ALPHA]
    bt: Vec<f32>,
}

/// y = AT [(G g) * (BT d)] computes y[i] = sum_k g[k] d[i + k] for i < m from d[0..m + r - 1].
/// Transposed Toom-Cook: with V the Vandermonde matrix of the points (infinity last, picking the
/// leading coefficient), AT = Vm^T, G = Vr, BT = V^-T (built in f64).
fn winograd(m: usize, r: usize, pts: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let a = m + r - 1;
    assert_eq!(pts.len(), a - 1);
    let eval = |n: usize| -> Vec<f64> {
        let mut v = vec![0.0; a * n];
        for (j, &p) in pts.iter().enumerate() {
            for k in 0..n {
                v[j * n + k] = p.powi(k as i32);
            }
        }
        v[(a - 1) * n + n - 1] = 1.0;
        v
    };
    let (vm, vr, v) = (eval(m), eval(r), eval(a));
    // Gauss-Jordan inverse of v
    let mut aug = vec![0.0; a * 2 * a];
    for i in 0..a {
        aug[i * 2 * a..i * 2 * a + a].copy_from_slice(&v[i * a..(i + 1) * a]);
        aug[i * 2 * a + a + i] = 1.0;
    }
    for c in 0..a {
        let p = (c..a).max_by(|&x, &y| aug[x * 2 * a + c].abs().total_cmp(&aug[y * 2 * a + c].abs())).unwrap();
        for k in 0..2 * a {
            aug.swap(c * 2 * a + k, p * 2 * a + k);
        }
        let d = aug[c * 2 * a + c];
        for k in 0..2 * a {
            aug[c * 2 * a + k] /= d;
        }
        for rr in 0..a {
            if rr != c {
                let f = aug[rr * 2 * a + c];
                for k in 0..2 * a {
                    aug[rr * 2 * a + k] -= f * aug[c * 2 * a + k];
                }
            }
        }
    }
    let inv = |i: usize, j: usize| aug[i * 2 * a + a + j];
    let at = (0..m * a).map(|x| vm[(x % a) * m + x / a]).collect();
    let bt = (0..a * a).map(|x| inv(x % a, x / a)).collect();
    (at, vr, bt)
}

fn wino_matrices() -> &'static WinoMatrices {
    static W: std::sync::OnceLock<WinoMatrices> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        let (at, g, bt) = winograd(WM, WR, &WINO_POINTS);
        let f = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect();
        let _ = g;
        WinoMatrices { at: f(at), bt: f(bt) }
    })
}

/// U[xi][o][c] = sum_tap G[xi][tap] w[o][c][tap] (computed in f64, one thread per point).
pub(super) fn wino_weights(w: &[f32], co: usize, ci: usize) -> Vec<f32> {
    let (_, g, _) = winograd(WM, WR, &WINO_POINTS);
    let mut u = vec![0f32; ALPHA * co * ci];
    std::thread::scope(|s| {
        for (xi, ux) in u.chunks_mut(co * ci).enumerate() {
            let g = &g;
            s.spawn(move || {
                for (oc, v) in ux.iter_mut().enumerate() {
                    let taps = &w[oc * WR..(oc + 1) * WR];
                    *v = (0..WR).map(|t| g[xi * WR + t] * taps[t] as f64).sum::<f64>() as f32;
                }
            });
        }
    });
    u
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn winograd_matches_direct_correlation() {
        let (at, g, bt) = winograd(WM, WR, &WINO_POINTS);
        let mut s = 12345u64;
        let mut rnd = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 33) as f64 / (1u64 << 31) as f64) - 0.5 };
        let d: Vec<f64> = (0..ALPHA).map(|_| rnd()).collect();
        let w: Vec<f64> = (0..WR).map(|_| rnd()).collect();
        let gw: Vec<f64> = (0..ALPHA).map(|x| (0..WR).map(|k| g[x * WR + k] * w[k]).sum()).collect();
        let bd: Vec<f64> = (0..ALPHA).map(|x| (0..ALPHA).map(|j| bt[x * ALPHA + j] * d[j]).sum()).collect();
        for i in 0..WM {
            let y: f64 = (0..ALPHA).map(|x| at[i * ALPHA + x] * gw[x] * bd[x]).sum();
            let want: f64 = (0..WR).map(|k| w[k] * d[i + k]).sum();
            assert!((y - want).abs() < 1e-9, "i {i}: {y} vs {want}");
        }
        let _ = wino_matrices().at.len();
    }
}
