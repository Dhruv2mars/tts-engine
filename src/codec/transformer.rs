//! The codec's causal sliding-window transformer (decoder and encoder stages) and its KV state.

use super::*;

pub(super) struct TfLayer<'a> {
    pub(super) attn_norm: &'a [f32],
    pub(super) wqkv: &'a [f32],
    pub(super) wo: &'a [f32],
    pub(super) g_attn: &'a [f32],
    pub(super) ffn_norm: &'a [f32],
    pub(super) w1: &'a [f32],
    pub(super) w2: &'a [f32],
    pub(super) w3: &'a [f32],
    pub(super) g_ffn: &'a [f32],
}

/// Causal sliding-window transformer (ArkttsCodecWindowTransformer with dim == input_dim).
pub(super) struct Transformer<'a> {
    pub(super) layers: Vec<TfLayer<'a>>,
    pub(super) norm: &'a [f32],
    pub(super) heads: usize,
    pub(super) kv_heads: usize,
    pub(super) ffn: usize,
    pub(super) window: usize,
}

pub(super) struct TfState {
    pub(super) pos: usize,
    pub(super) k: Vec<Vec<f32>>,
    pub(super) v: Vec<Vec<f32>>,
}

impl<'a> Transformer<'a> {
    pub(super) fn load(s: &'a Store, p: &str, heads: usize, window: usize) -> Res<Transformer<'a>> {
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

    pub(super) fn state(&self) -> TfState {
        TfState { pos: 0, k: vec![Vec::new(); self.layers.len()], v: vec![Vec::new(); self.layers.len()] }
    }

    /// n new positions of x (time-major, D wide), in place.
    pub(super) fn forward(&self, pool: &Pool, x: &mut [f32], n: usize, st: &mut TfState) {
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