"""Compare teacher-forced logits against the f32 reference: max/mean |diff|, argmax agreement,
and mean KL(ref || x) of the sampling distribution (top-k 50, temperature 0.7) per decision.
Usage: python tools/ref/compare.py <greedy.safetensors> <name>=<file> ...  (file: .safetensors or raw .f32 dump)"""
import sys, numpy as np
from safetensors.numpy import load_file
ref = load_file(sys.argv[1])
F = ref["codes"].shape[1]
rs, rf = ref["sem_logits"][:F].astype(np.float64), ref["fast_logits"].reshape(-1, 9, 4096)[:F].astype(np.float64)
def kl(a, b, T=0.7, k=50):
    out = []
    for x, y in zip(a, b):
        idx = np.argsort(-x)[:k]
        p = np.exp((x[idx] - x[idx].max()) / T); p /= p.sum()
        q = np.exp((y[idx] - y[idx].max()) / T); q /= q.sum()
        out.append(float((p * (np.log(p + 1e-30) - np.log(q + 1e-30))).sum()))
    return np.mean(out), np.max(out)
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    if path.endswith(".safetensors"):
        d = load_file(path); s, f = d["sem_logits"].astype(np.float64), d["fast_logits"].reshape(F, 9, 4096).astype(np.float64)
    else:
        raw = np.fromfile(path, dtype=np.float32).astype(np.float64)
        s = raw[: F * 4097].reshape(F, 4097); f = raw[F * 4097 :].reshape(F, 9, 4096)
    fs, ff = f.reshape(-1, 4096), rf.reshape(-1, 4096)
    ks, kf = kl(rs, s), kl(ff, fs)
    print(f"{name:10s} sem max {np.abs(s-rs).max():.4f} mean {np.abs(s-rs).mean():.5f} agree {(s.argmax(-1)==rs.argmax(-1)).mean()*100:.1f}% KL mean {ks[0]:.2e} max {ks[1]:.2e} | cb max {np.abs(fs-ff).max():.4f} mean {np.abs(fs-ff).mean():.5f} agree {(fs.argmax(-1)==ff.argmax(-1)).mean()*100:.1f}% KL mean {kf[0]:.2e} max {kf[1]:.2e}")
