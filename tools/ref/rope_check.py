import torch, numpy as np
f = 1.0 / (10000 ** (torch.arange(0, 64, 2).float() / 64))
print("FREQ_BITS", ",".join("0x%08x" % x for x in f.numpy().view(np.uint32)))
g = f.numpy()
L = 40000
ph = torch.outer(torch.arange(L), f)
v = torch.polar(torch.ones_like(ph), ph)
c = torch.stack((v.real, v.imag), -1).to(torch.bfloat16).float().numpy()
ph64 = (np.arange(L)[:, None].astype(np.float32) * g[None, :]).astype(np.float32)
print("phase mismatch", int((ph.numpy() != ph64).sum()))
ph64 = ph64.astype(np.float64)
c2 = np.stack((np.cos(ph64), np.sin(ph64)), -1).astype(np.float32)
c2 = torch.from_numpy(c2).to(torch.bfloat16).float().numpy()
print("rope table mismatches", int((c != c2).sum()), "of", c.size)
