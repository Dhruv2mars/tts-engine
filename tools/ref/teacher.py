"""Teacher-forced logits of the reference model in a given dtype, for the greedy dump's prompt+codes.
Usage: python tools/ref/teacher.py <model_dir> <greedy.safetensors> <dtype: float32|bfloat16> <out.safetensors>"""
import sys, torch, numpy as np
from safetensors.numpy import load_file, save_file
from transformers import AutoModel
md, ref, dt, out = sys.argv[1:5]
dtype = getattr(torch, dt)
m = AutoModel.from_pretrained(md, trust_remote_code=True, dtype=dtype).eval()
r = load_file(ref)
prompt = torch.from_numpy(r["prompt"])            # [11, T]
codes = torch.from_numpy(r["codes"])              # [10, F]
c = m.config
F = codes.shape[1]
cols = torch.cat([prompt, torch.cat([codes[:1] + c.semantic_begin_id, codes], 0)], 1)[None]  # [1, 11, T+F]
with torch.inference_mode():
    logits, hidden = m(cols, return_dict=False)
    T = prompt.shape[1]
    sem = torch.cat([logits[0, T - 1 : T - 1 + F, c.semantic_begin_id : c.semantic_end_id + 1], logits[0, T - 1 : T - 1 + F, c.eos_token_id : c.eos_token_id + 1]], -1)
    normed = m.norm(hidden[0, T - 1 : T - 1 + F])
    m._setup_generation_caches(1, 1, dtype)
    fast = []
    for f in range(F):
        m._fast_step(m.fast_project_in(normed[f : f + 1])[None], 0)
        for p in range(1, 10):
            e = m.fast_embeddings(codes[p - 1, f : f + 1])[:, None]
            fast.append(m._fast_step(e, p)[0].float().numpy())
save_file({"sem_logits": sem.float().numpy(), "fast_logits": np.stack(fast).reshape(F, 9, 4096)}, out)
print("ok", F)
