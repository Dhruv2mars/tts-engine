"""Reference dumps from the official PyTorch implementation, for parity tests of the native engine.

Usage: python tools/ref/reference.py <model_dir> <out_dir>
Writes <out_dir>/*.safetensors: prompt ids, greedy codes, per-step semantic and codebook logits (greedy),
codec decode of those codes, codec encode of that audio, and a sampled run for listening. Prints CPU timings.
"""
import os, sys, time, resource, json
import numpy as np
import torch
import soundfile as sf
from safetensors.numpy import save_file
from transformers import AutoModel, AutoProcessor

model_dir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count())))
TEXT = os.environ.get("TEXT", "The quick brown fox jumps over the lazy dog. It was a bright, cold day in April.")
MAXN = int(os.environ.get("MAXN", "200"))

t0 = time.time()
processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.float32).eval()
print("load", round(time.time() - t0, 2), "s")

# --- record logits during greedy generation
rec = {"sem": [], "fast": []}
orig_sample_semantic = model._sample_semantic
def sample_semantic(history, logits, *a, **k):
    c = model.config
    rec["sem"].append(torch.cat([logits[0, c.semantic_begin_id:c.semantic_end_id + 1], logits[0, c.eos_token_id:c.eos_token_id + 1]]).float().numpy().copy())
    return orig_sample_semantic(history, logits, *a, **k)
model._sample_semantic = sample_semantic
orig_fast = model._fast_step
def fast_step(hidden, position):
    r = orig_fast(hidden, position)
    if position > 0:
        rec["fast"].append(r[0].float().numpy().copy())
    return r
model._fast_step = fast_step

inputs = processor(text=[TEXT], return_tensors="pt")
prompt, mask = model._prepare_prompt(None, None, inputs["prefix_input_ids"], inputs["prefix_attention_mask"], inputs["suffix_input_ids"], inputs["suffix_attention_mask"])
t0 = time.time()
with torch.inference_mode():
    outg = model.generate(**inputs, max_new_tokens=MAXN, do_sample=False, return_dict_in_generate=True)
tg = time.time() - t0
codes = outg.codes[0].numpy().astype(np.int64)
print("greedy frames", codes.shape[1], "finished", bool(outg.finished[0]), "time", round(tg, 2))
t0 = time.time()
wav, lens = model.decode_audio(outg.codes)
td = time.time() - t0
wav = wav[0, : int(lens[0])].numpy()
print("decode", round(td, 2), "s for", round(len(wav) / 44100, 2), "s audio")
sf.write(f"{out}/greedy.wav", wav, 44100)
save_file({
    "prompt": prompt[0].numpy().astype(np.int64),
    "codes": codes,
    "sem_logits": np.stack(rec["sem"]).astype(np.float32),
    "fast_logits": np.stack(rec["fast"]).astype(np.float32).reshape(len(rec["sem"]), -1, 4096) if rec["fast"] else np.zeros((0,)),
    "wav": wav.astype(np.float32),
}, f"{out}/greedy.safetensors")

# --- codec encode of the greedy audio (reference-voice path)
t0 = time.time()
audio = torch.from_numpy(wav)[None, None]
rc, rl = model.encode_audio(audio, torch.tensor([len(wav)]))
te = time.time() - t0
print("encode", round(te, 2), "s, frames", int(rl[0]))
save_file({"audio": wav.astype(np.float32), "codes": rc[0, :, : int(rl[0])].numpy().astype(np.int64)}, f"{out}/encode.safetensors")

# --- prompt with a reference voice (codes) + teacher-forced first steps
rec["sem"].clear(); rec["fast"].clear()
ref_text = TEXT
inputs2 = processor(text=["Hello there, this is a second sentence."], reference_text=[ref_text], reference_codes=[rc[0, :, : int(rl[0])]], return_tensors="pt")
prompt2, _ = model._prepare_prompt(None, None, inputs2["prefix_input_ids"], inputs2["prefix_attention_mask"], inputs2["suffix_input_ids"], inputs2["suffix_attention_mask"], inputs2["reference_codes"], inputs2["reference_code_lengths"])
with torch.inference_mode():
    out2 = model.generate(**inputs2, max_new_tokens=60, do_sample=False, return_dict_in_generate=True)
save_file({
    "prompt": prompt2[0].numpy().astype(np.int64),
    "codes": out2.codes[0].numpy().astype(np.int64),
    "sem_logits": np.stack(rec["sem"]).astype(np.float32),
}, f"{out}/clone.safetensors")
print("clone prompt", prompt2.shape[-1], "frames", out2.codes.shape[-1])

# --- sampled run (official defaults) for listening + timing
model._sample_semantic = orig_sample_semantic; model._fast_step = orig_fast
torch.manual_seed(1234)
t0 = time.time()
with torch.inference_mode():
    outs = model.generate(**inputs, max_new_tokens=1024, temperature=0.8, top_p=0.95, top_k=50, do_sample=True, return_dict_in_generate=True)
ts = time.time() - t0
t0 = time.time()
wav2, l2 = model.decode_audio(outs.codes)
td2 = time.time() - t0
wav2 = wav2[0, : int(l2[0])].numpy()
sf.write(f"{out}/sampled.wav", wav2, 44100)
secs = len(wav2) / 44100
print(json.dumps({"sampled_frames": int(outs.codes.shape[-1]), "audio_s": round(secs, 2), "gen_s": round(ts, 2), "decode_s": round(td2, 2), "rtf": round((ts + td2) / secs, 3),
                  "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10), 1)}))
