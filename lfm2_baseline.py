import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = "./models/LFM2-2.6B"

tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True, device_map="cpu")

prompt = "Hello! Give me two short bullet points about Medusa decoding."
inputs = tok(prompt, return_tensors="pt")

with torch.no_grad():
    out = m.generate(**inputs, max_new_tokens=40, do_sample=False, use_cache=True)

print(tok.decode(out[0], skip_special_tokens=True))
