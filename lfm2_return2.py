import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

p = "./models/LFM2-2.6B"
tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(p, local_files_only=True, device_map="cpu")

x = tok("hello", return_tensors="pt")["input_ids"]
out = m(input_ids=x, use_cache=True, output_hidden_states=True, return_dict=True)

cache = out.past_key_values
print("cache type:", type(cache))
methods = [n for n in dir(cache) if any(k in n.lower() for k in ["crop","reorder","to_legacy","get_seq","len","update"])]
print("interesting methods:", methods)

# if crop exists, test it safely
if hasattr(cache, "crop"):
    try:
        cache2 = cache
        cache2.crop(1)
        print("crop(1) ok")
    except Exception as e:
        print("crop(1) failed:", e)

