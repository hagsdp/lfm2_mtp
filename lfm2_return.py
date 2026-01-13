import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
p = "./models/LFM2-2.6B"
tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(p, local_files_only=True, device_map="cpu")

x = tok("test", return_tensors="pt")["input_ids"]
out = m(input_ids=x, use_cache=True, output_hidden_states=True, return_dict=True)

print("logits:", tuple(out.logits.shape))
print("past type:", type(out.past_key_values))
try:
    print("past len:", len(out.past_key_values))
    print("layer0 type:", type(out.past_key_values[0]))
except Exception as e:
    print("past not indexable like a list:", e)

hs = out.hidden_states
print("hidden_states:", (len(hs), tuple(hs[-1].shape)) if hs is not None else None)
