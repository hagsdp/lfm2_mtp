import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer, AutoConfig
from medusa.model.medusa_model_new import MedusaLfm2Model
from medusa.model.medusa_choices import mc_sim_7b_63  # or whatever choices you want
from medusa.model.utils import generate_medusa_buffers

BASE = "./models/LFM2-2.6B"

tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
cfg = AutoConfig.from_pretrained(BASE, local_files_only=True)

# Add Medusa fields expected by the wrapper
cfg.medusa_num_heads = 2
cfg.medusa_num_layers = 1

m = MedusaLfm2Model(cfg).eval()

prompt = "Explain Medusa decoding in one sentence."
input_ids = tok(prompt, return_tensors="pt")["input_ids"]

# If medusa_generate is only implemented on other classes, we’ll add it next.
with torch.no_grad():
    logits, medusa_logits, pkv = m(input_ids=input_ids, use_cache=True)

print("base logits:", logits.shape)
print("medusa logits:", medusa_logits.shape)
print("pkv type:", type(pkv), "seq_len:", pkv.get_seq_length() if hasattr(pkv, "get_seq_length") else "n/a")
