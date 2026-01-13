import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer, AutoConfig
from medusa.model.medusa_model_new import MedusaLfm2Model
from medusa.model.medusa_choices import mc_sim_7b_63

MODEL_PATH = "./models/LFM2-2.6B"

cfg = AutoConfig.from_pretrained(MODEL_PATH, local_files_only=True)
cfg.medusa_num_heads = 2
cfg.medusa_num_layers = 1

model = MedusaLfm2Model.from_pretrained(
    MODEL_PATH,
    config=cfg,
    local_files_only=True,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    device_map="auto",
).eval()

tok = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)

prompt = "Give me two short bullet points about Medusa decoding."
input_ids = tok([prompt], return_tensors="pt").input_ids.to(model.device)

with torch.no_grad():
    out_ids = model.medusa_generate(
        input_ids=input_ids,
        medusa_choices=mc_sim_7b_63,
        temperature=0.7,
        posterior_threshold=0.09,
        posterior_alpha=0.3,
        top_p=0.8,
        sampling="typical",
        fast=True,
        max_steps=64,
    )

gen = out_ids[0, input_ids.shape[1]:]
print(tok.decode(gen, skip_special_tokens=True))
print("generated tokens:", gen.numel())
