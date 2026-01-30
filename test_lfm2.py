import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

target_id = "LiquidAI/LFM2-1.2B"
draft_id  = "LiquidAI/LFM2-350M"

tok = AutoTokenizer.from_pretrained(target_id)

target = AutoModelForCausalLM.from_pretrained(
    target_id, device_map="auto", dtype=torch.bfloat16
)
draft = AutoModelForCausalLM.from_pretrained(
    draft_id, device_map="auto", dtype=torch.bfloat16
)

messages = [{"role": "user", "content": "Explain decoding in LLMs in 3 bullet points."}]
input_ids = tok.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", tokenize=True
).to(target.device)

out = target.generate(
    input_ids,
    assistant_model=draft,          # speculative decoding
    max_new_tokens=120,
    do_sample=True,                # LFM2 recommends sampling
    temperature=0.3,
    min_p=0.15,
    repetition_penalty=1.05,
)

print(tok.decode(out[0], skip_special_tokens=True))