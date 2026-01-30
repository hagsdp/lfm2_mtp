import argparse
import json
import pathlib
import sys

import torch


def ensure_transformers_flashattn_compat():
    # Newer transformers renamed is_flash_attn_available -> is_flash_attn_2_available
    try:
        import transformers.utils as tutils
        if not hasattr(tutils, "is_flash_attn_available") and hasattr(
            tutils, "is_flash_attn_2_available"
        ):
            tutils.is_flash_attn_available = tutils.is_flash_attn_2_available
    except Exception:
        pass


def add_local_medusa_to_path():
    here = pathlib.Path(__file__).resolve().parent
    medusa_dir = here / "Medusa"
    if medusa_dir.exists():
        sys.path.insert(0, str(medusa_dir))


def load_medusa_repo_config(model_id: str) -> dict:
    from huggingface_hub import hf_hub_download

    cfg_path = hf_hub_download(repo_id=model_id, filename="config.json")
    with open(cfg_path, "r") as f:
        return json.load(f)


def load_medusa_head_state_dict(model_id: str) -> dict:
    """
    Medusa HF repos typically store head weights as:
      - medusa_lm_head.safetensors (preferred)
      - medusa_lm_head.pt          (fallback)
    """
    from huggingface_hub import hf_hub_download

    # Try safetensors first
    try:
        from safetensors.torch import load_file as safetensors_load

        st_path = hf_hub_download(repo_id=model_id, filename="medusa_lm_head.safetensors")
        return safetensors_load(st_path)
    except Exception:
        pass

    # Fallback to .pt
    pt_path = hf_hub_download(repo_id=model_id, filename="medusa_lm_head.pt")
    return torch.load(pt_path, map_location="cpu")


def apply_medusa_head_weights(model, head_sd: dict):
    """
    Different checkpoints may store keys with/without prefixes.
    We try a few common key normalizations.
    """
    # Strip common wrappers
    cleaned = {}
    for k, v in head_sd.items():
        if k.startswith("module."):
            k = k[len("module.") :]
        cleaned[k] = v
    head_sd = cleaned

    # 1) Try direct load
    missing, unexpected = model.load_state_dict(head_sd, strict=False)

    # If nothing matched (often happens when checkpoint contains ONLY medusa_head.* without prefix)
    if len(unexpected) == len(head_sd):
        # 2) Try prefixing with "medusa_head."
        prefixed = {f"medusa_head.{k}": v for k, v in head_sd.items()}
        model.load_state_dict(prefixed, strict=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--medusa",
        type=str,
        default="FasterDecoding/medusa-vicuna-7b-v1.3",
        help="HF repo id or local path holding medusa_lm_head.* and config.json",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Override the base model (otherwise read from medusa config.json)",
    )
    parser.add_argument("--prompt", type=str, default="Explain Medusa decoding in 3 bullets.")
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--load-in-8bit", action="store_true")
    args = parser.parse_args()

    ensure_transformers_flashattn_compat()
    add_local_medusa_to_path()

    # Import after compat/path setup
    from transformers import AutoConfig
    from transformers.modeling_utils import PreTrainedModel
    from medusa.model.medusa_model_new import MedusaModel  # your class

    # Read medusa repo config manually (don’t use AutoConfig on it)
    mcfg = load_medusa_repo_config(args.medusa)
    base_model = args.base_model or mcfg.get("base_model_name_or_path")
    if not base_model:
        raise ValueError(
            "Could not determine base model. Provide --base-model or ensure config.json "
            "contains base_model_name_or_path."
        )

    medusa_num_heads = int(mcfg.get("medusa_num_heads", 2))
    medusa_num_layers = int(mcfg.get("medusa_num_layers", 1))

    # Load base model config and inject medusa params
    base_cfg = AutoConfig.from_pretrained(base_model)
    base_cfg.medusa_num_heads = medusa_num_heads
    base_cfg.medusa_num_layers = medusa_num_layers

    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    device_map = "auto" if torch.cuda.is_available() else None

    # IMPORTANT: bypass MedusaModel.from_pretrained (it tries AutoConfig on the medusa repo)
    # and directly call transformers' base loader on the base model id.
    model = PreTrainedModel.from_pretrained.__func__(
        MedusaModel,
        base_model,
        config=base_cfg,
        torch_dtype=torch_dtype,
        device_map=device_map,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
    )
    model.eval()

    # Load Medusa head weights from the medusa repo
    head_sd = load_medusa_head_state_dict(args.medusa)
    apply_medusa_head_weights(model, head_sd)

    tok = model.get_tokenizer() if hasattr(model, "get_tokenizer") else model.tokenizer
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    inputs = tok(args.prompt, return_tensors="pt")
    device = model.device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    prev = ""
    with torch.no_grad():
        for step in model.medusa_generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask", None),
            temperature=args.temperature,
            max_steps=args.max_steps,
        ):
            text = step["text"]
            print(text[len(prev):], end="", flush=True)
            prev = text
    print()


if __name__ == "__main__":
    main()
