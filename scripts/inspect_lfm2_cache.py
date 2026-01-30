#!/usr/bin/env python3
"""
Inspect the LFM2 cache object structure and tensor layouts.

This script is intentionally defensive because the exact cache class and
its internal fields vary across Transformers versions. It focuses on:
- What type `past_key_values` is (Cache vs Lfm2HybridConvCache)
- Which internal tensors exist (key/value caches, conv caches)
- Their shapes, dtypes, devices, and batch/seq axes

Usage (example):
  .venv/bin/python scripts/inspect_lfm2_cache.py \
    --model_dir models/LFM2-2.6B \
    --prompt "Hello from LFM2"
"""

from __future__ import annotations

import argparse
import inspect
from dataclasses import dataclass
from typing import Any, Iterable


def _safe_attr_names(obj: Any) -> list[str]:
    try:
        return sorted(set(dir(obj)))
    except Exception:
        return []


def _iter_tensor_fields(obj: Any) -> Iterable[tuple[str, Any]]:
    """Yield (name, value) fields that are tensors or lists of tensors."""
    names = _safe_attr_names(obj)
    for name in names:
        if name.startswith("_"):
            continue
        try:
            val = getattr(obj, name)
        except Exception:
            continue
        yield name, val


def _is_tensor(x: Any) -> bool:
    try:
        import torch

        return torch.is_tensor(x)
    except Exception:
        return False


def _tensor_summary(x: Any) -> str:
    import torch

    if not torch.is_tensor(x):
        return "<non-tensor>"
    shape = tuple(x.shape)
    return f"shape={shape} dtype={x.dtype} device={x.device}"


def _summarize_value(name: str, val: Any) -> list[str]:
    import torch

    lines: list[str] = []
    if torch.is_tensor(val):
        lines.append(f"- {name}: tensor {_tensor_summary(val)}")
        return lines

    if isinstance(val, (list, tuple)):
        if len(val) == 0:
            lines.append(f"- {name}: empty {type(val).__name__}")
            return lines

        tensor_elems = [v for v in val if torch.is_tensor(v)]
        if tensor_elems:
            lines.append(
                f"- {name}: {type(val).__name__} len={len(val)} tensors={len(tensor_elems)}"
            )
            # show a few representative entries
            for i, v in enumerate(val[:6]):
                if torch.is_tensor(v):
                    lines.append(f"  - {name}[{i}]: {_tensor_summary(v)}")
                else:
                    lines.append(f"  - {name}[{i}]: {type(v).__name__}")
            return lines

        # non-tensor list/tuple; keep it short
        lines.append(f"- {name}: {type(val).__name__} len={len(val)} (non-tensor elements)")
        return lines

    # scalar / other object
    if isinstance(val, (int, float, bool, str)):
        lines.append(f"- {name}: {val!r}")
    else:
        lines.append(f"- {name}: {type(val).__name__}")
    return lines


def _describe_cache(cache: Any) -> str:
    import torch

    out: list[str] = []
    out.append(f"Cache type: {type(cache)}")

    # Try to find core cache-like fields first
    priority_fields = [
        "key_cache",
        "value_cache",
        "conv_cache",
        "caches",
        "layers",
        "cache_position",
        "max_batch_size",
        "max_cache_len",
        "_max_cache_len",
    ]

    seen = set()
    for name in priority_fields:
        if hasattr(cache, name):
            try:
                val = getattr(cache, name)
                out.extend(_summarize_value(name, val))
                seen.add(name)
            except Exception as exc:
                out.append(f"- {name}: <error: {exc}>")

    # Then scan other public fields that look informative
    for name, val in _iter_tensor_fields(cache):
        if name in seen:
            continue
        try:
            # only show tensors / tensor lists / obvious cache metadata
            if _is_tensor(val) or (
                isinstance(val, (list, tuple)) and any(_is_tensor(v) for v in val)
            ):
                out.extend(_summarize_value(name, val))
        except Exception:
            continue

    # Try to report approximate attention layer count if possible
    if hasattr(cache, "key_cache") and isinstance(cache.key_cache, (list, tuple)):
        non_empty_k = [k for k in cache.key_cache if _is_tensor(k) and k.numel() > 0]
        out.append(f"Non-empty attention key cache layers: {len(non_empty_k)}")
        non_empty_idx = [
            i for i, k in enumerate(cache.key_cache) if _is_tensor(k) and k.numel() > 0
        ]
        if non_empty_idx:
            out.append(f"Non-empty key_cache indices: {non_empty_idx}")

    if hasattr(cache, "conv_cache") and isinstance(cache.conv_cache, (list, tuple)):
        non_empty_c = [c for c in cache.conv_cache if _is_tensor(c) and c.numel() > 0]
        out.append(f"Non-empty conv cache layers: {len(non_empty_c)}")
        non_empty_idx = [
            i for i, c in enumerate(cache.conv_cache) if _is_tensor(c) and c.numel() > 0
        ]
        if non_empty_idx:
            out.append(f"Non-empty conv_cache indices: {non_empty_idx[:12]}{' ...' if len(non_empty_idx) > 12 else ''}")

    return "\n".join(out)


def _maybe_print_source_symbols() -> None:
    """Print a small excerpt of LFM2 cache-related classes if available."""
    try:
        from transformers.models.lfm2 import modeling_lfm2 as m
    except Exception as exc:
        print(f"[warn] Could not import transformers.models.lfm2.modeling_lfm2: {exc}")
        return

    print("\n[Cache-related symbols in modeling_lfm2]")
    names = [n for n in dir(m) if "Cache" in n or "cache" in n.lower()]
    for n in sorted(names):
        print(f"- {n}")

    for cls_name in ["Lfm2HybridConvCache"]:
        if hasattr(m, cls_name):
            cls = getattr(m, cls_name)
            print(f"\n[Source head: {cls_name}]")
            try:
                src = inspect.getsource(cls).splitlines()
                for line in src[:80]:
                    print(line)
            except Exception as exc:
                print(f"  <unable to show source: {exc}>")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect LFM2 cache structure")
    parser.add_argument("--model_dir", required=True, help="Path or HF id for LFM2 model")
    parser.add_argument("--prompt", default="Hello from LFM2", help="Prompt for a small forward pass")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
        help="Torch dtype to request",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="Device / device_map to use",
    )
    parser.add_argument(
        "--print_source",
        action="store_true",
        help="Attempt to print cache class sources from transformers",
    )
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        raise SystemExit(
            "This script requires `transformers` and `torch` installed in the active environment.\n"
            f"Import error: {exc}"
        )

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map[args.dtype]

    print("[loading tokenizer]")
    tok = AutoTokenizer.from_pretrained(args.model_dir)

    print("[loading model]")
    if args.device == "auto":
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir,
            device_map="auto",
            torch_dtype=torch_dtype,
        )
        device = next(model.parameters()).device
    else:
        device = torch.device(args.device)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir,
            torch_dtype=torch_dtype,
        ).to(device)

    inputs = tok(args.prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    attn_mask = inputs.get("attention_mask", None)
    if attn_mask is not None:
        attn_mask = attn_mask.to(device)

    print("\n[prefill forward]")
    out = model(
        input_ids=input_ids,
        attention_mask=attn_mask,
        use_cache=True,
        return_dict=True,
        output_hidden_states=False,
    )

    pkv = out.past_key_values
    print(_describe_cache(pkv))

    # One-token decode step to see cache growth / behavior
    print("\n[decode step: one token]")
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    attn_mask_step = torch.ones(
        (input_ids.size(0), input_ids.size(1) + 1),
        dtype=torch.long,
        device=device,
    )

    out_step = model(
        input_ids=next_token,
        attention_mask=attn_mask_step,
        past_key_values=pkv,
        use_cache=True,
        return_dict=True,
        output_hidden_states=False,
    )

    pkv_step = out_step.past_key_values
    print(_describe_cache(pkv_step))

    if args.print_source:
        _maybe_print_source_symbols()

    # Best-effort mapping to config.layer_types for attention layers
    try:
        import json
        from pathlib import Path

        cfg_path = Path(args.model_dir) / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            layer_types = cfg.get("layer_types", None)
            if isinstance(layer_types, list) and layer_types:
                attn_idx = [i for i, t in enumerate(layer_types) if "attention" in str(t)]
                print("\n[config layer_types]")
                print(f"- total layers: {len(layer_types)}")
                print(f"- attention layer indices: {attn_idx}")
    except Exception as exc:
        print(f"[warn] Could not map cache indices to layer_types: {exc}")


if __name__ == "__main__":
    main()
