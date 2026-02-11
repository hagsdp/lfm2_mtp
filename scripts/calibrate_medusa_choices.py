#!/usr/bin/env python3
"""
Calibrate Medusa tree choices from a prompt dataset, then visualize tree building/pruning.

This script implements the sparse-tree idea described in Medusa (arXiv:2401.10774,
Section 3.3.3), and adds extra search/pruning strategies for side-by-side comparison.

Outputs:
  - head_accuracy.json                 (calibrated A[head, topk])
  - tree_results.json                  (choices + scores per strategy)
  - tree_compare.png                   (tree plots)
  - objective_compare.png              (bar chart)
  - best_medusa_choices.py             (ready-to-paste Python list)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Sequence, Tuple

import numpy as np
import torch

if TYPE_CHECKING:
    from transformers import AutoTokenizer
    from medusa_lfm2_selfcontained import MedusaLfm2Model

try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **kwargs):  # type: ignore
        return x

try:
    from matplotlib import pyplot as plt
except Exception:
    plt = None


PathT = Tuple[int, ...]


def _lazy_import_medusa():
    from transformers import AutoTokenizer  # type: ignore
    from medusa_lfm2_selfcontained import MedusaLfm2Model, get_medusa_choices  # type: ignore
    return AutoTokenizer, MedusaLfm2Model, get_medusa_choices


def _get_model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _parse_max_child(raw: Sequence[int], max_depth: int, default_width: int) -> List[int]:
    if not raw:
        return [default_width] * max_depth
    out = list(raw)
    if len(out) < max_depth:
        out.extend([out[-1]] * (max_depth - len(out)))
    return out[:max_depth]


def load_ultrachat_prompts(path: str, n: int, seed: int) -> List[str]:
    with open(path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {path}, got {type(data).__name__}")
    idx = list(range(len(data)))
    rnd = random.Random(seed)
    rnd.shuffle(idx)
    prompts: List[str] = []
    for i in idx:
        convo = data[i]
        if not isinstance(convo, list):
            continue
        user_msg = None
        for turn in convo:
            if isinstance(turn, dict) and turn.get("role") == "user":
                content = turn.get("content")
                if isinstance(content, str) and content.strip():
                    user_msg = content.strip()
                    break
        if user_msg:
            prompts.append(user_msg)
        if len(prompts) >= n:
            break
    if not prompts:
        raise ValueError(f"No usable user prompts found in {path}")
    return prompts


@torch.inference_mode()
def rollout_medusa_topk(
    model: MedusaLfm2Model,
    tokenizer: AutoTokenizer,
    prompt: str,
    topk: int,
    steps_per_prompt: int,
    max_prompt_tokens: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      medusa_topk: [T, H, K]
      greedy_tokens: [T]
    """
    device = _get_model_device(model)
    enc = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_tokens,
    )
    input_ids = enc["input_ids"].to(device)
    if input_ids.numel() == 0:
        raise ValueError("Prompt tokenized to empty input.")

    attn = torch.ones_like(input_ids, dtype=torch.long, device=device)
    medusa_logits, out, logits = model(
        input_ids=input_ids,
        attention_mask=attn,
        past_key_values=None,
        use_cache=True,
        output_hidden_states=True,
        medusa_forward=True,
        return_dict=True,
    )
    pkv = out.past_key_values
    prefix_len = int(input_ids.shape[1])

    # Step 0: prediction from prompt prefill state
    medusa_step = torch.topk(medusa_logits[:, 0, -1, :], k=topk, dim=-1).indices
    next_token = logits[:, -1:, :].argmax(dim=-1)

    medusa_steps = [medusa_step.detach().cpu().numpy()]
    greedy_steps = [int(next_token.item())]

    for _ in range(max(0, steps_per_prompt - 1)):
        prefix_len += 1
        attn_step = torch.ones((1, prefix_len), dtype=torch.long, device=device)
        pos = torch.tensor([[prefix_len - 1]], dtype=torch.long, device=device)
        medusa_logits, out, logits = model(
            input_ids=next_token,
            attention_mask=attn_step,
            past_key_values=pkv,
            position_ids=pos,
            cache_position=pos.view(-1),
            use_cache=True,
            output_hidden_states=True,
            medusa_forward=True,
            return_dict=True,
        )
        pkv = out.past_key_values
        medusa_step = torch.topk(medusa_logits[:, 0, -1, :], k=topk, dim=-1).indices
        next_token = logits[:, -1:, :].argmax(dim=-1)
        medusa_steps.append(medusa_step.detach().cpu().numpy())
        greedy_steps.append(int(next_token.item()))

    return np.stack(medusa_steps, axis=0), np.asarray(greedy_steps, dtype=np.int64)


def calibrate_head_accuracy(
    model: MedusaLfm2Model,
    tokenizer: AutoTokenizer,
    prompts: Sequence[str],
    topk: int,
    steps_per_prompt: int,
    max_prompt_tokens: int,
    prompt_template: str | None,
) -> Tuple[np.ndarray, np.ndarray]:
    num_heads = int(model.medusa_num_heads)
    correct = np.zeros((num_heads, topk), dtype=np.int64)
    total = np.zeros((num_heads,), dtype=np.int64)

    for prompt in tqdm(prompts, desc="Calibrating"):
        if prompt_template and "{prompt}" in prompt_template:
            prompt = prompt_template.format(prompt=prompt)
        try:
            medusa_topk, greedy = rollout_medusa_topk(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                topk=topk,
                steps_per_prompt=steps_per_prompt,
                max_prompt_tokens=max_prompt_tokens,
            )
        except Exception as exc:
            print(f"[warn] Skipping prompt due to error: {exc}")
            continue

        # medusa_topk[t, h, k] predicts token at t + h + 1
        T = medusa_topk.shape[0]
        for h in range(num_heads):
            offset = h + 1
            usable = T - offset
            if usable <= 0:
                continue
            pred = medusa_topk[:usable, h, :]   # [usable, K]
            target = greedy[offset: offset + usable]  # [usable]
            hits = (pred == target[:, None]).sum(axis=0)
            correct[h] += hits.astype(np.int64)
            total[h] += int(usable)

    acc = np.divide(
        correct,
        np.maximum(total[:, None], 1),
        out=np.zeros_like(correct, dtype=np.float64),
        where=np.maximum(total[:, None], 1) > 0,
    )
    return acc, total


def path_score(path: PathT, accuracy: np.ndarray) -> float:
    s = 1.0
    for depth, choice in enumerate(path):
        if depth >= accuracy.shape[0] or choice >= accuracy.shape[1]:
            return 0.0
        s *= float(accuracy[depth, choice])
    return float(s)


def tree_objective(paths: Sequence[PathT], accuracy: np.ndarray) -> float:
    return float(sum(path_score(p, accuracy) for p in paths))


def enumerate_dense_paths(max_depth: int, max_child: Sequence[int]) -> List[PathT]:
    out: List[PathT] = []

    def rec(prefix: PathT) -> None:
        depth = len(prefix)
        if depth >= max_depth:
            return
        for c in range(max_child[depth]):
            node = prefix + (c,)
            out.append(node)
            rec(node)

    rec(tuple())
    return out


def build_uniform_bfs(max_depth: int, max_child: Sequence[int], num_nodes: int) -> List[PathT]:
    if num_nodes <= 0 or max_depth <= 0 or max_child[0] <= 0:
        return []
    out: List[PathT] = []
    q: List[PathT] = [(c,) for c in range(max_child[0])]
    while q and len(out) < num_nodes:
        cur = q.pop(0)
        out.append(cur)
        if len(cur) < max_depth:
            for c in range(max_child[len(cur)]):
                q.append(cur + (c,))
    return out


def build_paper_greedy(max_depth: int, max_child: Sequence[int], num_nodes: int, accuracy: np.ndarray) -> List[PathT]:
    """
    Greedy neighborhood expansion from Medusa Section 3.3.3 / official eval script.
    """
    if num_nodes <= 0 or max_depth <= 0 or max_child[0] <= 0:
        return []

    selected: List[PathT] = [(0,)]
    explored: Dict[PathT, float] = {(0,): path_score((0,), accuracy)}

    while len(selected) < num_nodes:
        neighbors: List[PathT] = []
        selected_set = set(selected)
        for node in selected:
            depth_idx = len(node) - 1
            # Sibling to the right
            if node[-1] + 1 < max_child[depth_idx]:
                neighbors.append(node[:-1] + (node[-1] + 1,))
            # First child
            if len(node) < max_depth:
                neighbors.append(node + (0,))

        best = None
        best_score = -1.0
        for cand in neighbors:
            if cand in selected_set:
                continue
            s = explored.get(cand)
            if s is None:
                s = path_score(cand, accuracy)
                explored[cand] = s
            if s > best_score:
                best = cand
                best_score = s
        if best is None:
            break
        selected.append(best)
    return selected


def build_best_first(max_depth: int, max_child: Sequence[int], num_nodes: int, accuracy: np.ndarray) -> List[PathT]:
    """
    Prune from the dense search space with a score-driven frontier.
    """
    if num_nodes <= 0 or max_depth <= 0 or max_child[0] <= 0:
        return []

    selected: List[PathT] = [(0,)]
    selected_set = {(0,)}
    frontier: set[PathT] = set((c,) for c in range(max_child[0]) if c != 0)

    def add_children(node: PathT) -> None:
        depth = len(node)
        if depth >= max_depth:
            return
        for c in range(max_child[depth]):
            child = node + (c,)
            if child not in selected_set:
                frontier.add(child)

    add_children((0,))
    while frontier and len(selected) < num_nodes:
        best = sorted(frontier, key=lambda p: (-path_score(p, accuracy), len(p), p))[0]
        frontier.remove(best)
        # parent must be selected for non-root children
        if len(best) > 1 and best[:-1] not in selected_set:
            continue
        selected.append(best)
        selected_set.add(best)
        add_children(best)
    return selected


def tree_layout(paths: Sequence[PathT]) -> Dict[PathT, Tuple[float, float]]:
    children: Dict[PathT, List[PathT]] = {}
    for p in paths:
        parent = p[:-1]
        children.setdefault(parent, []).append(p)
    for k in list(children.keys()):
        children[k] = sorted(children[k])

    pos: Dict[PathT, Tuple[float, float]] = {}
    x_state = [0.0]

    def dfs(node: PathT, depth: int) -> float:
        kids = children.get(node, [])
        if not kids:
            x = x_state[0]
            x_state[0] += 1.0
        else:
            xs = [dfs(k, depth + 1) for k in kids]
            x = sum(xs) / len(xs)
        pos[node] = (x, -float(depth))
        return x

    dfs(tuple(), 0)
    return pos


def plot_tree(ax, paths: Sequence[PathT], accuracy: np.ndarray, title: str) -> None:
    if not paths:
        ax.axis("off")
        ax.set_title(f"{title}\n(empty)")
        return

    pos = tree_layout(paths)
    node_scores = {p: path_score(p, accuracy) for p in paths}
    max_score = max(node_scores.values()) if node_scores else 1.0
    cmap = plt.cm.viridis

    # edges
    for p in paths:
        parent = p[:-1]
        x0, y0 = pos[parent]
        x1, y1 = pos[p]
        ax.plot([x0, x1], [y0, y1], color="#888888", linewidth=1.2, zorder=1)

    # root
    rx, ry = pos[tuple()]
    ax.scatter([rx], [ry], s=80, color="#222222", zorder=3)
    ax.text(rx, ry + 0.12, "root", ha="center", va="bottom", fontsize=8)

    # nodes
    xs, ys, cs, labels = [], [], [], []
    for p in paths:
        x, y = pos[p]
        xs.append(x)
        ys.append(y)
        cs.append(node_scores[p] / max_score if max_score > 0 else 0.0)
        labels.append(str(p[-1]))
    ax.scatter(xs, ys, c=cs, cmap=cmap, s=85, edgecolor="black", linewidth=0.35, zorder=3)
    for x, y, lbl in zip(xs, ys, labels):
        ax.text(x, y + 0.08, lbl, ha="center", va="bottom", fontsize=7)

    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)


def choices_to_jsonable(paths: Sequence[PathT]) -> List[List[int]]:
    return [list(p) for p in paths]


def depth_hist(paths: Sequence[PathT]) -> Dict[str, int]:
    c = Counter(len(p) for p in paths)
    return {str(k): int(v) for k, v in sorted(c.items())}


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate and search better Medusa choices.")

    # Calibration/model args
    p.add_argument("--model_dir", type=str, default=None, help="Base model directory (required unless --accuracy_json is given).")
    p.add_argument("--medusa_head_path", type=str, default=None, help="Path to medusa_head.safetensors.")
    p.add_argument("--local_files_only", action="store_true", default=True)
    p.add_argument("--ultrachat_path", type=str, default="ultrachat_5k.json")
    p.add_argument("--num_prompts", type=int, default=200)
    p.add_argument("--steps_per_prompt", type=int, default=32)
    p.add_argument("--max_prompt_tokens", type=int, default=512)
    p.add_argument("--prompt_template", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])

    # Search args
    p.add_argument("--topk", type=int, default=10, help="Top-k per head for calibration and tree search width cap.")
    p.add_argument("--max_depth", type=int, default=None, help="Tree depth (default: number of heads in accuracy table).")
    p.add_argument("--max_child", nargs="*", type=int, default=None, help="Per-depth branching limits, e.g. --max_child 10 10 10")
    p.add_argument("--num_nodes", type=int, default=39, help="Target number of medusa choices (excluding root).")

    # IO args
    p.add_argument("--accuracy_json", type=str, default=None, help="Skip calibration and load existing accuracy JSON.")
    p.add_argument("--out_dir", type=str, default="plots/medusa_tree_calibration")
    p.add_argument("--skip_plots", action="store_true")
    p.add_argument("--compare_presets", nargs="*", default=["small", "medium", "large"], help="Preset trees from self-contained script to score.")

    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    accuracy: np.ndarray
    total_per_head: np.ndarray

    if args.accuracy_json:
        with open(args.accuracy_json, "r") as f:
            payload = json.load(f)
        accuracy = np.asarray(payload["accuracy"], dtype=np.float64)
        total_per_head = np.asarray(payload.get("total_per_head", [0] * accuracy.shape[0]), dtype=np.int64)
        print(f"[load] Loaded accuracy table from {args.accuracy_json} with shape={accuracy.shape}")
    else:
        AutoTokenizer, MedusaLfm2Model, _ = _lazy_import_medusa()
        if not args.model_dir:
            raise ValueError("--model_dir is required when --accuracy_json is not provided.")

        if args.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = args.device
        dtype = torch.float16 if device == "cuda" else torch.float32

        print(f"[load] model_dir={args.model_dir}")
        model = MedusaLfm2Model.from_pretrained(
            args.model_dir,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
            local_files_only=args.local_files_only,
        )
        model.eval()

        tokenizer = AutoTokenizer.from_pretrained(
            args.model_dir,
            local_files_only=args.local_files_only,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if args.medusa_head_path:
            print(f"[load] medusa heads={args.medusa_head_path}")
            model.load_medusa_heads(args.medusa_head_path, strict=False)
        print(f"[load] medusa heads inferred: {model.medusa_num_heads}")

        prompts = load_ultrachat_prompts(args.ultrachat_path, args.num_prompts, args.seed)
        print(f"[calib] prompts={len(prompts)} steps_per_prompt={args.steps_per_prompt} topk={args.topk}")
        accuracy, total_per_head = calibrate_head_accuracy(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            topk=args.topk,
            steps_per_prompt=args.steps_per_prompt,
            max_prompt_tokens=args.max_prompt_tokens,
            prompt_template=args.prompt_template,
        )
        with open(out_dir / "head_accuracy.json", "w") as f:
            json.dump(
                {
                    "accuracy": accuracy.tolist(),
                    "total_per_head": total_per_head.tolist(),
                    "topk": int(args.topk),
                    "num_prompts": int(len(prompts)),
                    "steps_per_prompt": int(args.steps_per_prompt),
                },
                f,
                indent=2,
            )
        print(f"[save] {out_dir / 'head_accuracy.json'}")

    max_depth = int(args.max_depth) if args.max_depth is not None else int(accuracy.shape[0])
    max_depth = max(1, min(max_depth, int(accuracy.shape[0])))
    default_width = min(int(args.topk), int(accuracy.shape[1]))
    max_child = _parse_max_child(args.max_child or [], max_depth=max_depth, default_width=default_width)

    print(f"[search] max_depth={max_depth} max_child={max_child} num_nodes={args.num_nodes}")

    trees: Dict[str, List[PathT]] = {
        "paper_greedy": build_paper_greedy(max_depth=max_depth, max_child=max_child, num_nodes=args.num_nodes, accuracy=accuracy),
        "best_first_prune": build_best_first(max_depth=max_depth, max_child=max_child, num_nodes=args.num_nodes, accuracy=accuracy),
        "uniform_bfs": build_uniform_bfs(max_depth=max_depth, max_child=max_child, num_nodes=args.num_nodes),
    }

    # Optional comparison against current presets.
    get_medusa_choices_fn = None
    try:
        _, _, get_medusa_choices_fn = _lazy_import_medusa()
    except Exception:
        pass
    for preset in args.compare_presets:
        if get_medusa_choices_fn is None:
            print(f"[warn] Skipping preset '{preset}' (medusa module not importable in this env).")
            continue
        try:
            c = [tuple(x) for x in get_medusa_choices_fn(preset)]
            # Keep only nodes within search bounds so objective is comparable.
            c = [
                path for path in c
                if len(path) <= max_depth and all(path[d] < max_child[d] for d in range(len(path)))
            ]
            trees[f"preset_{preset}"] = c
        except Exception as exc:
            print(f"[warn] Could not load preset '{preset}': {exc}")

    summary: Dict[str, Dict[str, object]] = {}
    for name, tree in trees.items():
        obj = tree_objective(tree, accuracy)
        summary[name] = {
            "num_nodes": int(len(tree)),
            "objective_sum_expectation": obj,
            "proxy_total_accepted_tokens": 1.0 + obj,
            "depth_hist": depth_hist(tree),
            "choices": choices_to_jsonable(tree),
        }

    best_name = sorted(summary.keys(), key=lambda k: -float(summary[k]["objective_sum_expectation"]))[0]
    best_choices = summary[best_name]["choices"]
    print(f"[result] best strategy={best_name} objective={summary[best_name]['objective_sum_expectation']:.6f}")

    with open(out_dir / "tree_results.json", "w") as f:
        json.dump(
            {
                "search": {
                    "max_depth": max_depth,
                    "max_child": max_child,
                    "num_nodes": args.num_nodes,
                },
                "accuracy_shape": list(accuracy.shape),
                "total_per_head": total_per_head.tolist(),
                "strategies": summary,
                "best_strategy": best_name,
            },
            f,
            indent=2,
        )
    print(f"[save] {out_dir / 'tree_results.json'}")

    with open(out_dir / "best_medusa_choices.py", "w") as f:
        f.write("# Auto-generated by scripts/calibrate_medusa_choices.py\n")
        f.write(f"# best_strategy: {best_name}\n")
        f.write("MEDUSA_CHOICES = ")
        json.dump(best_choices, f)
        f.write("\n")
    print(f"[save] {out_dir / 'best_medusa_choices.py'}")

    if not args.skip_plots and plt is None:
        print("[warn] matplotlib not available; skipping plots.")

    if not args.skip_plots and plt is not None:
        items = list(summary.items())
        n = len(items)
        ncols = 2
        nrows = int(math.ceil(n / ncols))
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(8 * ncols, 3.6 * nrows))
        if isinstance(axes, np.ndarray):
            axes = axes.flatten().tolist()
        else:
            axes = [axes]
        for ax, (name, info) in zip(axes, items):
            tree = [tuple(x) for x in info["choices"]]
            obj = float(info["objective_sum_expectation"])
            title = f"{name} | nodes={len(tree)} | obj={obj:.4f}"
            plot_tree(ax, tree, accuracy=accuracy, title=title)
        for ax in axes[len(items):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / "tree_compare.png", dpi=180)
        plt.close(fig)
        print(f"[save] {out_dir / 'tree_compare.png'}")

        names = [k for k, _ in items]
        vals = [float(v["objective_sum_expectation"]) for _, v in items]
        fig, ax = plt.subplots(figsize=(max(8.0, 0.8 * len(names)), 4.6))
        bars = ax.bar(np.arange(len(names)), vals, color="#3a7ca5")
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, rotation=25, ha="right")
        ax.set_ylabel("Objective (sum of path expectations)")
        ax.set_title("Tree Strategy Comparison")
        for rect, v in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2.0, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "objective_compare.png", dpi=180)
        plt.close(fig)
        print(f"[save] {out_dir / 'objective_compare.png'}")


if __name__ == "__main__":
    main()
