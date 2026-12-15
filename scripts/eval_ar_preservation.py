#!/usr/bin/env python3
"""Measure clean-stream, KV-cache, and AR/readout head preservation for Stream-Gated vs Full LoRA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cdlm_rl.config import DataConfig, LoRAConfig, ModelConfig
from cdlm_rl.data import PromptItem, encode_prompt_ids, load_datasets
from cdlm_rl.lora import load_lora_checkpoint
from cdlm_rl.sigma_adapter import SigmaAdapter, load_sigma_model


def _compute_readout_logits(model: torch.nn.Module, hidden: torch.Tensor) -> Tuple[torch.Tensor, str]:
    if hasattr(model, "ar_head") and model.ar_head is not None:
        head = model.ar_head
        return head(hidden.to(dtype=head.weight.dtype)).float(), "ar_head"
    head = model.diffusion_head
    return head(hidden.to(dtype=head.weight.dtype)).float(), "diffusion_head(clean_stream)"


@torch.no_grad()
def evaluate_ar_preservation(
    adapter: SigmaAdapter,
    items: List[PromptItem],
    checkpoints: List[Tuple[str, Optional[Path], bool]],
    enable_thinking: bool = False,
    add_bos: bool = False,
) -> Dict[str, Any]:
    """Compare clean-stream hidden states, prefix KV cache, and readout logits vs frozen base."""
    device = adapter.device
    was_training = adapter.model.training
    adapter.model.eval()

    encoded_prompts = [
        encode_prompt_ids(it, adapter, enable_thinking=enable_thinking, add_bos=add_bos)
        for it in items
    ]

    # 1. Capture frozen Base clean-stream reference on every prompt.
    base_records: List[Dict[str, Any]] = []
    head_name = "unknown"
    for p_ids in encoded_prompts:
        ids = p_ids.to(device=device, dtype=torch.long).unsqueeze(0)
        n = int(ids.shape[1])
        key_valid = torch.ones(1, n, dtype=torch.bool, device=device)
        pos_ids = torch.arange(n, device=device, dtype=torch.long).unsqueeze(0)
        cache = adapter.new_cache()
        h_base = adapter.encode_clean(
            token_ids=ids,
            start=0,
            position_ids=pos_ids,
            key_valid=key_valid,
            cache=cache,
            require_grad=False,
            active_adapter=None,
        )
        logits_base, head_name = _compute_readout_logits(adapter.model, h_base)
        kv_flat = torch.cat(
            [t.float().cpu() for k, v in zip(cache.keys, cache.values) for t in (k, v) if t is not None],
            dim=0,
        )
        base_records.append(
            {
                "ids": ids,
                "key_valid": key_valid,
                "pos_ids": pos_ids,
                "h_base": h_base.float().cpu(),
                "logits_base": logits_base.cpu(),
                "kv_base": kv_flat,
            }
        )

    rows: List[Dict[str, Any]] = []
    for label, ckpt_path, stream_gated in checkpoints:
        adapter.controller.stream_gated = bool(stream_gated)
        step = 0
        if ckpt_path is not None:
            meta = load_lora_checkpoint(ckpt_path, adapter.model)
            step = int(meta.get("step", 0))
            active = "policy"
        else:
            active = None

        hidden_l2_sum = 0.0
        hidden_max_abs = 0.0
        cos_sum = 0.0
        kv_max_abs = 0.0
        kv_l2_sum = 0.0
        kl_b2p_sum = 0.0
        kl_p2b_sum = 0.0
        agree_hits = 0
        nll_base_sum = 0.0
        nll_pol_sum = 0.0
        n_tokens = 0
        n_nll_tokens = 0

        for rec in base_records:
            ids = rec["ids"]
            cache = adapter.new_cache()
            h_pol = adapter.encode_clean(
                token_ids=ids,
                start=0,
                position_ids=rec["pos_ids"],
                key_valid=rec["key_valid"],
                cache=cache,
                require_grad=False,
                active_adapter=active,
            )
            logits_pol, _ = _compute_readout_logits(adapter.model, h_pol)
            h_pol = h_pol.float()
            kv_pol = torch.cat(
                [t.float() for k, v in zip(cache.keys, cache.values) for t in (k, v) if t is not None],
                dim=0,
            )

            h_base = rec["h_base"].to(device)
            logits_b = rec["logits_base"].to(device)
            kv_b = rec["kv_base"].to(device)

            diff_h = h_pol - h_base
            seq_len = int(ids.shape[1])
            n_tokens += seq_len
            hidden_l2_sum += float(diff_h.pow(2).sum(dim=-1).sqrt().sum().item())
            hidden_max_abs = max(hidden_max_abs, float(diff_h.abs().max().item()))
            cos_sum += float(F.cosine_similarity(h_pol.reshape(-1, h_pol.shape[-1]), h_base.reshape(-1, h_base.shape[-1]), dim=-1).sum().item())

            diff_kv = kv_pol - kv_b
            kv_max_abs = max(kv_max_abs, float(diff_kv.abs().max().item()))
            kv_l2_sum += float(diff_kv.pow(2).mean().sqrt().item())

            lp_b = F.log_softmax(logits_b, dim=-1)
            lp_p = F.log_softmax(logits_pol, dim=-1)
            kl_b2p = F.kl_div(lp_p, lp_b, log_target=True, reduction="none").sum(dim=-1).clamp_min(0.0)
            kl_p2b = F.kl_div(lp_b, lp_p, log_target=True, reduction="none").sum(dim=-1).clamp_min(0.0)
            kl_b2p_sum += float(kl_b2p.sum().item())
            kl_p2b_sum += float(kl_p2b.sum().item())
            agree_hits += int((logits_b.argmax(dim=-1) == logits_pol.argmax(dim=-1)).sum().item())

            if seq_len >= 2:
                tgt = ids[:, 1:].reshape(-1)
                nll_b = F.cross_entropy(logits_b[:, :-1].reshape(-1, logits_b.shape[-1]), tgt, reduction="sum")
                nll_p = F.cross_entropy(logits_pol[:, :-1].reshape(-1, logits_pol.shape[-1]), tgt, reduction="sum")
                nll_base_sum += float(nll_b.item())
                nll_pol_sum += float(nll_p.item())
                n_nll_tokens += int(tgt.numel())

        n_prompts = max(len(base_records), 1)
        ntok = max(n_tokens, 1)
        nnll = max(n_nll_tokens, 1)
        rows.append(
            {
                "label": label,
                "checkpoint": str(ckpt_path) if ckpt_path is not None else None,
                "step": step,
                "stream_gated": bool(stream_gated),
                "readout_head": head_name,
                "num_prompts": len(base_records),
                "num_tokens": n_tokens,
                "clean_hidden_l2_drift": round(hidden_l2_sum / ntok, 8),
                "clean_hidden_max_abs": round(hidden_max_abs, 8),
                "clean_hidden_cos_sim": round(cos_sum / ntok, 8),
                "kv_cache_max_abs_diff": round(kv_max_abs, 8),
                "kv_cache_rmse": round(kv_l2_sum / n_prompts, 8),
                "ar_kl_base_to_pol": round(kl_b2p_sum / ntok, 8),
                "ar_kl_pol_to_base": round(kl_p2b_sum / ntok, 8),
                "ar_top1_agreement": round(agree_hits / ntok, 6),
                "ar_nll_delta": round((nll_pol_sum - nll_base_sum) / nnll, 8),
            }
        )

    if was_training:
        adapter.model.train()
    return {"readout_head": head_name, "num_prompts": len(base_records), "results": rows}


def _format_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Clean-Stream & AR-Head Preservation Report",
        "",
        f"- Readout head evaluated: `{report['readout_head']}`",
        f"- Prompts evaluated: `{report['num_prompts']}`",
        "",
        "| Checkpoint | Step | Stream-Gated | KV Max Diff | Hidden L2 Drift | KL(Base‖Pol) | Top-1 Agreement | ΔNLL |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["results"]:
        lines.append(
            f"| `{r['label']}` | {r['step']} | {'Yes' if r['stream_gated'] else 'No'} | "
            f"{r['kv_cache_max_abs_diff']:.6f} | {r['clean_hidden_l2_drift']:.6f} | "
            f"{r['ar_kl_base_to_pol']:.6f} | {100.0 * r['ar_top1_agreement']:.2f}% | "
            f"{r['ar_nll_delta']:+.6f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _parse_ckpt_specs(specs: List[str]) -> List[Tuple[str, Optional[Path], bool]]:
    out: List[Tuple[str, Optional[Path], bool]] = [("base_frozen", None, True)]
    for spec in specs:
        # Format: label=path[:true|false]
        if "=" not in spec:
            raise ValueError(f"Invalid --checkpoint spec '{spec}'; expected label=path[:true|false]")
        label, rest = spec.split("=", 1)
        if ":" in rest and rest.rsplit(":", 1)[1].lower() in ("true", "false"):
            path_str, sg_str = rest.rsplit(":", 1)
            sg = sg_str.lower() == "true"
        else:
            path_str, sg = rest, True
        p = Path(path_str)
        if not p.is_file():
            print(f"[ar_preservation] Skipping missing checkpoint {label}: {p}")
            continue
        out.append((label, p, sg))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure AR/clean-stream preservation of Sigma LoRA checkpoints")
    parser.add_argument("--model_path", type=str, default="nvidia/Nemotron-Labs-Sigma-3B-instruct")
    parser.add_argument("--dataset", type=str, default="math_l45")
    parser.add_argument("--num_samples", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default="runs/ar_preservation")
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="Spec label=path[:true|false]; if omitted uses v8_stream_gated, v4_stream_gated, v4_full_lora",
    )
    args = parser.parse_args()

    default_specs = [
        "v8_stream_gated=runs/v8_hero_instruct/best_adapter.pt:true",
        "v4_stream_gated=runs/v4_exp0_seq_awr_adakl_ema/best_adapter.pt:true",
        "v4_full_lora=runs/v4_exp2_full_lora_awr_kl/best_adapter.pt:false",
    ]
    specs = args.checkpoint if args.checkpoint else default_specs
    checkpoints = _parse_ckpt_specs(specs)

    model_cfg = ModelConfig(path=args.model_path, dtype="bfloat16", device="cuda")
    lora_cfg = LoRAConfig(r=16, alpha=32.0, stream_gated=True)
    adapter = load_sigma_model(model_cfg, lora_cfg)

    _, eval_items = load_datasets(DataConfig(dataset=args.dataset, cache_dir="data", seed=42))
    subset = eval_items[: min(len(eval_items), int(args.num_samples))]

    report = evaluate_ar_preservation(adapter=adapter, items=subset, checkpoints=checkpoints)
    md = _format_markdown(report)
    print(md)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
