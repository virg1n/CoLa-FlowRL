#!/usr/bin/env python3
"""Standalone 1-GPU or Multi-GPU DDP evaluator for base Sigma-3B or any saved LoRA checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cdlm_rl.adaptive_compute import build_adaptive_router
from cdlm_rl.config import load_config
from cdlm_rl.data import load_datasets
from cdlm_rl.dist_utils import cleanup_distributed, init_distributed, is_main
from cdlm_rl.evaluator import evaluate_model
from cdlm_rl.lora import load_lora_checkpoint
from cdlm_rl.sigma_adapter import load_sigma_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Sigma-3B LoRA checkpoint")
    parser.add_argument("--config", type=str, required=True, help="Experiment YAML config")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to LoRA .pt checkpoint (omit for base model)")
    parser.add_argument("--model_path", type=str, default=None, help="Override model path")
    parser.add_argument("--dataset", type=str, default=None, help="Override data.dataset (e.g., gsm8k, mbpp, amc23, aime24, aime25)")
    parser.add_argument("--override", type=str, action="append", default=[], help="Additional dot-path config overrides")
    parser.add_argument("--num_samples", type=int, default=None, help="Number of eval problems (default: full_eval_num_samples)")
    parser.add_argument("--num_rollouts", type=int, default=None, help="Rollouts per problem for avg@K / maj@K / pass@K")
    parser.add_argument("--output_dir", type=str, default=None, help="Optional dir to log eval_metrics.jsonl")
    args = parser.parse_args()

    dist_ctx = init_distributed()
    try:
        overrides = list(args.override)
        if args.model_path:
            overrides.append(f"model.path={args.model_path}")
        if args.dataset:
            overrides.append(f"data.dataset={args.dataset}")
        cfg = load_config(args.config, overrides=overrides)
        if dist_ctx.enabled and torch.cuda.is_available() and str(cfg.model.device).startswith("cuda"):
            cfg.model.device = f"cuda:{dist_ctx.local_rank}"

        adapter = load_sigma_model(cfg.model, cfg.lora)

        router = (
            build_adaptive_router(adapter.config, cfg.adaptive_compute, adapter.device)
            if cfg.adaptive_compute.enabled
            else None
        )

        active_adapter = None
        step = 0
        if args.checkpoint:
            meta = load_lora_checkpoint(args.checkpoint, adapter.model, router=router)
            active_adapter = "policy"
            step = int(meta.get("step", 0))

        _, eval_items = load_datasets(cfg.data)
        num_samples = args.num_samples or cfg.eval.full_eval_num_samples
        out_dir = Path(args.output_dir) if args.output_dir else None

        metrics = evaluate_model(
            adapter=adapter,
            eval_items=eval_items,
            rollout_cfg=cfg.rollout,
            eval_cfg=cfg.eval,
            enable_thinking=cfg.model.enable_thinking,
            add_bos=cfg.model.add_bos,
            format_reward=cfg.loss.format_reward,
            num_samples=num_samples,
            mode="standalone",
            step=step,
            wall_time_sec=0.0,
            output_dir=out_dir,
            active_adapter=active_adapter,
            adaptive_router=router,
            dist_ctx=dist_ctx,
            num_rollouts=args.num_rollouts,
        )
        if is_main(dist_ctx):
            print(f"Evaluation result: {metrics}")
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
