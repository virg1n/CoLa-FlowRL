#!/usr/bin/env python3
"""Single-GPU or Multi-GPU DDP RL training entrypoint for Block-Level Continuous Diffusion RL on Sigma."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cdlm_rl.config import load_config
from cdlm_rl.dist_utils import cleanup_distributed, init_distributed, is_main
from cdlm_rl.sigma_adapter import load_sigma_model
from cdlm_rl.trainer import CDLMTrainer


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Block-Level Continuous Diffusion RL on Sigma")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config")
    parser.add_argument("--model_path", type=str, default=None, help="Override local path or HF repo for Sigma 3B")
    parser.add_argument("--output_dir", type=str, default=None, help="Override storage.output_dir")
    parser.add_argument("--resume", type=str, default=None, help="Optional LoRA checkpoint .pt to resume from")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dotted config overrides, e.g. --override train.lr=3e-5",
    )
    args = parser.parse_args()

    dist_ctx = init_distributed()
    try:
        overrides = list(args.override)
        if args.model_path is not None:
            overrides.append(f"model.path={args.model_path}")
        if args.output_dir is not None:
            overrides.append(f"storage.output_dir={args.output_dir}")

        cfg = load_config(args.config, overrides=overrides)
        if dist_ctx.enabled and torch.cuda.is_available() and str(cfg.model.device).startswith("cuda"):
            cfg.model.device = f"cuda:{dist_ctx.local_rank}"

        set_global_seed(int(cfg.train.seed) + int(dist_ctx.rank) * 1009)

        if is_main(dist_ctx):
            print(
                f"Loading model from: {cfg.model.path} "
                f"(device={cfg.model.device}, dtype={cfg.model.dtype}, world={dist_ctx.world_size})"
            )
        adapter = load_sigma_model(cfg.model, cfg.lora)
        trainer = CDLMTrainer(cfg=cfg, adapter=adapter, dist_ctx=dist_ctx)
        if args.resume:
            if is_main(dist_ctx):
                print(f"Resuming from checkpoint: {args.resume}")
            trainer.resume(Path(args.resume))

        summary = trainer.train()
        if is_main(dist_ctx):
            print(f"Training complete: {summary}")
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
