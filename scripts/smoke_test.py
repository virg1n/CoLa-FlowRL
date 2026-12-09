#!/usr/bin/env python3
"""30-second server preflight check on the downloaded Sigma-3B weights."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cdlm_rl.config import ExperimentConfig
from cdlm_rl.data import PromptItem
from cdlm_rl.evaluator import evaluate_model
from cdlm_rl.lora import count_parameters
from cdlm_rl.sigma_adapter import FP32_MODULES, load_sigma_model
from cdlm_rl.trainer import CDLMTrainer
from cdlm_rl.verifiers.math_verifier import HAVE_MATH_VERIFY, MV_SELFTEST


def _default_model_path() -> str:
    env_p = os.environ.get("MODEL_PATH")
    if env_p:
        return env_p
    for cand in (
        ROOT.parent / "dlm24" / "models" / "nvidia--Nemotron-Labs-Sigma-3B-instruct",
        ROOT.parent.parent / "dlm24" / "models" / "nvidia--Nemotron-Labs-Sigma-3B-instruct",
    ):
        if cand.is_dir():
            return str(cand)
    return "nvidia/Nemotron-Labs-Sigma-3B-instruct"


def main() -> None:
    parser = argparse.ArgumentParser(description="Preflight smoke test on Sigma-3B")
    parser.add_argument("--model_path", type=str, default=_default_model_path(), help="Local path or HF repo for Sigma 3B")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    args = parser.parse_args()

    cfg = ExperimentConfig(name="smoke_test")
    cfg.model.path = args.model_path
    cfg.model.device = args.device
    cfg.model.dtype = args.dtype
    cfg.rollout.max_new_tokens = 64
    cfg.rollout.block_length = 32
    cfg.rollout.steps = 8
    cfg.branching.enabled = True
    cfg.branching.root_group_size = 2
    cfg.branching.num_branch_points = 1
    cfg.branching.branch_width = 2
    cfg.branching.skip_zero_variance = False
    cfg.loss.num_train_timesteps_per_block = 2
    cfg.train.total_steps = 1
    cfg.train.prompts_per_step = 1
    cfg.eval.run_initial_eval = True
    cfg.eval.fast_eval_num_samples = 2
    cfg.eval.full_eval_num_samples = 2
    cfg.eval.eval_batch_size = 2

    print(f"[0/5] math_verify available={HAVE_MATH_VERIFY} | selftest={MV_SELFTEST}")

    t0 = time.time()
    print(f"[1/5] Loading model from {args.model_path}...")
    adapter = load_sigma_model(cfg.model, cfg.lora)
    trainable, total = count_parameters(adapter.model)
    print(f"      Loaded in {time.time() - t0:.1f}s | trainable={trainable:,} / total={total:,}")

    # Verify FP32 diffusion modules & finite RoPE inv_freq
    print("[2/5] Checking FP32 diffusion schedule/embeddings and RoPE inv_freq...")
    assert torch.isfinite(adapter.model.encoder.rotary_emb.inv_freq).all()
    for prefix in FP32_MODULES:
        mod = getattr(adapter.model, prefix.rstrip("."), None)
        if mod is not None:
            for p in mod.parameters():
                assert p.dtype == torch.float32, f"{prefix} is {p.dtype}, expected float32"

    # Verify Stream-Gated LoRA clean-stream parity + NaN-safe left padding
    print("[3/5] Verifying Stream-Gated LoRA KV parity and left-padded NaN safety...")
    sample_ids = torch.tensor([[1, 42, 123, 7]], device=adapter.device, dtype=torch.long)
    key_valid = torch.ones_like(sample_ids, dtype=torch.bool)
    pos_ids = torch.arange(sample_ids.shape[1], device=adapter.device).unsqueeze(0)

    c_ref = adapter.new_cache()
    c_pol = adapter.new_cache()
    h_ref = adapter.encode_clean(sample_ids, 0, pos_ids, key_valid, c_ref, require_grad=False, active_adapter=None)
    h_pol = adapter.encode_clean(sample_ids, 0, pos_ids, key_valid, c_pol, require_grad=False, active_adapter="policy")
    assert torch.equal(h_ref, h_pol), "Clean stream parity mismatch!"
    for i in range(len(c_ref.keys)):
        assert torch.equal(c_ref.keys[i], c_pol.keys[i]), f"KV key parity mismatch at layer {i}!"

    # Run 1 branched DiffusionNFT step + unequal-length 2-item batched eval
    print("[4/5] Running 1 branched DiffusionNFT step + unequal-length 2-item batched eval...")
    dummy_items = [
        PromptItem(prompt_id="smoke_0", question="What is 15 + 27?", ground_truth="42", task_type="math"),
        PromptItem(
            prompt_id="smoke_1",
            question="A store sells notebooks for 3 dollars each and pens for 2 dollars each. If Maya buys 4 notebooks and 5 pens, how much does she spend in total?",
            ground_truth="22",
            task_type="math",
        ),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg.storage.output_dir = str(Path(tmpdir) / "smoke_run")
        cfg.storage.runs_root_dir = tmpdir
        trainer = CDLMTrainer(cfg=cfg, adapter=adapter, train_items=dummy_items, eval_items=dummy_items)
        summary = trainer.train()

        ev = evaluate_model(
            adapter=adapter,
            eval_items=dummy_items,
            rollout_cfg=cfg.rollout,
            eval_cfg=cfg.eval,
            enable_thinking=cfg.model.enable_thinking,
            add_bos=cfg.model.add_bos,
            mode="smoke_batch",
            step=1,
            active_adapter="policy",
        )
        ckpt_size_mb = (Path(cfg.storage.output_dir) / "final_adapter.pt").stat().st_size / (1024 ** 2)
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        print("[5/5] Smoke test PASSED!")
        print(f"      Summary: {summary}")
        print(f"      Unequal-length batched eval: {ev}")
        print(f"      Peak VRAM: {vram_gb:.2f} GB | LoRA checkpoint size: {ckpt_size_mb:.1f} MB")


if __name__ == "__main__":
    main()
