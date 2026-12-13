"""Periodic deterministic evaluator for Nemotron-Labs-Sigma RL checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import zlib

import torch

from .adaptive_compute import AdaptiveBlockComputePolicy
from .config import EvalConfig, RolloutConfig
from .data import PromptItem, encode_prompt_ids, make_verifier_fn
from .lora import AdapterName
from .rollout import rollout_from_cache
from .sigma_adapter import SigmaAdapter


def _left_pad_batch(
    prompt_tensors: List[torch.Tensor],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b = len(prompt_tensors)
    max_len = max(int(t.numel()) for t in prompt_tensors)
    input_ids = torch.full((b, max_len), pad_id, dtype=torch.long, device=device)
    key_valid = torch.zeros((b, max_len), dtype=torch.bool, device=device)
    for idx, t in enumerate(prompt_tensors):
        n = int(t.numel())
        input_ids[idx, max_len - n :] = t.to(device=device, dtype=torch.long)
        key_valid[idx, max_len - n :] = True
    position_ids = (key_valid.long().cumsum(dim=1) - 1).clamp_min(0)
    prompt_lengths = key_valid.long().sum(dim=1)
    return input_ids, key_valid, position_ids, prompt_lengths


def _prune_old_sample_files(output_dir: Path, max_keep: int) -> None:
    files = sorted(output_dir.glob("eval_samples_step_*.jsonl"))
    if max_keep <= 0:
        for f in files:
            f.unlink(missing_ok=True)
        return
    while len(files) > max_keep:
        oldest = files.pop(0)
        oldest.unlink(missing_ok=True)


def _eval_row_seed(prompt_id: str, eval_seed: int) -> int:
    return (zlib.crc32(f"{prompt_id}#{eval_seed}".encode("utf-8")) + 1000003 * int(eval_seed)) % (2 ** 31)


@torch.no_grad()
def evaluate_model(
    adapter: SigmaAdapter,
    eval_items: List[PromptItem],
    rollout_cfg: RolloutConfig,
    eval_cfg: EvalConfig,
    enable_thinking: bool = False,
    add_bos: bool = False,
    format_reward: float = 0.05,
    num_samples: Optional[int] = None,
    mode: str = "fast",
    step: int = 0,
    wall_time_sec: float = 0.0,
    output_dir: Optional[Path] = None,
    active_adapter: AdapterName = "policy",
    baseline_per_id: Optional[Dict[str, bool]] = None,
    out_per_id: Optional[Dict[str, bool]] = None,
    adaptive_router: Optional[AdaptiveBlockComputePolicy] = None,
) -> Dict[str, Any]:
    """Run deterministic batched evaluation and optionally append metrics/samples to disk."""
    t_start = time.time()
    n = len(eval_items) if num_samples is None else min(len(eval_items), int(num_samples))
    subset = eval_items[:n]
    if n == 0:
        return {
            "step": step,
            "mode": mode,
            "wall_time_sec": wall_time_sec,
            "wall_time_hours": wall_time_sec / 3600.0,
            "num_samples": 0,
            "pass_at_1": 0.0,
            "mean_reward": 0.0,
            "format_rate": 0.0,
            "avg_gen_tokens": 0.0,
            "avg_nfe": 0.0,
            "eval_duration_sec": 0.0,
        }

    was_training = adapter.model.training
    adapter.model.eval()
    device = adapter.device
    batch_size = max(1, int(eval_cfg.eval_batch_size))

    correct_count = 0
    format_count = 0
    reward_sum = 0.0
    gen_tokens_sum = 0
    nfe_sum = 0
    router_steps: List[int] = []
    router_esc: List[bool] = []
    logged_samples: List[Dict[str, Any]] = []
    cur_per_id: Dict[str, bool] = {}

    for batch_idx, start_idx in enumerate(range(0, n, batch_size)):
        batch_items = subset[start_idx : start_idx + batch_size]
        prompt_tensors = [
            encode_prompt_ids(item, adapter, enable_thinking=enable_thinking, add_bos=add_bos)
            for item in batch_items
        ]
        batch_seeds = [_eval_row_seed(item.prompt_id, eval_cfg.eval_seed) for item in batch_items]
        input_ids, key_valid, position_ids, prompt_lengths = _left_pad_batch(
            prompt_tensors, adapter.pad_token_id, device
        )
        cache = adapter.new_cache()
        adapter.encode_clean(
            token_ids=input_ids,
            start=0,
            position_ids=position_ids,
            key_valid=key_valid,
            cache=cache,
            require_grad=False,
            active_adapter=active_adapter,
        )
        gen = torch.Generator(device=device)
        gen.manual_seed(int(eval_cfg.eval_seed) + batch_idx)

        trajs, _, _ = rollout_from_cache(
            adapter=adapter,
            prompt_ids_list=prompt_tensors,
            initial_cache=cache,
            initial_key_valid=key_valid,
            prompt_lengths=prompt_lengths,
            rollout_cfg=rollout_cfg,
            start_gen_offset=0,
            active_adapter=active_adapter or "policy",
            generator=gen,
            row_seeds=batch_seeds,
            critic=None,
            for_eval=True,
            cache_step_records=False,
            adaptive_router=adaptive_router,
        )

        for item, traj in zip(batch_items, trajs):
            for blk in traj.blocks:
                if blk.router_decision is not None:
                    router_steps.append(int(blk.router_decision.steps_used))
                    router_esc.append(bool(blk.router_decision.escalated))
            text = adapter.tokenizer.decode(traj.gen_ids.tolist(), skip_special_tokens=True)
            verifier = make_verifier_fn(item, format_reward=format_reward)
            reward, parsed, is_correct, has_format = verifier(text, item.ground_truth)
            cur_per_id[item.prompt_id] = bool(is_correct)
            correct_count += int(is_correct)
            format_count += int(has_format)
            reward_sum += float(reward)
            gen_tokens_sum += traj.num_gen_tokens
            nfe_sum += traj.total_nfe

            if len(logged_samples) < int(eval_cfg.num_logged_samples):
                logged_samples.append(
                    {
                        "prompt_id": item.prompt_id,
                        "ground_truth": item.ground_truth,
                        "parsed_answer": parsed,
                        "is_correct": is_correct,
                        "has_format": has_format,
                        "gen_tokens": traj.num_gen_tokens,
                        "response_preview": text[:600],
                    }
                )

    if was_training:
        adapter.model.train()

    eval_duration = time.time() - t_start
    if out_per_id is not None:
        out_per_id.update(cur_per_id)

    metrics: Dict[str, Any] = {
        "step": int(step),
        "mode": mode,
        "wall_time_sec": round(float(wall_time_sec), 2),
        "wall_time_hours": round(float(wall_time_sec) / 3600.0, 4),
        "num_samples": n,
        "pass_at_1": round(correct_count / n, 6),
        "mean_reward": round(reward_sum / n, 6),
        "format_rate": round(format_count / n, 6),
        "avg_gen_tokens": round(gen_tokens_sum / n, 2),
        "avg_nfe": round(nfe_sum / n, 2),
        "eval_duration_sec": round(eval_duration, 2),
    }
    if router_steps:
        metrics["avg_block_steps"] = round(sum(router_steps) / len(router_steps), 3)
        metrics["escalate_rate"] = round(sum(int(e) for e in router_esc) / len(router_esc), 4)
        if adaptive_router is not None and adaptive_router.mode == "adastep":
            for s_choice in adaptive_router.step_choices:
                frac = sum(1 for s in router_steps if s == s_choice) / len(router_steps)
                metrics[f"frac_s{s_choice}"] = round(frac, 4)
    if baseline_per_id:
        shared = [pid for pid in cur_per_id if pid in baseline_per_id]
        if shared:
            wins = sum(1 for pid in shared if cur_per_id[pid] and not baseline_per_id[pid])
            losses = sum(1 for pid in shared if not cur_per_id[pid] and baseline_per_id[pid])
            metrics["wins_vs_step0"] = wins
            metrics["losses_vs_step0"] = losses
            metrics["delta_vs_step0"] = round((wins - losses) / len(shared), 6)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "eval_metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        sample_file = output_dir / f"eval_samples_step_{step:06d}.jsonl"
        with sample_file.open("w", encoding="utf-8") as f:
            for row in logged_samples:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        _prune_old_sample_files(output_dir, int(eval_cfg.max_saved_sample_files))

    return metrics
