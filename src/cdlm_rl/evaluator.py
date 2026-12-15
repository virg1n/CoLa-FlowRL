"""Periodic deterministic evaluator for Nemotron-Labs-Sigma RL checkpoints (with DDP & avg@K/maj@K)."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import zlib

import torch

from .adaptive_compute import AdaptiveBlockComputePolicy
from .config import EvalConfig, RolloutConfig
from .data import PromptItem, encode_prompt_ids, make_verifier_fn
from .dist_utils import DistContext, all_gather_objects, is_main
from .lora import AdapterName
from .rollout import rollout_from_cache
from .sigma_adapter import SigmaAdapter


def _left_pad_batch(
    prompt_tensors: List[torch.Tensor],
    pad_id: int,
    device: torch.device,
    pos_offsets: Optional[List[int]] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b = len(prompt_tensors)
    max_len = max(int(t.numel()) for t in prompt_tensors)
    input_ids = torch.full((b, max_len), pad_id, dtype=torch.long, device=device)
    key_valid = torch.zeros((b, max_len), dtype=torch.bool, device=device)
    for idx, t in enumerate(prompt_tensors):
        n = int(t.numel())
        input_ids[idx, max_len - n :] = t.to(device=device, dtype=torch.long)
        key_valid[idx, max_len - n :] = True
    rel_pos = (key_valid.long().cumsum(dim=1) - 1).clamp_min(0)
    if pos_offsets:
        off_t = torch.tensor(pos_offsets, dtype=torch.long, device=device).view(b, 1)
        position_ids = rel_pos + off_t
        prompt_lengths = key_valid.long().sum(dim=1) + off_t.squeeze(1)
    else:
        position_ids = rel_pos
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
    dist_ctx: Optional[DistContext] = None,
    num_rollouts: Optional[int] = None,
) -> Dict[str, Any]:
    """Run deterministic batched evaluation across 1 or N GPUs, supporting avg@K/maj@K/pass@K."""
    t_start = time.time()
    n = len(eval_items) if num_samples is None else min(len(eval_items), int(num_samples))
    k_rollouts = max(1, int(num_rollouts if num_rollouts is not None else eval_cfg.num_rollouts))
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

    jobs: List[Tuple[int, PromptItem, int]] = [
        (p_idx * k_rollouts + k, item, k)
        for p_idx, item in enumerate(subset)
        for k in range(k_rollouts)
    ]
    if dist_ctx is not None and dist_ctx.enabled and dist_ctx.world_size > 1:
        my_jobs = jobs[dist_ctx.rank :: dist_ctx.world_size]
    else:
        my_jobs = jobs

    local_records: List[Dict[str, Any]] = []
    router_steps_local: List[int] = []
    router_esc_local: List[bool] = []
    max_logged = int(eval_cfg.num_logged_samples)

    for batch_idx, start_idx in enumerate(range(0, len(my_jobs), batch_size)):
        batch = my_jobs[start_idx : start_idx + batch_size]
        batch_items = [j[1] for j in batch]
        prompt_tensors = [
            encode_prompt_ids(item, adapter, enable_thinking=enable_thinking, add_bos=add_bos)
            for item in batch_items
        ]
        batch_seeds = [
            _eval_row_seed(
                item.prompt_id if k == 0 else f"{item.prompt_id}#k{k}",
                eval_cfg.eval_seed,
            )
            for _, item, k in batch
        ]
        pos_offsets = (
            [adapter.prompt_pos_offset(int(t.numel())) for t in prompt_tensors]
            if getattr(adapter, "model_family", "sigma") == "flung"
            else None
        )
        input_ids, key_valid, position_ids, prompt_lengths = _left_pad_batch(
            prompt_tensors, adapter.pad_token_id, device, pos_offsets=pos_offsets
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
        rank_off = dist_ctx.rank * 10007 if (dist_ctx is not None and dist_ctx.enabled) else 0
        gen.manual_seed(int(eval_cfg.eval_seed) + batch_idx + rank_off)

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

        for (job_idx, item, k), traj in zip(batch, trajs):
            for blk in traj.blocks:
                if blk.router_decision is not None:
                    router_steps_local.append(int(blk.router_decision.steps_used))
                    router_esc_local.append(bool(blk.router_decision.escalated))
            text = adapter.tokenizer.decode(traj.gen_ids.tolist(), skip_special_tokens=True)
            verifier = make_verifier_fn(item, format_reward=format_reward)
            reward, parsed, is_correct, has_format = verifier(text, item.ground_truth)
            sample_preview = None
            if job_idx < max_logged * k_rollouts:
                sample_preview = {
                    "prompt_id": item.prompt_id,
                    "rollout_idx": k,
                    "ground_truth": item.ground_truth,
                    "parsed_answer": parsed,
                    "is_correct": is_correct,
                    "has_format": has_format,
                    "gen_tokens": traj.num_gen_tokens,
                    "response_preview": text[:600],
                }
            local_records.append(
                {
                    "job_idx": job_idx,
                    "prompt_id": item.prompt_id,
                    "k": k,
                    "is_correct": bool(is_correct),
                    "has_format": bool(has_format),
                    "reward": float(reward),
                    "parsed": parsed,
                    "gen_tokens": int(traj.num_gen_tokens),
                    "total_nfe": int(traj.total_nfe),
                    "sample": sample_preview,
                }
            )

    if was_training:
        adapter.model.train()

    if dist_ctx is not None and dist_ctx.enabled and dist_ctx.world_size > 1:
        gathered_records = all_gather_objects(local_records, dist_ctx)
        all_records = [rec for sub in gathered_records for rec in sub]
        gathered_rsteps = all_gather_objects(router_steps_local, dist_ctx)
        router_steps = [s for sub in gathered_rsteps for s in sub]
        gathered_resc = all_gather_objects(router_esc_local, dist_ctx)
        router_esc = [e for sub in gathered_resc for e in sub]
    else:
        all_records = local_records
        router_steps = router_steps_local
        router_esc = router_esc_local

    all_records.sort(key=lambda r: r["job_idx"])
    total_evals = max(len(all_records), 1)
    correct_count = sum(int(r["is_correct"]) for r in all_records)
    format_count = sum(int(r["has_format"]) for r in all_records)
    reward_sum = sum(float(r["reward"]) for r in all_records)
    gen_tokens_sum = sum(int(r["gen_tokens"]) for r in all_records)
    nfe_sum = sum(int(r["total_nfe"]) for r in all_records)

    by_prompt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in all_records:
        by_prompt[r["prompt_id"]].append(r)

    cur_per_id: Dict[str, bool] = {}
    for pid, recs in by_prompt.items():
        if k_rollouts == 1:
            cur_per_id[pid] = bool(recs[0]["is_correct"])
        else:
            cur_per_id[pid] = any(bool(r["is_correct"]) for r in recs)

    eval_duration = time.time() - t_start
    if out_per_id is not None:
        out_per_id.update(cur_per_id)

    metrics: Dict[str, Any] = {
        "step": int(step),
        "mode": mode,
        "wall_time_sec": round(float(wall_time_sec), 2),
        "wall_time_hours": round(float(wall_time_sec) / 3600.0, 4),
        "num_samples": n,
        "pass_at_1": round(correct_count / total_evals, 6),
        "mean_reward": round(reward_sum / total_evals, 6),
        "format_rate": round(format_count / total_evals, 6),
        "avg_gen_tokens": round(gen_tokens_sum / total_evals, 2),
        "avg_nfe": round(nfe_sum / total_evals, 2),
        "eval_duration_sec": round(eval_duration, 2),
    }

    if k_rollouts > 1:
        pass_k_hits = sum(1 for recs in by_prompt.values() if any(r["is_correct"] for r in recs))
        maj_hits = 0
        for recs in by_prompt.values():
            parsed_votes = [str(r["parsed"]) for r in recs if r["parsed"] is not None]
            if parsed_votes:
                winner = Counter(parsed_votes).most_common(1)[0][0]
                winner_rec = next(r for r in recs if str(r["parsed"]) == winner)
                if winner_rec["is_correct"]:
                    maj_hits += 1
        metrics["num_rollouts"] = k_rollouts
        metrics["avg_at_k"] = round(correct_count / total_evals, 6)
        metrics["pass_at_k"] = round(pass_k_hits / max(len(by_prompt), 1), 6)
        metrics["maj_at_k"] = round(maj_hits / max(len(by_prompt), 1), 6)

    if router_steps:
        metrics["avg_block_steps"] = round(sum(router_steps) / len(router_steps), 3)
        metrics["escalate_rate"] = round(sum(int(e) for e in router_esc) / len(router_esc), 4)
        if adaptive_router is not None and adaptive_router.mode == "adastep":
            for s_choice in adaptive_router.step_choices:
                frac = sum(1 for s in router_steps if s == s_choice) / len(router_steps)
                metrics[f"frac_s{s_choice}"] = round(frac, 4)

    if k_rollouts == 1 and baseline_per_id:
        shared = [pid for pid in cur_per_id if pid in baseline_per_id]
        if shared:
            wins = sum(1 for pid in shared if cur_per_id[pid] and not baseline_per_id[pid])
            losses = sum(1 for pid in shared if not cur_per_id[pid] and baseline_per_id[pid])
            metrics["wins_vs_step0"] = wins
            metrics["losses_vs_step0"] = losses
            metrics["delta_vs_step0"] = round((wins - losses) / len(shared), 6)

    if output_dir is not None and is_main(dist_ctx):
        logged_samples = [
            r["sample"] for r in all_records if r.get("sample") is not None
        ][:max_logged]
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "eval_metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        sample_file = output_dir / f"eval_samples_step_{step:06d}.jsonl"
        with sample_file.open("w", encoding="utf-8") as f:
            for row in logged_samples:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        _prune_old_sample_files(output_dir, int(eval_cfg.max_saved_sample_files))

    return metrics
