"""Main RL training loop for Block-Level Continuous Diffusion RL on Sigma."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .adaptive_compute import (
    AdaptiveBlockComputePolicy,
    build_adaptive_router,
    compute_router_grpo_loss,
)
from .config import ExperimentConfig
from .critic import ContextualBlockCritic
from .data import PromptItem, encode_prompt_ids, load_datasets, make_verifier_fn
from .dist_utils import (
    DistContext,
    all_reduce_sum_grads,
    all_reduce_sum_scalar,
    all_reduce_sum_vector,
    barrier,
    broadcast_int_flags,
    broadcast_model_state,
    is_main,
)
from .evaluator import evaluate_model
from .lora import (
    count_parameters,
    load_lora_checkpoint,
    lora_parameters,
    save_lora_checkpoint,
    sync_ema_adapter,
    sync_old_adapter,
)
from .losses import (
    compute_awr_loss,
    compute_categorical_kl,
    compute_ce_awr_loss,
    compute_ce_grpo_loss,
    compute_diffusion_dpo_rft_loss,
    compute_diffusion_nft_loss,
    compute_dual_space_per_row,
    compute_l2_anchor,
    compute_masked_ce_per_row,
    compute_rft_loss,
    compute_time_weight,
)
from .rollout import (
    DenoiseStepRecord,
    RolloutBatchStats,
    TrainingBlockSample,
    generate_branched_group,
    generate_sequence_group,
)
from .sigma_adapter import SigmaAdapter, SigmaKVCache


def _directory_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def enforce_disk_budget(
    runs_root: Path,
    max_total_gb: float,
) -> int:
    """Prune oldest rolling `ckpt_step_*.pt` files across runs if total size exceeds budget."""
    limit_bytes = int(max_total_gb * (1024 ** 3))
    cur_bytes = _directory_size_bytes(runs_root)
    if cur_bytes <= limit_bytes:
        return 0

    candidates = sorted(
        runs_root.rglob("ckpt_step_*.pt"),
        key=lambda p: p.stat().st_mtime,
    )
    removed = 0
    for ckpt in candidates:
        if cur_bytes <= limit_bytes:
            break
        size = ckpt.stat().st_size
        ckpt.unlink(missing_ok=True)
        cur_bytes -= size
        removed += 1
    return removed


def _prune_run_checkpoints(output_dir: Path, max_keep: int) -> None:
    ckpts = sorted(output_dir.glob("ckpt_step_*.pt"))
    while len(ckpts) > max_keep:
        oldest = ckpts.pop(0)
        oldest.unlink(missing_ok=True)


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    mode: str,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if mode == "constant":
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _sample_block_timesteps(
    sample: TrainingBlockSample,
    adapter: SigmaAdapter,
    cfg: ExperimentConfig,
    embedding_matrix: torch.Tensor,
    gamma_grid: torch.Tensor,
    rng: random.Random,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Select M timesteps (z_m [M, L, D], gamma_m [M], selfcond_m [M, L, D], t_ref_m [M]|None)."""
    device = adapter.device
    block_len = int(sample.block_token_ids.numel())
    ed = int(adapter.config.embed_dim)
    m_total = max(1, int(cfg.loss.num_train_timesteps_per_block))
    mode = cfg.loss.timestep_mode

    records = sample.step_records
    late_prob = float(cfg.loss.late_timestep_prob)
    is_flung = getattr(adapter, "model_family", "sigma") == "flung"
    active_t_min = float(getattr(cfg.loss, "flung_active_t_min", 0.0)) if is_flung else 0.0
    active_t_max = float(getattr(cfg.loss, "flung_active_t_max", 1.0)) if is_flung else 1.0
    has_band = is_flung and (active_t_min > 0.0 or active_t_max < 1.0)
    traj_recs: List[DenoiseStepRecord] = []
    if mode in ("trajectory", "hybrid") and records:
        cand_records = (
            [r for r in records if active_t_min <= float(r.gamma) <= active_t_max] or records
            if has_band
            else records
        )
        n_traj = m_total if mode == "trajectory" else max(1, m_total // 2)
        n_traj = min(n_traj, len(cand_records))
        split = max(1, len(cand_records) // 4)
        early_idxs = list(range(0, split))
        late_idxs = list(range(split, len(cand_records))) or early_idxs
        chosen: List[int] = []
        used: set[int] = set()
        for _ in range(n_traj):
            pool = late_idxs if (rng.random() < late_prob) else early_idxs
            avail = [idx for idx in pool if idx not in used] or [
                idx for idx in range(len(cand_records)) if idx not in used
            ]
            pick = rng.choice(avail)
            used.add(pick)
            chosen.append(pick)
        traj_recs = [cand_records[idx] for idx in chosen]

    n_fwd = m_total - len(traj_recs)
    z_list: List[torch.Tensor] = []
    g_list: List[float] = []
    t_ref_list: List[float] = []
    sc_list: List[torch.Tensor] = []

    for rec in traj_recs:
        z_list.append(rec.z.to(device=device, dtype=torch.float32))
        g_list.append(float(rec.gamma))
        if is_flung:
            if rec.t_ref is not None:
                t_ref_list.append(float(rec.t_ref))
            else:
                steps_c = int(adapter.native_nfe or cfg.rollout.steps)
                t_ref_list.append(
                    float(adapter.next_noise_param(torch.tensor(float(rec.gamma)), steps_c).item())
                )
        if rec.x_selfcond is not None:
            sc_list.append(rec.x_selfcond.to(device=device, dtype=torch.float32))
        else:
            sc_list.append(torch.zeros(block_len, ed, device=device, dtype=torch.float32))

    if n_fwd > 0:
        x_0 = adapter.clean_target_embeddings(sample.block_token_ids)
        if is_flung:
            n_grid = max(1, int(gamma_grid.numel()) - 1)
            split = max(1, n_grid // 4)
            active_idxs = (
                (
                    [
                        i
                        for i in range(n_grid)
                        if active_t_min <= float(gamma_grid[i].item()) <= active_t_max
                    ]
                    or list(range(n_grid))
                )
                if has_band
                else []
            )
            for _ in range(n_fwd):
                if active_idxs:
                    idx = rng.choice(active_idxs)
                elif n_grid > 2 and rng.random() < late_prob:
                    idx = rng.randrange(split, n_grid)
                elif n_grid > 2:
                    idx = rng.randrange(0, split)
                else:
                    idx = rng.randrange(0, n_grid)
                t_raw = float(gamma_grid[idx].item())
                t_next = float(gamma_grid[min(idx + 1, n_grid)].item())
                s_val, t_ref_val = adapter.sde_backtrack_pair(t_raw, t_next)
                s_t = torch.tensor(s_val, device=device, dtype=torch.float64)
                eps = torch.randn(block_len, ed, device=device, dtype=torch.float64)
                z_t = adapter.sample_noisy_state(x_0, s_t, eps)
                z_list.append(z_t)
                g_list.append(s_val)
                t_ref_list.append(t_ref_val)
                sc_list.append(torch.zeros(block_len, ed, device=device, dtype=torch.float32))
        else:
            g_min = float(gamma_grid.min().item())
            g_max = float(gamma_grid.max().item())
            # gamma runs from noisy g_max down to clean g_min; focus late_prob mass on mid-to-late [g_min, g_split].
            g_split = g_max - 0.25 * (g_max - g_min)
            for _ in range(n_fwd):
                if rng.random() < late_prob:
                    g_val = rng.uniform(g_min, g_split)
                else:
                    g_val = rng.uniform(g_split, g_max)
                g_t = torch.tensor(g_val, device=device, dtype=torch.float64)
                eps = torch.randn(block_len, ed, device=device, dtype=torch.float64)
                z_t = adapter.sample_noisy_state(x_0, g_t, eps)
                z_list.append(z_t)
                g_list.append(g_val)
                # Zero self-conditioning works identically to None because replaid_selfcond_linear has bias=False.
                sc_list.append(torch.zeros(block_len, ed, device=device, dtype=torch.float32))

    t_ref_tensor = (
        torch.tensor(t_ref_list, device=device, dtype=torch.float64)
        if is_flung and len(t_ref_list) == len(g_list)
        else None
    )
    return (
        torch.stack(z_list, dim=0),
        torch.tensor(g_list, device=device, dtype=torch.float64),
        torch.stack(sc_list, dim=0),
        t_ref_tensor,
    )


def _compute_block_loss(
    sample: TrainingBlockSample,
    adapter: SigmaAdapter,
    cfg: ExperimentConfig,
    prefix_cache: SigmaKVCache,
    prefix_key_valid: torch.Tensor,
    embedding_matrix: torch.Tensor,
    gamma_grid: torch.Tensor,
    rng: random.Random,
    critic: Optional[ContextualBlockCritic],
    weight_norm: float,
    reuse_policy_as_old: bool = False,
    ref_prefix_cache: Optional[SigmaKVCache] = None,
    cat_kl_coef_override: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute scaled loss for one block sample across M selected denoising timesteps."""
    device = adapter.device
    block_len = int(sample.block_token_ids.numel())
    prompt_len = int(sample.prompt_ids.numel())
    prefix_gen_len = int(sample.prefix_gen_ids.numel())

    z_m, gamma_m, sc_m, t_ref_m = _sample_block_timesteps(
        sample=sample,
        adapter=adapter,
        cfg=cfg,
        embedding_matrix=embedding_matrix,
        gamma_grid=gamma_grid,
        rng=rng,
    )
    m = z_m.shape[0]
    is_flung = getattr(adapter, "model_family", "sigma") == "flung"

    cache_m = prefix_cache.repeat_interleave(m)
    key_valid_m = prefix_key_valid.repeat_interleave(m, dim=0)
    pos_off = adapter.prompt_pos_offset(prompt_len)
    pos_ids_m = (
        pos_off
        + prompt_len
        + prefix_gen_len
        + torch.arange(block_len, device=device, dtype=torch.long)
    ).unsqueeze(0).expand(m, block_len)
    if t_ref_m is None:
        steps_contract = int(adapter.native_nfe or cfg.rollout.steps)
        t_ref_m = adapter.next_noise_param(gamma_m, steps_contract)

    # 1-step no-grad self-conditioning for FLUNG when not using exact rollout trajectory step_records.
    used_traj_sc = (cfg.loss.timestep_mode == "trajectory") and bool(sample.step_records)
    sc_prob = float(getattr(cfg.loss, "flung_self_cond_prob", 0.5))
    if (not used_traj_sc) and is_flung and getattr(adapter.model, "self_conditioning", False) and sc_prob > 0.0:
        sc_rows = [
            r for r in range(m)
            if float(gamma_m[r].item()) < 0.999 and rng.random() < sc_prob
        ]
        if sc_rows:
            with torch.no_grad():
                idx_t = torch.tensor(sc_rows, device=device, dtype=torch.long)
                sc_out = adapter.denoise_block(
                    z=z_m.index_select(0, idx_t),
                    gamma_t=gamma_m.index_select(0, idx_t),
                    cache=prefix_cache.repeat_interleave(len(sc_rows)),
                    key_valid=prefix_key_valid.repeat_interleave(len(sc_rows), dim=0),
                    block_position_ids=pos_ids_m.index_select(0, idx_t),
                    embedding_matrix=embedding_matrix,
                    x_selfcond=sc_m.index_select(0, idx_t),
                    guidance_scale=cfg.loss.train_guidance_scale,
                    active_adapter="old",
                    compute_mean=False,
                    return_hidden=False,
                    t_ref=t_ref_m.index_select(0, idx_t),
                )
                sc_temp = float(cfg.rollout.eval_score_temp or cfg.rollout.score_temp)
                sc_top_p = float(cfg.rollout.top_p)
                sc_est = adapter.expected_clean_state(
                    sc_out.logits, temperature=sc_temp, top_p=sc_top_p
                ).detach()
                sc_m = sc_m.clone()
                sc_m[idx_t] = sc_est.to(dtype=sc_m.dtype)

    need_mean = (
        cfg.loss.objective in ("diffusion_nft", "awr", "rft")
        or cfg.loss.l2_ref_coef > 0.0
    )
    want_hidden = critic is not None
    policy_out = adapter.denoise_block(
        z=z_m,
        gamma_t=gamma_m,
        cache=cache_m,
        key_valid=key_valid_m,
        block_position_ids=pos_ids_m,
        embedding_matrix=embedding_matrix,
        x_selfcond=sc_m,
        guidance_scale=cfg.loss.train_guidance_scale,
        active_adapter="policy",
        compute_mean=need_mean,
        return_hidden=want_hidden,
        t_ref=t_ref_m,
    )

    with torch.no_grad():
        if reuse_policy_as_old:
            old_cond_mean = policy_out.cond_mean.detach()
            old_logits = policy_out.logits.detach()
        else:
            old_out = adapter.denoise_block(
                z=z_m,
                gamma_t=gamma_m,
                cache=cache_m,
                key_valid=key_valid_m,
                block_position_ids=pos_ids_m,
                embedding_matrix=embedding_matrix,
                x_selfcond=sc_m,
                guidance_scale=cfg.loss.train_guidance_scale,
                active_adapter="old",
                compute_mean=need_mean,
                return_hidden=False,
                t_ref=t_ref_m,
            )
            old_cond_mean = old_out.cond_mean
            old_logits = old_out.logits
        eff_cat_kl = (
            cfg.loss.cat_kl_coef
            if cat_kl_coef_override is None
            else float(cat_kl_coef_override)
        )
        need_ref = eff_cat_kl > 0.0 or cfg.loss.l2_ref_coef > 0.0
        if need_ref:
            ref_cache_src = ref_prefix_cache if ref_prefix_cache is not None else prefix_cache
            ref_cache_m = ref_cache_src.repeat_interleave(m)
            ref_out = adapter.denoise_block(
                z=z_m,
                gamma_t=gamma_m,
                cache=ref_cache_m,
                key_valid=key_valid_m,
                block_position_ids=pos_ids_m,
                embedding_matrix=embedding_matrix,
                x_selfcond=sc_m,
                guidance_scale=cfg.loss.train_guidance_scale,
                active_adapter=None,
                compute_mean=(cfg.loss.l2_ref_coef > 0.0),
                return_hidden=False,
                t_ref=t_ref_m,
            )
        else:
            ref_out = None

    tgt_m = sample.block_token_ids.to(device).unsqueeze(0).expand(m, -1)
    mask_m = sample.valid_mask.to(device=device, dtype=torch.float32).unsqueeze(0).expand(m, -1)
    adv_m = torch.full((m,), float(sample.advantage), device=device, dtype=torch.float32)
    log_snr_m = adapter.noise_to_log_snr(gamma_m)
    t_weight = compute_time_weight(log_snr_m, mode=cfg.loss.time_weight_mode)

    delta_norm_val = 0.0
    if cfg.loss.objective == "diffusion_nft":
        x_0 = adapter.clean_target_embeddings(sample.block_token_ids).unsqueeze(0).expand(m, -1, -1)
        loss_rl, delta_norm = compute_diffusion_nft_loss(
            x_theta=policy_out.cond_mean,
            x_old=old_cond_mean,
            x_0=x_0,
            advantage=adv_m,
            beta=cfg.loss.beta,
            token_mask=mask_m,
            time_weight=t_weight,
        )
        delta_norm_val = float(delta_norm.item())
    elif cfg.loss.objective == "awr":
        x_0 = adapter.clean_target_embeddings(sample.block_token_ids).unsqueeze(0).expand(m, -1, -1)
        loss_rl = compute_awr_loss(
            x_theta=policy_out.cond_mean,
            x_0=x_0,
            advantage=adv_m,
            tau=cfg.loss.awr_tau,
            clip_min=cfg.loss.awr_clip_min,
            clip_max=cfg.loss.awr_clip_max,
            token_mask=mask_m,
            time_weight=t_weight,
        )
        with torch.no_grad():
            delta_norm_val = float(
                (policy_out.cond_mean - old_cond_mean).pow(2).sum(dim=-1).sqrt().mean().item()
            )
    elif cfg.loss.objective == "rft":
        x_0 = adapter.clean_target_embeddings(sample.block_token_ids).unsqueeze(0).expand(m, -1, -1)
        rew_m = torch.full((m,), float(sample.reward), device=device, dtype=torch.float32)
        loss_rl = compute_rft_loss(
            x_theta=policy_out.cond_mean,
            x_0=x_0,
            reward=rew_m,
            token_mask=mask_m,
            time_weight=t_weight,
        )
        with torch.no_grad():
            delta_norm_val = float(
                (policy_out.cond_mean - old_cond_mean).pow(2).sum(dim=-1).sqrt().mean().item()
            )
    elif cfg.loss.objective == "ce_grpo":
        loss_rl, mean_logr = compute_ce_grpo_loss(
            logits_theta=policy_out.logits,
            logits_old=old_logits,
            target_ids=tgt_m,
            advantage=adv_m,
            clip_eps=cfg.loss.clip_eps,
            clip_eps_high=cfg.loss.clip_eps_high,
            token_mask=mask_m,
            time_weight=t_weight,
        )
        delta_norm_val = float(mean_logr.item())
    elif cfg.loss.objective == "ce_awr":
        loss_rl = compute_ce_awr_loss(
            logits=policy_out.logits,
            target_ids=tgt_m,
            advantage=adv_m,
            tau=cfg.loss.awr_tau,
            clip_min=cfg.loss.awr_clip_min,
            clip_max=cfg.loss.awr_clip_max,
            token_mask=mask_m,
            time_weight=t_weight,
        )
    else:
        raise ValueError(f"Unknown loss.objective '{cfg.loss.objective}'")

    total_loss = loss_rl
    cat_kl_val = 0.0
    l2_ref_val = 0.0
    critic_val = 0.0

    if ref_out is not None and eff_cat_kl > 0.0:
        loss_kl = compute_categorical_kl(policy_out.logits, ref_out.logits, token_mask=mask_m)
        total_loss = total_loss + eff_cat_kl * loss_kl
        cat_kl_val = float(loss_kl.item())

    if ref_out is not None and cfg.loss.l2_ref_coef > 0.0:
        loss_l2 = compute_l2_anchor(policy_out.cond_mean, ref_out.cond_mean, token_mask=mask_m)
        total_loss = total_loss + cfg.loss.l2_ref_coef * loss_l2
        l2_ref_val = float(loss_l2.item())

    if critic is not None and policy_out.hidden is not None:
        target_m = torch.full((m,), float(sample.reward), device=device, dtype=torch.float32)
        loss_c = critic.compute_loss(policy_out.hidden, gamma_m, target_m, token_mask=mask_m)
        total_loss = total_loss + cfg.critic.loss_coef * loss_c
        critic_val = float(loss_c.item())

    scale = float(sample.sample_weight) / max(weight_norm, 1e-8)
    scaled_loss = total_loss * scale
    metrics = {
        "loss_rl": float(loss_rl.item()) * scale,
        "loss_cat_kl": cat_kl_val * scale,
        "loss_l2_ref": l2_ref_val * scale,
        "loss_critic": critic_val * scale,
        "delta_x_norm": delta_norm_val * scale,
    }
    return scaled_loss, metrics


def _build_contrastive_block_pairs(
    samples: List[TrainingBlockSample],
    max_pairs_per_group: int,
    rng: random.Random,
) -> List[Tuple[TrainingBlockSample, TrainingBlockSample, float]]:
    """Build (winner_block, loser_block, pair_weight) pairs per rollout or branch group."""
    by_group: Dict[int, Dict[int, List[TrainingBlockSample]]] = defaultdict(lambda: defaultdict(list))
    for s in samples:
        by_group[int(s.group_id)][int(s.traj_id)].append(s)

    pairs: List[Tuple[TrainingBlockSample, TrainingBlockSample, float]] = []
    for _, trajs_dict in by_group.items():
        pos_trajs: List[List[TrainingBlockSample]] = []
        neg_trajs: List[List[TrainingBlockSample]] = []
        for _, blk_list in trajs_dict.items():
            blk_list.sort(key=lambda b: b.block_idx)
            if blk_list[0].reward >= 0.5:
                pos_trajs.append(blk_list)
            else:
                neg_trajs.append(blk_list)
        if not pos_trajs or not neg_trajs:
            continue

        # Prefer cleanly EOS-terminated, concise winning trajectories and concise negatives.
        pos_trajs.sort(key=lambda bl: (0 if bl[0].is_finished_eos else 1, bl[0].traj_len))
        neg_trajs.sort(key=lambda bl: bl[0].traj_len)

        n_traj_pairs = min(max(1, int(max_pairs_per_group)), max(len(pos_trajs), len(neg_trajs)))
        for p_idx in range(n_traj_pairs):
            p_blks = pos_trajs[p_idx % len(pos_trajs)]
            n_blks = neg_trajs[p_idx % len(neg_trajs)]
            if p_blks[0].is_branch:
                # Always anchor on the shared-prefix split block b*, plus up to 2 downstream blocks.
                k_take = min(3, len(p_blks))
                chosen_pos = list(range(k_take))
                for bp in chosen_pos:
                    bn = min(bp, len(n_blks) - 1)
                    sp, sn = p_blks[bp], n_blks[bn]
                    pw = 0.5 * (float(sp.sample_weight) + float(sn.sample_weight))
                    pairs.append((sp, sn, pw))
            else:
                k_take = min(3, max(len(p_blks), len(n_blks)))
                if len(p_blks) <= k_take:
                    chosen_pos = list(range(len(p_blks)))
                else:
                    chosen_pos = rng.sample(range(len(p_blks)), k=k_take)
                for bp in chosen_pos:
                    bn = min(bp, len(n_blks) - 1) if rng.random() < 0.6 else rng.randrange(len(n_blks))
                    sp, sn = p_blks[bp], n_blks[bn]
                    pw = 0.5 * (float(sp.sample_weight) + float(sn.sample_weight))
                    pairs.append((sp, sn, pw))
    return pairs


def _compute_dpo_pair_loss(
    s_pos: TrainingBlockSample,
    s_neg: TrainingBlockSample,
    adapter: SigmaAdapter,
    cfg: ExperimentConfig,
    cache_pos: SigmaKVCache,
    valid_pos: torch.Tensor,
    cache_neg: SigmaKVCache,
    valid_neg: torch.Tensor,
    embedding_matrix: torch.Tensor,
    gamma_grid: torch.Tensor,
    rng: random.Random,
    weight_norm: float,
    pair_weight: float,
    ref_cache_pos: Optional[SigmaKVCache] = None,
    ref_cache_neg: Optional[SigmaKVCache] = None,
    cat_kl_coef_override: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Rao-Blackwellized shared-noise Diffusion-DPO+RFT (or Dual-Space) loss on one pair."""
    device = adapter.device
    ed = int(adapter.config.embed_dim)
    block_len = int(s_pos.block_token_ids.numel())
    m = max(1, int(cfg.loss.num_train_timesteps_per_block))

    is_flung = getattr(adapter, "model_family", "sigma") == "flung"
    n_grid = max(1, int(gamma_grid.numel()) - 1)
    upper_idx = n_grid if is_flung else (n_grid + 1)
    split = max(1, n_grid // 4)
    late_prob = float(cfg.loss.late_timestep_prob)
    active_t_min = float(getattr(cfg.loss, "flung_active_t_min", 0.0)) if is_flung else 0.0
    active_t_max = float(getattr(cfg.loss, "flung_active_t_max", 1.0)) if is_flung else 1.0
    has_band = is_flung and (active_t_min > 0.0 or active_t_max < 1.0)
    active_idxs = (
        (
            [
                i
                for i in range(n_grid)
                if active_t_min <= float(gamma_grid[i].item()) <= active_t_max
            ]
            or list(range(n_grid))
        )
        if has_band
        else []
    )
    t_indices: List[int] = []
    for _ in range(m):
        if active_idxs:
            idx = rng.choice(active_idxs)
        elif n_grid <= 2 or rng.random() < late_prob:
            idx = rng.randrange(split, upper_idx) if n_grid > 2 else rng.randrange(0, upper_idx)
        else:
            idx = rng.randrange(0, split)
        t_indices.append(idx)
    if is_flung:
        s_vals: List[float] = []
        t_ref_vals: List[float] = []
        for idx in t_indices:
            t_raw = float(gamma_grid[idx].item())
            t_next = float(gamma_grid[min(idx + 1, n_grid)].item())
            sv, trv = adapter.sde_backtrack_pair(t_raw, t_next)
            s_vals.append(sv)
            t_ref_vals.append(trv)
        gamma_m = torch.tensor(s_vals, device=device, dtype=torch.float64)
        t_ref_m = torch.tensor(t_ref_vals, device=device, dtype=torch.float64)
    else:
        gamma_m = gamma_grid[t_indices]
        steps_contract = int(adapter.native_nfe or cfg.rollout.steps)
        t_ref_m = adapter.next_noise_param(gamma_m, steps_contract)

    off_pos = adapter.prompt_pos_offset(int(s_pos.prompt_ids.numel()))
    off_neg = adapter.prompt_pos_offset(int(s_neg.prompt_ids.numel()))
    p_len_pos = off_pos + int(s_pos.prompt_ids.numel() + s_pos.prefix_gen_ids.numel())
    p_len_neg = off_neg + int(s_neg.prompt_ids.numel() + s_neg.prefix_gen_ids.numel())
    pos_ids_pos = (p_len_pos + torch.arange(block_len, device=device, dtype=torch.long)).unsqueeze(0).expand(m, block_len)
    pos_ids_neg = (p_len_neg + torch.arange(block_len, device=device, dtype=torch.long)).unsqueeze(0).expand(m, block_len)

    tgt_pos = s_pos.block_token_ids.to(device).unsqueeze(0).expand(m, -1)
    tgt_neg = s_neg.block_token_ids.to(device).unsqueeze(0).expand(m, -1)
    mask_pos = s_pos.valid_mask.to(device=device, dtype=torch.float32).unsqueeze(0).expand(m, -1)
    mask_neg = s_neg.valid_mask.to(device=device, dtype=torch.float32).unsqueeze(0).expand(m, -1)
    x0_pos = adapter.clean_target_embeddings(s_pos.block_token_ids).unsqueeze(0).expand(m, -1, -1)
    x0_neg = adapter.clean_target_embeddings(s_neg.block_token_ids).unsqueeze(0).expand(m, -1, -1)

    eps_m = torch.randn(m, block_len, ed, device=device, dtype=torch.float64)
    z_pos_m = adapter.sample_noisy_state(x0_pos, gamma_m, eps_m)
    z_neg_m = adapter.sample_noisy_state(x0_neg, gamma_m, eps_m)
    # Zero self-conditioning avoids EOS poisoning on Sigma distill-nfe8; for FLUNG use 1-step self-cond with prob p.
    sc_pos_m = torch.zeros(m, block_len, ed, device=device, dtype=torch.float32)
    sc_neg_m = torch.zeros(m, block_len, ed, device=device, dtype=torch.float32)

    c_pos_m = cache_pos.repeat_interleave(m)
    v_pos_m = valid_pos.repeat_interleave(m, dim=0)
    c_neg_m = cache_neg.repeat_interleave(m)
    v_neg_m = valid_neg.repeat_interleave(m, dim=0)

    sc_prob = float(getattr(cfg.loss, "flung_self_cond_prob", 0.5))
    if is_flung and getattr(adapter.model, "self_conditioning", False) and sc_prob > 0.0:
        sc_rows = [
            r for r in range(m)
            if float(gamma_m[r].item()) < 0.999 and rng.random() < sc_prob
        ]
        if sc_rows:
            with torch.no_grad():
                idx_t = torch.tensor(sc_rows, device=device, dtype=torch.long)
                sc_temp = float(cfg.rollout.eval_score_temp or cfg.rollout.score_temp)
                sc_top_p = float(cfg.rollout.top_p)
                sc_p = adapter.denoise_block(
                    z=z_pos_m.index_select(0, idx_t),
                    gamma_t=gamma_m.index_select(0, idx_t),
                    cache=cache_pos.repeat_interleave(len(sc_rows)),
                    key_valid=valid_pos.repeat_interleave(len(sc_rows), dim=0),
                    block_position_ids=pos_ids_pos.index_select(0, idx_t),
                    embedding_matrix=embedding_matrix,
                    x_selfcond=sc_pos_m.index_select(0, idx_t),
                    guidance_scale=cfg.loss.train_guidance_scale,
                    active_adapter="old",
                    compute_mean=False,
                    return_hidden=False,
                    t_ref=t_ref_m.index_select(0, idx_t),
                )
                sc_n = adapter.denoise_block(
                    z=z_neg_m.index_select(0, idx_t),
                    gamma_t=gamma_m.index_select(0, idx_t),
                    cache=cache_neg.repeat_interleave(len(sc_rows)),
                    key_valid=valid_neg.repeat_interleave(len(sc_rows), dim=0),
                    block_position_ids=pos_ids_neg.index_select(0, idx_t),
                    embedding_matrix=embedding_matrix,
                    x_selfcond=sc_neg_m.index_select(0, idx_t),
                    guidance_scale=cfg.loss.train_guidance_scale,
                    active_adapter="old",
                    compute_mean=False,
                    return_hidden=False,
                    t_ref=t_ref_m.index_select(0, idx_t),
                )
                sc_pos_m[idx_t] = adapter.expected_clean_state(
                    sc_p.logits, temperature=sc_temp, top_p=sc_top_p
                ).detach().to(dtype=sc_pos_m.dtype)
                sc_neg_m[idx_t] = adapter.expected_clean_state(
                    sc_n.logits, temperature=sc_temp, top_p=sc_top_p
                ).detach().to(dtype=sc_neg_m.dtype)

    need_mean = (cfg.loss.objective == "dual_dpo_rft") or (cfg.loss.l2_ref_coef > 0.0)
    pol_pos = adapter.denoise_block(
        z=z_pos_m,
        gamma_t=gamma_m,
        cache=c_pos_m,
        key_valid=v_pos_m,
        block_position_ids=pos_ids_pos,
        embedding_matrix=embedding_matrix,
        x_selfcond=sc_pos_m,
        guidance_scale=cfg.loss.train_guidance_scale,
        active_adapter="policy",
        compute_mean=need_mean,
        return_hidden=False,
        t_ref=t_ref_m,
    )
    pol_neg = adapter.denoise_block(
        z=z_neg_m,
        gamma_t=gamma_m,
        cache=c_neg_m,
        key_valid=v_neg_m,
        block_position_ids=pos_ids_neg,
        embedding_matrix=embedding_matrix,
        x_selfcond=sc_neg_m,
        guidance_scale=cfg.loss.train_guidance_scale,
        active_adapter="policy",
        compute_mean=need_mean,
        return_hidden=False,
        t_ref=t_ref_m,
    )

    with torch.no_grad():
        rc_pos_m = (ref_cache_pos if ref_cache_pos is not None else cache_pos).repeat_interleave(m)
        rc_neg_m = (ref_cache_neg if ref_cache_neg is not None else cache_neg).repeat_interleave(m)
        ref_pos = adapter.denoise_block(
            z=z_pos_m,
            gamma_t=gamma_m,
            cache=rc_pos_m,
            key_valid=v_pos_m,
            block_position_ids=pos_ids_pos,
            embedding_matrix=embedding_matrix,
            x_selfcond=sc_pos_m,
            guidance_scale=cfg.loss.train_guidance_scale,
            active_adapter=None,
            compute_mean=need_mean,
            return_hidden=False,
            t_ref=t_ref_m,
        )
        ref_neg = adapter.denoise_block(
            z=z_neg_m,
            gamma_t=gamma_m,
            cache=rc_neg_m,
            key_valid=v_neg_m,
            block_position_ids=pos_ids_neg,
            embedding_matrix=embedding_matrix,
            x_selfcond=sc_neg_m,
            guidance_scale=cfg.loss.train_guidance_scale,
            active_adapter=None,
            compute_mean=need_mean,
            return_hidden=False,
            t_ref=t_ref_m,
        )

    if cfg.loss.objective == "dual_dpo_rft":
        log_snr_m = adapter.noise_to_log_snr(gamma_m)
        l_pos_pol = compute_dual_space_per_row(
            pol_pos.logits, pol_pos.cond_mean, tgt_pos, x0_pos, log_snr_m,
            token_mask=mask_pos,
            dual_l2_weight=cfg.loss.dual_l2_weight,
            dual_ce_weight=cfg.loss.dual_ce_weight,
        )
        l_pos_ref = compute_dual_space_per_row(
            ref_pos.logits, ref_pos.cond_mean, tgt_pos, x0_pos, log_snr_m,
            token_mask=mask_pos,
            dual_l2_weight=cfg.loss.dual_l2_weight,
            dual_ce_weight=cfg.loss.dual_ce_weight,
        )
        l_neg_pol = compute_dual_space_per_row(
            pol_neg.logits, pol_neg.cond_mean, tgt_neg, x0_neg, log_snr_m,
            token_mask=mask_neg,
            dual_l2_weight=cfg.loss.dual_l2_weight,
            dual_ce_weight=cfg.loss.dual_ce_weight,
        )
        l_neg_ref = compute_dual_space_per_row(
            ref_neg.logits, ref_neg.cond_mean, tgt_neg, x0_neg, log_snr_m,
            token_mask=mask_neg,
            dual_l2_weight=cfg.loss.dual_l2_weight,
            dual_ce_weight=cfg.loss.dual_ce_weight,
        )
    elif cfg.loss.objective == "dpo_rft":
        l_pos_pol = compute_masked_ce_per_row(pol_pos.logits, tgt_pos, token_mask=mask_pos)
        l_pos_ref = compute_masked_ce_per_row(ref_pos.logits, tgt_pos, token_mask=mask_pos)
        l_neg_pol = compute_masked_ce_per_row(pol_neg.logits, tgt_neg, token_mask=mask_neg)
        l_neg_ref = compute_masked_ce_per_row(ref_neg.logits, tgt_neg, token_mask=mask_neg)
    else:
        raise ValueError(f"Expected dpo_rft/dual_dpo_rft, got '{cfg.loss.objective}'")

    loss_rl, _, _ = compute_diffusion_dpo_rft_loss(
        l_pos_pol, l_pos_ref, l_neg_pol, l_neg_ref,
        beta=cfg.loss.beta,
        rft_weight=cfg.loss.rft_weight,
    )

    eff_cat_kl = (
        cfg.loss.cat_kl_coef
        if cat_kl_coef_override is None
        else float(cat_kl_coef_override)
    )
    total_loss = loss_rl
    cat_kl_val = 0.0
    l2_ref_val = 0.0

    if eff_cat_kl > 0.0:
        kl_pos = compute_categorical_kl(pol_pos.logits, ref_pos.logits, token_mask=mask_pos)
        kl_neg = compute_categorical_kl(pol_neg.logits, ref_neg.logits, token_mask=mask_neg)
        loss_kl = 0.5 * (kl_pos + kl_neg)
        total_loss = total_loss + eff_cat_kl * loss_kl
        cat_kl_val = float(loss_kl.item())

    if cfg.loss.l2_ref_coef > 0.0:
        l2_pos = compute_l2_anchor(pol_pos.cond_mean, ref_pos.cond_mean, token_mask=mask_pos)
        l2_neg = compute_l2_anchor(pol_neg.cond_mean, ref_neg.cond_mean, token_mask=mask_neg)
        loss_l2 = 0.5 * (l2_pos + l2_neg)
        total_loss = total_loss + cfg.loss.l2_ref_coef * loss_l2
        l2_ref_val = float(loss_l2.item())

    scale = float(pair_weight) / max(weight_norm, 1e-8)
    scaled_loss = total_loss * scale
    dx_val = 0.0
    if need_mean:
        with torch.no_grad():
            dx = 0.5 * (
                (pol_pos.cond_mean - ref_pos.cond_mean).pow(2).sum(dim=-1).sqrt().mean()
                + (pol_neg.cond_mean - ref_neg.cond_mean).pow(2).sum(dim=-1).sqrt().mean()
            )
            dx_val = float(dx.item()) * scale
    metrics = {
        "loss_rl": float(loss_rl.item()) * scale,
        "loss_cat_kl": cat_kl_val * scale,
        "loss_l2_ref": l2_ref_val * scale,
        "loss_critic": 0.0,
        "delta_x_norm": dx_val,
    }
    return scaled_loss, metrics


class CDLMTrainer:
    """Coordinator for rollouts, DiffusionNFT updates, periodic evals, and <10GB storage."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        adapter: SigmaAdapter,
        train_items: Optional[List[PromptItem]] = None,
        eval_items: Optional[List[PromptItem]] = None,
        critic: Optional[ContextualBlockCritic] = None,
        router: Optional[AdaptiveBlockComputePolicy] = None,
        dist_ctx: Optional[DistContext] = None,
    ) -> None:
        self.cfg = cfg
        self.adapter = adapter
        self.dist_ctx = dist_ctx if dist_ctx is not None else DistContext()
        self.output_dir = Path(cfg.storage.output_dir)
        if is_main(self.dist_ctx):
            self.output_dir.mkdir(parents=True, exist_ok=True)
            cfg.save_yaml(self.output_dir / "config.yaml")
        barrier(self.dist_ctx)

        if train_items is None or eval_items is None:
            loaded_train, loaded_eval = load_datasets(cfg.data)
            self.train_items = train_items if train_items is not None else loaded_train
            self.eval_items = eval_items if eval_items is not None else loaded_eval
        else:
            self.train_items = train_items
            self.eval_items = eval_items

        if self.dist_ctx.enabled and self.dist_ctx.world_size > 1 and len(self.train_items) >= self.dist_ctx.world_size:
            self.rank_train_items = self.train_items[self.dist_ctx.rank :: self.dist_ctx.world_size]
        else:
            self.rank_train_items = list(self.train_items)
        self._prompt_cursor = 0
        self._data_epoch = 0

        if critic is not None:
            self.critic = critic
        elif cfg.critic.enabled:
            self.critic = ContextualBlockCritic(
                backbone_hidden_size=adapter.config.hidden_size,
                critic_hidden_dim=cfg.critic.hidden_dim,
            ).to(device=adapter.device, dtype=torch.float32)
        else:
            self.critic = None

        if router is not None:
            self.router: Optional[AdaptiveBlockComputePolicy] = router
        elif cfg.adaptive_compute.enabled:
            self.router = build_adaptive_router(
                adapter.config, cfg.adaptive_compute, adapter.device
            )
        else:
            self.router = None

        broadcast_model_state(self.adapter.model, self.critic, self.router, self.dist_ctx)

        self.router_optimizer: Optional[torch.optim.Optimizer] = (
            torch.optim.AdamW(
                self.router.parameters(),
                lr=cfg.adaptive_compute.router_lr,
                weight_decay=0.01,
            )
            if self.router is not None
            else None
        )

        param_groups: List[Dict[str, Any]] = [
            {"params": list(lora_parameters(adapter.model)), "lr": cfg.train.lr}
        ]
        if self.critic is not None:
            param_groups.append({"params": list(self.critic.parameters()), "lr": cfg.critic.lr})

        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
            betas=cfg.train.betas,
        )
        self.scheduler = _build_lr_scheduler(
            self.optimizer,
            total_steps=cfg.train.total_steps,
            warmup_steps=cfg.train.warmup_steps,
            mode=cfg.train.lr_scheduler,
        )
        rank_seed = int(cfg.train.seed) + int(self.dist_ctx.rank) * 1009
        self.rng = random.Random(rank_seed)
        self.torch_gen = torch.Generator(device=adapter.device)
        self.torch_gen.manual_seed(rank_seed)

        self.start_step = 0
        self.active_steps = 0
        self.best_pass_at_1 = -1.0
        self.best_full_pass_at_1 = -1.0
        self.cum_rollout_tokens = 0
        self.cum_rollout_blocks = 0
        self.cum_rollout_nfe = 0
        self.current_cat_kl_coef = float(cfg.loss.cat_kl_coef)
        self.step0_per_id: Optional[Dict[str, bool]] = None
        self._last_router_groups: List[List[Any]] = []
        self._last_dapo_attempts = 0
        self._last_dapo_kept = 0

    def resume(self, ckpt_path: Path) -> None:
        meta = load_lora_checkpoint(
            ckpt_path, self.adapter.model, critic=self.critic, router=self.router
        )
        broadcast_model_state(self.adapter.model, self.critic, self.router, self.dist_ctx)
        self.start_step = int(meta.get("step", 0))
        self.active_steps = int(meta.get("active_steps", 0))
        self.best_pass_at_1 = float(meta.get("best_pass_at_1", -1.0))
        self.best_full_pass_at_1 = float(meta.get("best_full_pass_at_1", -1.0))
        self.cum_rollout_tokens = int(meta.get("cum_rollout_tokens", 0))
        self.cum_rollout_blocks = int(meta.get("cum_rollout_blocks", 0))
        self.cum_rollout_nfe = int(meta.get("cum_rollout_nfe", 0))
        self.current_cat_kl_coef = float(meta.get("cat_kl_coef", self.current_cat_kl_coef))
        for _ in range(self.start_step):
            self.scheduler.step()

    def _run_eval_and_save_best(self, step: int, wall_time_sec: float, mode: str) -> Dict[str, Any]:
        num_samples = (
            self.cfg.eval.full_eval_num_samples
            if mode == "full"
            else self.cfg.eval.fast_eval_num_samples
        )
        use_ema = self.cfg.lora.eval_ema_decay > 0.0 and self.active_steps > 0
        eval_adapter = "ema" if use_ema else "policy"
        per_id_capture: Dict[str, bool] = {}
        metrics = evaluate_model(
            adapter=self.adapter,
            eval_items=self.eval_items,
            rollout_cfg=self.cfg.rollout,
            eval_cfg=self.cfg.eval,
            enable_thinking=self.cfg.model.enable_thinking,
            add_bos=self.cfg.model.add_bos,
            format_reward=self.cfg.loss.format_reward,
            num_samples=num_samples,
            mode=mode,
            step=step,
            wall_time_sec=wall_time_sec,
            output_dir=self.output_dir,
            active_adapter=eval_adapter,
            baseline_per_id=self.step0_per_id,
            out_per_id=per_id_capture,
            adaptive_router=self.router,
            dist_ctx=self.dist_ctx,
        )
        if step == 0 and per_id_capture:
            self.step0_per_id = per_id_capture
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        should_save_best = False
        if mode == "full":
            if metrics["pass_at_1"] >= self.best_full_pass_at_1:
                self.best_full_pass_at_1 = metrics["pass_at_1"]
                self.best_pass_at_1 = metrics["pass_at_1"]
                should_save_best = True
        elif self.best_full_pass_at_1 < 0.0 and metrics["pass_at_1"] >= self.best_pass_at_1:
            self.best_pass_at_1 = metrics["pass_at_1"]
            should_save_best = True

        if should_save_best and is_main(self.dist_ctx):
            save_lora_checkpoint(
                self.output_dir / "best_adapter.pt",
                self.adapter.model,
                critic=self.critic,
                source=eval_adapter,
                router=self.router,
                metadata={
                    "step": step,
                    "active_steps": self.active_steps,
                    "best_pass_at_1": self.best_pass_at_1,
                    "best_full_pass_at_1": self.best_full_pass_at_1,
                    "cum_rollout_tokens": self.cum_rollout_tokens,
                    "cum_rollout_blocks": self.cum_rollout_blocks,
                    "cum_rollout_nfe": self.cum_rollout_nfe,
                    "cat_kl_coef": self.current_cat_kl_coef,
                    "eval_adapter": eval_adapter,
                },
            )
        barrier(self.dist_ctx)
        return metrics

    def _next_train_item(self) -> PromptItem:
        if self._prompt_cursor >= len(self.rank_train_items):
            self._data_epoch += 1
            self._prompt_cursor = 0
            epoch_rng = random.Random(
                int(self.cfg.train.seed) + int(self.dist_ctx.rank) * 1009 + self._data_epoch * 97
            )
            epoch_rng.shuffle(self.rank_train_items)
        item = self.rank_train_items[self._prompt_cursor]
        self._prompt_cursor += 1
        return item

    def _collect_step_samples(
        self,
        step: int,
    ) -> Tuple[List[TrainingBlockSample], RolloutBatchStats, float, float]:
        self.adapter.model.eval()
        target_prompts = max(1, int(self.cfg.train.prompts_per_step))
        dynamic = bool(self.cfg.branching.dynamic_sampling)
        max_attempts = (
            target_prompts * (1 + max(0, int(self.cfg.branching.max_resample_rounds)))
            if dynamic
            else target_prompts
        )

        all_samples: List[TrainingBlockSample] = []
        agg_stats = RolloutBatchStats()
        rewards: List[float] = []
        correct_flags: List[bool] = []
        next_traj_id = 0

        rollout_critic = self.critic if (self.critic is not None and self.cfg.critic.use_for_branching) else None
        router_groups: List[List[Any]] = []
        kept_informative = 0
        attempts = 0

        for item_idx in range(max_attempts):
            item = self._next_train_item()
            attempts += 1
            prompt_ids = encode_prompt_ids(
                item,
                self.adapter,
                enable_thinking=self.cfg.model.enable_thinking,
                add_bos=self.cfg.model.add_bos,
            )
            verifier = make_verifier_fn(item, format_reward=self.cfg.loss.format_reward)
            base_seed = (
                step * 100003
                + int(self.dist_ctx.rank) * 1009
                + item_idx * 131
                + int(self.cfg.train.seed)
            ) % (2 ** 31)

            if self.cfg.branching.enabled:
                samples, trajs, st = generate_branched_group(
                    adapter=self.adapter,
                    prompt_ids=prompt_ids,
                    ground_truth=item.ground_truth,
                    verifier_fn=verifier,
                    rollout_cfg=self.cfg.rollout,
                    branch_cfg=self.cfg.branching,
                    traj_id_start=next_traj_id,
                    generator=self.torch_gen,
                    base_seed=base_seed,
                    critic=rollout_critic,
                    adaptive_router=self.router,
                )
            else:
                samples, trajs, st = generate_sequence_group(
                    adapter=self.adapter,
                    prompt_ids=prompt_ids,
                    ground_truth=item.ground_truth,
                    verifier_fn=verifier,
                    rollout_cfg=self.cfg.rollout,
                    branch_cfg=self.cfg.branching,
                    traj_id_start=next_traj_id,
                    generator=self.torch_gen,
                    base_seed=base_seed,
                    critic=rollout_critic,
                    adaptive_router=self.router,
                )

            agg_stats.rollout_tokens += st.rollout_tokens
            agg_stats.rollout_blocks += st.rollout_blocks
            agg_stats.rollout_nfe += st.rollout_nfe
            agg_stats.num_roots += st.num_roots
            agg_stats.num_branches += st.num_branches
            agg_stats.active_groups += st.active_groups
            agg_stats.total_groups += st.total_groups
            rewards.extend(t.reward for t in trajs)
            correct_flags.extend(t.is_correct for t in trajs)

            if st.active_groups > 0 or not self.cfg.branching.skip_zero_variance:
                router_groups.append(trajs)
                next_traj_id += len(trajs) + 1
                all_samples.extend(samples)
                if st.active_groups > 0:
                    kept_informative += 1

            if dynamic and kept_informative >= target_prompts:
                break

        if self.cfg.loss.objective == "rft":
            all_samples = [s for s in all_samples if s.reward >= 0.5]

        self._last_router_groups = router_groups
        self._last_dapo_attempts = attempts
        self._last_dapo_kept = kept_informative
        mean_reward = sum(rewards) / max(len(rewards), 1)
        pass_rate = sum(int(c) for c in correct_flags) / max(len(correct_flags), 1)
        return all_samples, agg_stats, mean_reward, pass_rate

    def _optimize_dpo_step(self, samples: List[TrainingBlockSample]) -> Dict[str, float]:
        device = self.adapter.device
        pairs = _build_contrastive_block_pairs(
            samples=samples,
            max_pairs_per_group=self.cfg.loss.max_pairs_per_group,
            rng=self.rng,
        )
        local_weight_sum = sum(pw for _, _, pw in pairs) if pairs else 0.0
        global_weight_sum = all_reduce_sum_scalar(local_weight_sum, device, self.dist_ctx)
        if global_weight_sum <= 0.0:
            return {
                "loss_rl": 0.0,
                "loss_cat_kl": 0.0,
                "loss_l2_ref": 0.0,
                "loss_critic": 0.0,
                "delta_x_norm": 0.0,
                "grad_norm": 0.0,
                "did_update": 0.0,
            }

        self.adapter.model.train()
        embedding_matrix = self.adapter.embedding_matrix()
        steps_contract = int(self.adapter.native_nfe or self.cfg.rollout.steps)
        gamma_grid = self.adapter.get_gamma_grid(
            steps=steps_contract,
            time_schedule=self.cfg.rollout.time_schedule,
            sampling_gamma_bounds=self.cfg.rollout.sampling_gamma_bounds,
            time_rho=self.cfg.rollout.time_rho,
            device=device,
        )

        # Group longest prefix per participating traj_id so each clean trajectory prefix is encoded once.
        needed_trajs: Dict[int, TrainingBlockSample] = {}
        for sp, sn, _ in pairs:
            for s in (sp, sn):
                prev = needed_trajs.get(s.traj_id)
                if prev is None or int(s.prefix_gen_ids.numel()) > int(prev.prefix_gen_ids.numel()):
                    needed_trajs[s.traj_id] = s

        total_weight_sum = global_weight_sum
        accum_metrics = {
            "loss_rl": 0.0,
            "loss_cat_kl": 0.0,
            "loss_l2_ref": 0.0,
            "loss_critic": 0.0,
            "delta_x_norm": 0.0,
        }
        all_trainable = list(lora_parameters(self.adapter.model))
        if self.critic is not None:
            all_trainable.extend(list(self.critic.parameters()))

        grad_norm_val = 0.0
        require_clean_grad = not self.adapter.controller.stream_gated
        for _ in range(max(1, int(self.cfg.train.num_epochs))):
            self.optimizer.zero_grad(set_to_none=True)
            traj_caches: Dict[int, Tuple[SigmaKVCache, torch.Tensor]] = {}
            ref_caches: Dict[int, SigmaKVCache] = {}

            for tid, last_s in needed_trajs.items():
                full_clean = (
                    torch.cat([last_s.prompt_ids, last_s.prefix_gen_ids], dim=0)
                    if last_s.prefix_gen_ids.numel() > 0
                    else last_s.prompt_ids
                ).to(device=device, dtype=torch.long)
                clean_len = int(full_clean.numel())
                clean_valid = torch.ones(1, clean_len, dtype=torch.bool, device=device)
                p_off = self.adapter.prompt_pos_offset(int(last_s.prompt_ids.numel()))
                clean_pos = (p_off + torch.arange(clean_len, device=device, dtype=torch.long)).unsqueeze(0)
                fc = self.adapter.new_cache()
                self.adapter.encode_clean(
                    token_ids=full_clean.unsqueeze(0),
                    start=0,
                    position_ids=clean_pos,
                    key_valid=clean_valid,
                    cache=fc,
                    require_grad=require_clean_grad,
                    active_adapter="policy",
                )
                traj_caches[tid] = (fc, clean_valid)
                if require_clean_grad:
                    rc = self.adapter.new_cache()
                    with torch.no_grad():
                        self.adapter.encode_clean(
                            token_ids=full_clean.unsqueeze(0),
                            start=0,
                            position_ids=clean_pos,
                            key_valid=clean_valid,
                            cache=rc,
                            require_grad=False,
                            active_adapter=None,
                        )
                    ref_caches[tid] = rc

            acc_clean_loss: Optional[torch.Tensor] = None
            for sp, sn, pw in pairs:
                fc_pos, val_pos = traj_caches[sp.traj_id]
                fc_neg, val_neg = traj_caches[sn.traj_id]
                plen_pos = int(sp.prompt_ids.numel() + sp.prefix_gen_ids.numel())
                plen_neg = int(sn.prompt_ids.numel() + sn.prefix_gen_ids.numel())
                loss_p, m_p = _compute_dpo_pair_loss(
                    s_pos=sp,
                    s_neg=sn,
                    adapter=self.adapter,
                    cfg=self.cfg,
                    cache_pos=fc_pos.slice_prefix(plen_pos),
                    valid_pos=val_pos[:, :plen_pos],
                    cache_neg=fc_neg.slice_prefix(plen_neg),
                    valid_neg=val_neg[:, :plen_neg],
                    embedding_matrix=embedding_matrix,
                    gamma_grid=gamma_grid,
                    rng=self.rng,
                    weight_norm=total_weight_sum,
                    pair_weight=pw,
                    ref_cache_pos=(
                        ref_caches[sp.traj_id].slice_prefix(plen_pos)
                        if sp.traj_id in ref_caches
                        else None
                    ),
                    ref_cache_neg=(
                        ref_caches[sn.traj_id].slice_prefix(plen_neg)
                        if sn.traj_id in ref_caches
                        else None
                    ),
                    cat_kl_coef_override=self.current_cat_kl_coef,
                )
                for k, v in m_p.items():
                    accum_metrics[k] += v
                if require_clean_grad:
                    acc_clean_loss = loss_p if acc_clean_loss is None else (acc_clean_loss + loss_p)
                else:
                    loss_p.backward()

            if require_clean_grad and acc_clean_loss is not None:
                acc_clean_loss.backward()

            all_reduce_sum_grads(all_trainable, device, self.dist_ctx)
            grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                all_trainable, max_norm=float(self.cfg.train.max_grad_norm)
            )
            grad_norm_val = float(grad_norm_tensor.item())
            self.optimizer.step()

        self.scheduler.step()
        num_epochs = max(1, int(self.cfg.train.num_epochs))
        metric_keys = ("loss_rl", "loss_cat_kl", "loss_l2_ref", "loss_critic", "delta_x_norm")
        reduced = all_reduce_sum_vector(
            [accum_metrics[k] / num_epochs for k in metric_keys], device, self.dist_ctx
        )
        out = {k: v for k, v in zip(metric_keys, reduced)}
        out["grad_norm"] = grad_norm_val
        out["did_update"] = 1.0
        return out

    def _optimize_step(self, samples: List[TrainingBlockSample]) -> Dict[str, float]:
        if self.cfg.loss.objective in ("dpo_rft", "dual_dpo_rft"):
            return self._optimize_dpo_step(samples)
        device = self.adapter.device
        local_weight_sum = sum(float(s.sample_weight) for s in samples) if samples else 0.0
        global_weight_sum = all_reduce_sum_scalar(local_weight_sum, device, self.dist_ctx)
        if global_weight_sum <= 0.0:
            return {
                "loss_rl": 0.0,
                "loss_cat_kl": 0.0,
                "loss_l2_ref": 0.0,
                "loss_critic": 0.0,
                "delta_x_norm": 0.0,
                "grad_norm": 0.0,
                "did_update": 0.0,
            }

        self.adapter.model.train()
        embedding_matrix = self.adapter.embedding_matrix()
        steps_contract = int(self.adapter.native_nfe or self.cfg.rollout.steps)
        gamma_grid = self.adapter.get_gamma_grid(
            steps=steps_contract,
            time_schedule=self.cfg.rollout.time_schedule,
            sampling_gamma_bounds=self.cfg.rollout.sampling_gamma_bounds,
            time_rho=self.cfg.rollout.time_rho,
            device=device,
        )

        # Group blocks by trajectory so the clean prefix KV cache is computed once per trajectory.
        by_traj: Dict[int, List[TrainingBlockSample]] = defaultdict(list)
        for s in samples:
            by_traj[s.traj_id].append(s)

        total_weight_sum = global_weight_sum
        accum_metrics = {
            "loss_rl": 0.0,
            "loss_cat_kl": 0.0,
            "loss_l2_ref": 0.0,
            "loss_critic": 0.0,
            "delta_x_norm": 0.0,
        }

        all_trainable = list(lora_parameters(self.adapter.model))
        if self.critic is not None:
            all_trainable.extend(list(self.critic.parameters()))

        grad_norm_val = 0.0
        for epoch_idx in range(max(1, int(self.cfg.train.num_epochs))):
            self.optimizer.zero_grad(set_to_none=True)
            reuse_old = (
                epoch_idx == 0
                and self.cfg.lora.ema_decay <= 0.0
                and self.cfg.lora.dropout <= 0.0
            )

            for _, traj_samples in by_traj.items():
                traj_samples.sort(key=lambda x: x.block_idx)
                last_s = traj_samples[-1]
                # Full clean sequence up to the start of the last block (last block itself is noisy, not needed in clean cache).
                full_clean = (
                    torch.cat([last_s.prompt_ids, last_s.prefix_gen_ids], dim=0)
                    if last_s.prefix_gen_ids.numel() > 0
                    else last_s.prompt_ids
                ).to(device=device, dtype=torch.long)

                clean_len = int(full_clean.numel())
                clean_valid = torch.ones(1, clean_len, dtype=torch.bool, device=device)
                p_off = self.adapter.prompt_pos_offset(int(last_s.prompt_ids.numel()))
                clean_pos = (p_off + torch.arange(clean_len, device=device, dtype=torch.long)).unsqueeze(0)
                full_cache = self.adapter.new_cache()

                require_clean_grad = not self.adapter.controller.stream_gated
                self.adapter.encode_clean(
                    token_ids=full_clean.unsqueeze(0),
                    start=0,
                    position_ids=clean_pos,
                    key_valid=clean_valid,
                    cache=full_cache,
                    require_grad=require_clean_grad,
                    active_adapter="policy",
                )

                need_ref = self.current_cat_kl_coef > 0.0 or self.cfg.loss.l2_ref_coef > 0.0
                ref_full_cache: Optional[SigmaKVCache] = None
                if require_clean_grad and need_ref:
                    ref_full_cache = self.adapter.new_cache()
                    with torch.no_grad():
                        self.adapter.encode_clean(
                            token_ids=full_clean.unsqueeze(0),
                            start=0,
                            position_ids=clean_pos,
                            key_valid=clean_valid,
                            cache=ref_full_cache,
                            require_grad=False,
                            active_adapter=None,
                        )

                if require_clean_grad:
                    traj_loss: Optional[torch.Tensor] = None
                    for s in traj_samples:
                        p_len = int(s.prompt_ids.numel() + s.prefix_gen_ids.numel())
                        p_cache = full_cache.slice_prefix(p_len)
                        ref_p_cache = (
                            ref_full_cache.slice_prefix(p_len)
                            if ref_full_cache is not None
                            else None
                        )
                        p_valid = clean_valid[:, :p_len]
                        loss_b, m_b = _compute_block_loss(
                            sample=s,
                            adapter=self.adapter,
                            cfg=self.cfg,
                            prefix_cache=p_cache,
                            prefix_key_valid=p_valid,
                            embedding_matrix=embedding_matrix,
                            gamma_grid=gamma_grid,
                            rng=self.rng,
                            critic=self.critic,
                            weight_norm=total_weight_sum,
                            reuse_policy_as_old=reuse_old,
                            ref_prefix_cache=ref_p_cache,
                            cat_kl_coef_override=self.current_cat_kl_coef,
                        )
                        traj_loss = loss_b if traj_loss is None else (traj_loss + loss_b)
                        for k, v in m_b.items():
                            accum_metrics[k] += v
                    if traj_loss is not None:
                        traj_loss.backward()
                else:
                    for s in traj_samples:
                        p_len = int(s.prompt_ids.numel() + s.prefix_gen_ids.numel())
                        p_cache = full_cache.slice_prefix(p_len)
                        p_valid = clean_valid[:, :p_len]
                        loss_b, m_b = _compute_block_loss(
                            sample=s,
                            adapter=self.adapter,
                            cfg=self.cfg,
                            prefix_cache=p_cache,
                            prefix_key_valid=p_valid,
                            embedding_matrix=embedding_matrix,
                            gamma_grid=gamma_grid,
                            rng=self.rng,
                            critic=self.critic,
                            weight_norm=total_weight_sum,
                            reuse_policy_as_old=reuse_old,
                            ref_prefix_cache=None,
                            cat_kl_coef_override=self.current_cat_kl_coef,
                        )
                        loss_b.backward()
                        for k, v in m_b.items():
                            accum_metrics[k] += v

            all_reduce_sum_grads(all_trainable, device, self.dist_ctx)
            grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                all_trainable, max_norm=float(self.cfg.train.max_grad_norm)
            )
            grad_norm_val = float(grad_norm_tensor.item())
            self.optimizer.step()

        self.scheduler.step()
        num_epochs = max(1, int(self.cfg.train.num_epochs))
        metric_keys = ("loss_rl", "loss_cat_kl", "loss_l2_ref", "loss_critic", "delta_x_norm")
        reduced = all_reduce_sum_vector(
            [accum_metrics[k] / num_epochs for k in metric_keys], device, self.dist_ctx
        )
        out = {k: v for k, v in zip(metric_keys, reduced)}
        out["grad_norm"] = grad_norm_val
        out["did_update"] = 1.0
        return out

    def _optimize_router_step(self, traj_groups: List[List[Any]]) -> Dict[str, float]:
        if self.router is None or self.router_optimizer is None:
            return {
                "router_loss": 0.0,
                "router_entropy": 0.0,
                "avg_block_steps": 0.0,
                "escalate_rate": 0.0,
            }
        self.router.train()
        epochs = max(1, int(self.cfg.adaptive_compute.router_epochs))
        last_stats: Dict[str, float] = {
            "router_loss": 0.0,
            "router_entropy": 0.0,
            "avg_block_steps": 0.0,
            "escalate_rate": 0.0,
        }
        router_params = list(self.router.parameters())
        device = self.adapter.device
        for _ in range(epochs):
            self.router_optimizer.zero_grad(set_to_none=True)
            loss_r, stats_r = (
                compute_router_grpo_loss(
                    router=self.router,
                    traj_groups=traj_groups,
                    cfg=self.cfg.adaptive_compute,
                    device=device,
                )
                if traj_groups
                else (None, last_stats)
            )
            last_stats = stats_r
            has_local = 1.0 if loss_r is not None else 0.0
            has_any = all_reduce_sum_scalar(has_local, device, self.dist_ctx)
            if has_any <= 0.0:
                break
            if loss_r is not None:
                (loss_r / float(self.dist_ctx.world_size)).backward()
            all_reduce_sum_grads(router_params, device, self.dist_ctx)
            torch.nn.utils.clip_grad_norm_(router_params, max_norm=1.0)
            self.router_optimizer.step()
        self.router.eval()
        return last_stats

    def train(self) -> Dict[str, Any]:
        trainable_params, total_params = count_parameters(self.adapter.model)
        if is_main(self.dist_ctx):
            print(
                f"[{self.cfg.name}] Starting training | world={self.dist_ctx.world_size} "
                f"| trainable={trainable_params:,} / total={total_params:,} "
                f"| stream_gated={self.cfg.lora.stream_gated} | branching={self.cfg.branching.enabled} "
                f"| dapo={self.cfg.branching.dynamic_sampling} "
                f"| objective={self.cfg.loss.objective} | cat_kl={self.cfg.loss.cat_kl_coef}"
            )

        wall_start = time.time()
        last_full_eval_time = wall_start
        full_eval_interval_sec = float(self.cfg.eval.full_eval_every_hours) * 3600.0
        device = self.adapter.device

        last_eval_metrics: Optional[Dict[str, Any]] = None
        if self.cfg.eval.run_initial_eval and self.start_step == 0:
            init_mode = str(self.cfg.eval.initial_eval_mode or "fast")
            last_eval_metrics = self._run_eval_and_save_best(
                step=0, wall_time_sec=0.0, mode=init_mode
            )
            if is_main(self.dist_ctx):
                print(
                    f"[{self.cfg.name}] Step 0 {init_mode} eval: pass@1={last_eval_metrics['pass_at_1']:.4f}"
                )

        last_completed_step = self.start_step
        stop_paths = [
            self.output_dir / "STOP",
            Path(self.cfg.storage.runs_root_dir) / "STOP",
        ]

        for step in range(self.start_step + 1, self.cfg.train.total_steps + 1):
            stop_reason = ""
            stop_flag = 0
            if is_main(self.dist_ctx):
                if any(sp.exists() for sp in stop_paths):
                    stop_flag = 1
                    stop_reason = f"STOP file detected at step {last_completed_step}"
                elif (
                    self.cfg.train.max_wall_time_hours > 0.0
                    and (time.time() - wall_start) >= float(self.cfg.train.max_wall_time_hours) * 3600.0
                ):
                    stop_flag = 2
                    stop_reason = (
                        f"Reached max_wall_time_hours={self.cfg.train.max_wall_time_hours:.2f} "
                        f"at step {last_completed_step}"
                    )
            [stop_flag] = broadcast_int_flags([stop_flag], device, self.dist_ctx)
            if stop_flag > 0:
                if is_main(self.dist_ctx):
                    print(f"[{self.cfg.name}] {stop_reason}; exiting gracefully.")
                break

            step_start = time.time()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            # Snapshot / EMA update of old adapter pi_old before rollouts (identical on all ranks).
            sync_old_adapter(self.adapter.model, ema_decay=self.cfg.lora.ema_decay)

            samples, stats, local_mean_r, local_pass = self._collect_step_samples(step - 1)
            local_trajs = max(stats.num_roots + stats.num_branches, 1)
            vec = all_reduce_sum_vector(
                [
                    float(stats.rollout_tokens),
                    float(stats.rollout_blocks),
                    float(stats.rollout_nfe),
                    float(stats.num_roots),
                    float(stats.num_branches),
                    float(stats.active_groups),
                    float(stats.total_groups),
                    float(len(samples)),
                    float(self._last_dapo_attempts),
                    float(self._last_dapo_kept),
                    float(local_mean_r * local_trajs),
                    float(local_pass * local_trajs),
                    float(local_trajs),
                ],
                device,
                self.dist_ctx,
            )
            g_tokens = int(vec[0])
            g_blocks = int(vec[1])
            g_nfe = int(vec[2])
            g_roots = int(vec[3])
            g_branches = int(vec[4])
            g_active_groups = int(vec[5])
            g_total_groups = int(vec[6])
            g_num_train_blocks = int(vec[7])
            g_dapo_attempts = int(vec[8])
            g_dapo_kept = int(vec[9])
            mean_reward = vec[10] / max(vec[12], 1.0)
            pass_rate = vec[11] / max(vec[12], 1.0)

            self.cum_rollout_tokens += g_tokens
            self.cum_rollout_blocks += g_blocks
            self.cum_rollout_nfe += g_nfe

            opt_metrics = self._optimize_step(samples)
            router_metrics = self._optimize_router_step(self._last_router_groups)
            did_update = opt_metrics.get("did_update", 1.0 if g_num_train_blocks > 0 else 0.0) > 0.0
            if did_update:
                self.active_steps += 1
                if self.cfg.lora.eval_ema_decay > 0.0:
                    sync_ema_adapter(
                        self.adapter.model,
                        ema_decay=self.cfg.lora.eval_ema_decay,
                        step_count=self.active_steps,
                    )
                if self.cfg.loss.adaptive_kl:
                    act_kl = float(opt_metrics["loss_cat_kl"])
                    target_kl = max(float(self.cfg.loss.target_kl), 1e-6)
                    rate = max(float(self.cfg.loss.kl_adapt_rate), 1.01)
                    if act_kl > 1.2 * target_kl:
                        self.current_cat_kl_coef = min(
                            float(self.cfg.loss.kl_coef_max), self.current_cat_kl_coef * rate
                        )
                    elif act_kl < 0.8 * target_kl:
                        self.current_cat_kl_coef = max(
                            float(self.cfg.loss.kl_coef_min), self.current_cat_kl_coef / rate
                        )

            step_time = time.time() - step_start
            wall_time = time.time() - wall_start
            vram_gb = (
                torch.cuda.max_memory_allocated() / (1024 ** 3)
                if torch.cuda.is_available()
                else 0.0
            )
            active_frac = g_active_groups / max(g_total_groups, 1)

            if is_main(self.dist_ctx):
                row: Dict[str, Any] = {
                    "step": step,
                    "active_steps": self.active_steps,
                    "world_size": self.dist_ctx.world_size,
                    "wall_time_sec": round(wall_time, 2),
                    "wall_time_hours": round(wall_time / 3600.0, 4),
                    "mean_reward": round(mean_reward, 4),
                    "rollout_pass_rate": round(pass_rate, 4),
                    "active_groups_frac": round(active_frac, 4),
                    "num_train_blocks": g_num_train_blocks,
                    "num_roots": g_roots,
                    "num_branches": g_branches,
                    "loss_rl": round(opt_metrics["loss_rl"], 6),
                    "loss_cat_kl": round(opt_metrics["loss_cat_kl"], 6),
                    "loss_l2_ref": round(opt_metrics["loss_l2_ref"], 6),
                    "loss_critic": round(opt_metrics["loss_critic"], 6),
                    "delta_x_norm": round(opt_metrics["delta_x_norm"], 6),
                    "grad_norm": round(opt_metrics["grad_norm"], 4),
                    "cat_kl_coef": round(self.current_cat_kl_coef, 5),
                    "lr": self.optimizer.param_groups[0]["lr"],
                    "cum_rollout_tokens": self.cum_rollout_tokens,
                    "cum_rollout_blocks": self.cum_rollout_blocks,
                    "cum_rollout_nfe": self.cum_rollout_nfe,
                    "step_time_sec": round(step_time, 2),
                    "vram_peak_gb": round(vram_gb, 2),
                }
                if self.cfg.branching.dynamic_sampling:
                    row["dapo_attempts"] = g_dapo_attempts
                    row["dapo_kept"] = g_dapo_kept
                    row["dapo_keep_rate"] = round(g_dapo_kept / max(g_dapo_attempts, 1), 4)
                if self.router is not None:
                    row["avg_block_steps"] = round(router_metrics.get("avg_block_steps", 0.0), 3)
                    row["escalate_rate"] = round(router_metrics.get("escalate_rate", 0.0), 4)
                    row["router_entropy"] = round(router_metrics.get("router_entropy", 0.0), 4)
                    row["router_loss"] = round(router_metrics.get("router_loss", 0.0), 5)
                with (self.output_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

                if step % max(1, int(self.cfg.train.log_every_steps)) == 0:
                    kl_c_str = f" kl_c={self.current_cat_kl_coef:.3f}" if self.cfg.loss.adaptive_kl else ""
                    r_str = (
                        f" r_steps={router_metrics.get('avg_block_steps', 0.0):.1f}"
                        if self.router is not None
                        else ""
                    )
                    dapo_str = (
                        f" dapo={g_dapo_kept}/{g_dapo_attempts}"
                        if self.cfg.branching.dynamic_sampling
                        else ""
                    )
                    print(
                        f"[{self.cfg.name}] step={step}/{self.cfg.train.total_steps} "
                        f"r={mean_reward:.3f} pass={pass_rate:.3f}{dapo_str} "
                        f"loss_rl={opt_metrics['loss_rl']:.4f} kl={opt_metrics['loss_cat_kl']:.4f}{kl_c_str}{r_str} "
                        f"toks={self.cum_rollout_tokens} dt={step_time:.1f}s"
                    )

            # Rank-0-synchronized periodic evaluation trigger (prevents wall-clock rank skew).
            eval_flag = 0
            if is_main(self.dist_ctx):
                now = time.time()
                due_full_wall = (
                    full_eval_interval_sec > 0 and (now - last_full_eval_time) >= full_eval_interval_sec
                )
                due_full_step = (
                    self.cfg.eval.full_eval_every_steps > 0
                    and step % self.cfg.eval.full_eval_every_steps == 0
                )
                due_fast = (
                    self.cfg.eval.fast_eval_every_steps > 0
                    and step % self.cfg.eval.fast_eval_every_steps == 0
                )
                if due_full_wall or due_full_step:
                    eval_flag = 2
                elif due_fast:
                    eval_flag = 1
            [eval_flag] = broadcast_int_flags([eval_flag], device, self.dist_ctx)

            if eval_flag == 2:
                last_eval_metrics = self._run_eval_and_save_best(
                    step=step, wall_time_sec=time.time() - wall_start, mode="full"
                )
                last_full_eval_time = time.time()
                if is_main(self.dist_ctx):
                    print(
                        f"[{self.cfg.name}] Step {step} FULL eval ({last_eval_metrics['wall_time_hours']:.2f}h): "
                        f"pass@1={last_eval_metrics['pass_at_1']:.4f}"
                    )
            elif eval_flag == 1:
                last_eval_metrics = self._run_eval_and_save_best(
                    step=step, wall_time_sec=time.time() - wall_start, mode="fast"
                )
                if is_main(self.dist_ctx):
                    print(
                        f"[{self.cfg.name}] Step {step} fast eval: "
                        f"pass@1={last_eval_metrics['pass_at_1']:.4f}"
                    )

            # Rolling compact LoRA checkpointing + <10GB disk guard (rank 0 only).
            if (
                self.cfg.storage.save_every_steps > 0
                and step % self.cfg.storage.save_every_steps == 0
            ):
                if is_main(self.dist_ctx):
                    save_lora_checkpoint(
                        self.output_dir / f"ckpt_step_{step:06d}.pt",
                        self.adapter.model,
                        critic=self.critic,
                        include_ema=(self.cfg.lora.eval_ema_decay > 0.0),
                        router=self.router,
                        metadata={
                            "step": step,
                            "active_steps": self.active_steps,
                            "best_pass_at_1": self.best_pass_at_1,
                            "best_full_pass_at_1": self.best_full_pass_at_1,
                            "cum_rollout_tokens": self.cum_rollout_tokens,
                            "cum_rollout_blocks": self.cum_rollout_blocks,
                            "cum_rollout_nfe": self.cum_rollout_nfe,
                            "cat_kl_coef": self.current_cat_kl_coef,
                        },
                    )
                    _prune_run_checkpoints(
                        self.output_dir, max_keep=int(self.cfg.storage.max_checkpoints_to_keep)
                    )
                    enforce_disk_budget(
                        Path(self.cfg.storage.runs_root_dir),
                        max_total_gb=float(self.cfg.storage.max_total_runs_gb),
                    )
                barrier(self.dist_ctx)
            last_completed_step = step

        # Final save & eval at completion (or graceful STOP).
        if (
            self.cfg.eval.full_eval_num_samples > 0
            and (last_eval_metrics is None or last_eval_metrics.get("step") != last_completed_step)
        ):
            last_eval_metrics = self._run_eval_and_save_best(
                step=last_completed_step,
                wall_time_sec=time.time() - wall_start,
                mode="full",
            )
            if is_main(self.dist_ctx):
                print(
                    f"[{self.cfg.name}] Final eval: pass@1={last_eval_metrics['pass_at_1']:.4f}"
                )

        if is_main(self.dist_ctx):
            final_source = (
                "ema" if (self.cfg.lora.eval_ema_decay > 0.0 and self.active_steps > 0) else "policy"
            )
            save_lora_checkpoint(
                self.output_dir / "final_adapter.pt",
                self.adapter.model,
                critic=self.critic,
                source=final_source,
                router=self.router,
                metadata={
                    "step": last_completed_step,
                    "active_steps": self.active_steps,
                    "best_pass_at_1": self.best_pass_at_1,
                    "best_full_pass_at_1": self.best_full_pass_at_1,
                    "cum_rollout_tokens": self.cum_rollout_tokens,
                    "cum_rollout_blocks": self.cum_rollout_blocks,
                    "cum_rollout_nfe": self.cum_rollout_nfe,
                    "cat_kl_coef": self.current_cat_kl_coef,
                    "eval_adapter": final_source,
                },
            )
            enforce_disk_budget(
                Path(self.cfg.storage.runs_root_dir),
                max_total_gb=float(self.cfg.storage.max_total_runs_gb),
            )
        barrier(self.dist_ctx)
        return {
            "final_step": last_completed_step,
            "best_pass_at_1": self.best_pass_at_1,
            "last_eval": last_eval_metrics,
            "cum_rollout_tokens": self.cum_rollout_tokens,
        }
