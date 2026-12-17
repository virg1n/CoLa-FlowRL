"""Batched block-diffusion rollout and KV-shared block branching engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from .adaptive_compute import (
    AdaptiveBlockComputePolicy,
    RouterDecision,
    extract_draft_block_features,
    extract_prefix_kv_features,
)
from .config import BranchingConfig, RolloutConfig
from .critic import ContextualBlockCritic, compute_critic_branch_scores
from .flung_adapter import (
    FLUNG_EPS_MIN,
    FLUNG_FLOW_RESIDUAL_SCALE,
    FLUNG_SDE_GAMMA,
)
from .losses import build_post_eos_mask
from .sigma_adapter import SigmaAdapter, SigmaKVCache


@dataclass
class DenoiseStepRecord:
    step_idx: int
    gamma: float
    z: torch.Tensor  # [L, D] on CPU (bfloat16)
    x_selfcond: Optional[torch.Tensor]  # [L, D] on CPU (bfloat16) or None
    t_ref: Optional[float] = None


@dataclass
class BlockRecord:
    block_idx: int
    token_ids: torch.Tensor  # [L] on CPU (long)
    valid_mask: torch.Tensor  # [L] on CPU (float32), 0 after first stop token
    mid_entropy: float
    critic_q: Optional[float] = None
    step_records: List[DenoiseStepRecord] = field(default_factory=list)
    router_decision: Optional[RouterDecision] = None


@dataclass
class Trajectory:
    prompt_ids: torch.Tensor  # [P] on CPU (long)
    gen_ids: torch.Tensor  # [G_len] on CPU (long), trimmed at first stop token if stopped
    blocks: List[BlockRecord]
    reward: float = 0.0
    is_correct: bool = False
    has_format: bool = False
    parsed_answer: Optional[str] = None
    text: str = ""
    total_nfe: int = 0
    stopped_by_eos: bool = False

    @property
    def num_blocks(self) -> int:
        return len(self.blocks)

    @property
    def num_gen_tokens(self) -> int:
        return int(self.gen_ids.numel())


@dataclass
class TrainingBlockSample:
    """One training unit (block b inside a root or branched trajectory)."""

    traj_id: int
    prompt_ids: torch.Tensor  # [P] CPU
    prefix_gen_ids: torch.Tensor  # [b * L] CPU (clean committed blocks before block b)
    block_token_ids: torch.Tensor  # [L] CPU
    valid_mask: torch.Tensor  # [L] CPU
    block_idx: int
    advantage: float
    sample_weight: float
    reward: float  # binary/scalar trajectory outcome for optional critic training
    step_records: List[DenoiseStepRecord]
    is_branch: bool = False
    group_id: int = 0
    is_finished_eos: bool = False
    traj_len: int = 0


@dataclass
class RolloutBatchStats:
    rollout_tokens: int = 0
    rollout_blocks: int = 0
    rollout_nfe: int = 0
    num_roots: int = 0
    num_branches: int = 0
    active_groups: int = 0
    total_groups: int = 0


def normalize_group_advantages(
    rewards: Sequence[float],
    mode: str = "centered",
) -> Tuple[List[float], bool]:
    """Compute exact zero-sum group-relative advantages in [-1, 1].

    Preserving exact zero-sum (sum_i A_i == 0) prevents negative-gradient collapse
    on low pass-rate groups (e.g. 1/8 winners), and flooring the scale at 0.5 prevents
    tiny format-only reward differences from being amplified to +1.0.
    """
    n = len(rewards)
    if n == 0:
        return [], False
    r_min = min(rewards)
    r_max = max(rewards)
    if r_max - r_min < 1e-6:
        return [0.0] * n, False

    mean_r = sum(rewards) / n
    diffs = [r - mean_r for r in rewards]
    max_abs = max(abs(d) for d in diffs)
    if max_abs < 1e-6:
        return [0.0] * n, False

    if mode == "centered":
        scale = max(0.5, max_abs)
        return [d / scale for d in diffs], True
    if mode in ("grpo_balanced", "grpo_clipped"):
        var = sum(d * d for d in diffs) / max(n, 1)
        std = math.sqrt(var)
        if std < 1e-6:
            return [0.0] * n, False
        z = [d / std for d in diffs]
        z_scale = max(1.0, max(abs(v) for v in z))
        return [v / z_scale for v in z], True
    raise ValueError(f"Unknown advantage_mode '{mode}'")


def _resolve_sampler_contract(
    adapter: SigmaAdapter,
    cfg: RolloutConfig,
    for_eval: bool = False,
) -> Tuple[int, str, float, float, str]:
    if adapter.is_phased_dmd:
        steps = int(adapter.native_nfe or cfg.steps)
        sampler = "fresh_x0"
        guidance = 1.0
        score_temp = 1.0
        last_step = cfg.eval_last_step_sampling if for_eval else cfg.last_step_sampling
        return steps, sampler, guidance, score_temp, last_step

    steps = int((cfg.eval_steps if for_eval and cfg.eval_steps is not None else cfg.steps))
    sampler = cfg.sampler
    guidance = float(
        cfg.eval_guidance_scale
        if for_eval and cfg.eval_guidance_scale is not None
        else cfg.guidance_scale
    )
    score_temp = float(
        cfg.eval_score_temp
        if for_eval and cfg.eval_score_temp is not None
        else cfg.score_temp
    )
    last_step = cfg.eval_last_step_sampling if for_eval else cfg.last_step_sampling
    return steps, sampler, guidance, score_temp, last_step


def _trim_after_first_stop(
    token_ids_1d: torch.Tensor,
    stop_token_ids: Sequence[int],
) -> Tuple[torch.Tensor, bool]:
    if not stop_token_ids or token_ids_1d.numel() == 0:
        return token_ids_1d, False
    stop_set = set(int(s) for s in stop_token_ids)
    tokens = token_ids_1d.tolist()
    for idx, tok in enumerate(tokens):
        if int(tok) in stop_set:
            return token_ids_1d[: idx + 1], True
    return token_ids_1d, False


def _row_noise(
    seeds: Sequence[int],
    block_idx: int,
    step: Optional[int],
    block: int,
    ed: int,
    device: torch.device,
) -> torch.Tensor:
    """Per-row deterministic Gaussian noise keyed by (row_seed, block_idx, step)."""
    zs: List[torch.Tensor] = []
    extra = 0 if step is None else (int(step) + 1) * 104729
    for s in seeds:
        g = torch.Generator(device=device)
        g.manual_seed((int(s) * 1000003 + int(block_idx) * 7919 + extra + 17) % (2 ** 63 - 1))
        zs.append(torch.randn(block, ed, device=device, dtype=torch.float64, generator=g))
    return torch.stack(zs, dim=0)


def _denoise_subbatch(
    adapter: SigmaAdapter,
    z: torch.Tensor,
    cache: SigmaKVCache,
    key_valid: torch.Tensor,
    block_position_ids: torch.Tensor,
    embedding_matrix: torch.Tensor,
    gamma_grid: torch.Tensor,
    steps: int,
    sampler: str,
    guidance_scale: float,
    score_temp: float,
    active_adapter: str,
    row_seeds: Optional[Sequence[int]],
    block_idx: int,
    block_len: int,
    record_steps: bool,
    critic: Optional[ContextualBlockCritic],
    generator: Optional[torch.Generator],
    return_last_hidden: bool = False,
    seed_salt: int = 0,
    row_score_temps: Optional[torch.Tensor] = None,
) -> Tuple[
    torch.Tensor,
    List[float],
    List[float],
    List[Optional[float]],
    List[List[DenoiseStepRecord]],
    List[int],
    Optional[torch.Tensor],
]:
    """Run the denoising loop for a sub-batch sharing a step budget `steps`."""
    device = adapter.device
    cur = int(z.shape[0])
    mid_step_idx = steps // 2
    x_selfcond: Optional[torch.Tensor] = None
    step_records_per_row: List[List[DenoiseStepRecord]] = [[] for _ in range(cur)]
    mid_entropies = [0.0] * cur
    final_entropies = [0.0] * cur
    critic_qs: List[Optional[float]] = [None] * cur
    nfe_per_row = [0] * cur
    final_logits: Optional[torch.Tensor] = None
    last_hidden: Optional[torch.Tensor] = None

    for i in range(steps + 1):
        gamma_t = gamma_grid[i : i + 1]
        want_hidden = (critic is not None and i == mid_step_idx) or (
            return_last_hidden and i == steps
        )
        out = adapter.denoise_block(
            z=z,
            gamma_t=gamma_t,
            cache=cache,
            key_valid=key_valid,
            block_position_ids=block_position_ids,
            embedding_matrix=embedding_matrix,
            x_selfcond=x_selfcond,
            guidance_scale=guidance_scale,
            active_adapter=active_adapter,  # type: ignore[arg-type]
            compute_mean=(i < steps),
            return_hidden=want_hidden,
            check_finite=True,
        )
        for r_idx in range(cur):
            nfe_per_row[r_idx] += out.nfe

        if record_steps:
            # Store cached z and self-cond in float32 (not bf16) so the Bayes output prior
            # `(alpha / sigma_sq) * z @ E^T` does not suffer quantization error at low noise.
            z_cpu = z.detach().to(dtype=torch.float32, device="cpu")
            sc_cpu = (
                x_selfcond.detach().to(dtype=torch.float32, device="cpu")
                if x_selfcond is not None
                else None
            )
            g_val = float(gamma_t.item())
            for r_idx in range(cur):
                step_records_per_row[r_idx].append(
                    DenoiseStepRecord(
                        step_idx=i,
                        gamma=g_val,
                        z=z_cpu[r_idx],
                        x_selfcond=sc_cpu[r_idx] if sc_cpu is not None else None,
                    )
                )

        if i == mid_step_idx:
            log_p = F.log_softmax(out.logits.float(), dim=-1)
            ent = -(log_p.exp() * log_p).sum(dim=-1).mean(dim=-1)
            for r_idx in range(cur):
                mid_entropies[r_idx] = float(ent[r_idx].item())
            if critic is not None and out.hidden is not None:
                q_pred = critic(out.hidden, gamma_t)
                for r_idx in range(cur):
                    critic_qs[r_idx] = float(q_pred[r_idx].item())

        if i == steps:
            log_pf = F.log_softmax(out.logits.float(), dim=-1)
            ent_f = -(log_pf.exp() * log_pf).sum(dim=-1).mean(dim=-1)
            for r_idx in range(cur):
                final_entropies[r_idx] = float(ent_f[r_idx].item())
            final_logits = out.logits
            if return_last_hidden and out.hidden is not None:
                last_hidden = out.hidden.detach()
            break

        x_selfcond = out.cond_mean.detach().float()
        alpha_sq_t = torch.sigmoid(-gamma_t)
        sigma_t = torch.sigmoid(gamma_t).sqrt()
        alpha_t = alpha_sq_t.sqrt()
        x64 = out.x_guided.double()
        epsilon = (z - alpha_t * x64) / sigma_t.clamp(min=1e-8)
        if row_score_temps is not None:
            epsilon = epsilon / row_score_temps.to(device=z.device, dtype=torch.float64)
            x64 = (z - sigma_t * epsilon) / alpha_t.clamp(min=1e-8)
        elif score_temp != 1.0:
            epsilon = epsilon / float(score_temp)
            x64 = (z - sigma_t * epsilon) / alpha_t.clamp(min=1e-8)

        gamma_s = gamma_grid[i + 1 : i + 2]
        alpha_sq_s = torch.sigmoid(-gamma_s)
        alpha_s = alpha_sq_s.sqrt()
        sigma_s = torch.sigmoid(gamma_s).sqrt()

        if sampler == "ddpm":
            c = -torch.expm1(gamma_s - gamma_t)
            if row_seeds is not None:
                noise = _row_noise(
                    [int(s) + seed_salt for s in row_seeds],
                    block_idx,
                    i,
                    block_len,
                    adapter.config.embed_dim,
                    device,
                )
            else:
                noise = torch.randn(z.shape, device=device, dtype=z.dtype, generator=generator)
            z = (
                (1.0 - c) * (alpha_sq_s / alpha_sq_t).sqrt() * z
                + c * alpha_s * x64
                + (c * (1.0 - alpha_sq_s)).clamp(min=0.0).sqrt() * noise
            )
        elif sampler == "fresh_x0":
            if row_seeds is not None:
                noise = _row_noise(
                    [int(s) + seed_salt for s in row_seeds],
                    block_idx,
                    i,
                    block_len,
                    adapter.config.embed_dim,
                    device,
                )
            else:
                noise = torch.randn(z.shape, device=device, dtype=z.dtype, generator=generator)
            z = alpha_s * x64 + sigma_s * noise
        else:  # ddim
            z = alpha_s * x64 + sigma_s * epsilon

    assert final_logits is not None
    return (
        final_logits,
        mid_entropies,
        final_entropies,
        critic_qs,
        step_records_per_row,
        nfe_per_row,
        last_hidden,
    )


def _sample_top_p_logits(
    logits: torch.Tensor,
    temp: float,
    top_p: float,
    row_seeds: Optional[Sequence[int]],
    alive: Sequence[int],
    block_idx: int,
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    """Nucleus (top-p) + temperature readout sampling with deterministic per-row seeding."""
    cur, block, _ = logits.shape
    device = logits.device
    scaled = logits.float() / max(float(temp), 1e-5)
    probs = F.softmax(scaled, dim=-1)

    if 0.0 < float(top_p) < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = (cum_probs - sorted_probs) > float(top_p)
        remove[..., 0] = False  # Always retain top-1 token
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)

    if row_seeds is not None:
        tok_rows = []
        for r_idx, orig in enumerate(alive):
            g_tok = torch.Generator(device=device)
            g_tok.manual_seed(
                (int(row_seeds[orig]) * 1000003 + block_idx * 7919 + 99991) % (2 ** 63 - 1)
            )
            tok_rows.append(torch.multinomial(probs[r_idx], 1, generator=g_tok).squeeze(-1))
        return torch.stack(tok_rows, dim=0)

    return torch.multinomial(
        probs.reshape(-1, probs.shape[-1]), 1, generator=generator
    ).reshape(cur, block)


@torch.no_grad()
def rollout_from_cache(
    adapter: SigmaAdapter,
    prompt_ids_list: List[torch.Tensor],
    initial_cache: SigmaKVCache,
    initial_key_valid: torch.Tensor,
    prompt_lengths: torch.Tensor,
    rollout_cfg: RolloutConfig,
    start_gen_offset: int = 0,
    max_new_tokens: Optional[int] = None,
    active_adapter: str = "old",
    generator: Optional[torch.Generator] = None,
    row_seeds: Optional[Sequence[int]] = None,
    critic: Optional[ContextualBlockCritic] = None,
    for_eval: bool = False,
    cache_step_records: Optional[bool] = None,
    adaptive_router: Optional[AdaptiveBlockComputePolicy] = None,
    row_score_temps: Optional[Sequence[float]] = None,
) -> Tuple[List[Trajectory], int, int]:
    """Run batched block-diffusion sampling with per-row seeding and dynamic EOS compaction."""
    device = adapter.device
    b = len(prompt_ids_list)
    if b == 0:
        return [], 0, 0
    if row_seeds is not None and len(row_seeds) != b:
        raise ValueError(f"Expected {b} row_seeds, got {len(row_seeds)}")
    if row_score_temps is not None and len(row_score_temps) != b:
        raise ValueError(f"Expected {b} row_score_temps, got {len(row_score_temps)}")

    steps, sampler, guidance_scale, score_temp, last_step_sampling = _resolve_sampler_contract(
        adapter, rollout_cfg, for_eval=for_eval
    )
    if getattr(adapter, "model_family", "sigma") == "flung":
        return _rollout_flung_from_cache(
            adapter=adapter,
            prompt_ids_list=prompt_ids_list,
            initial_cache=initial_cache,
            initial_key_valid=initial_key_valid,
            prompt_lengths=prompt_lengths,
            rollout_cfg=rollout_cfg,
            steps=steps,
            score_temp=score_temp,
            last_step_sampling=last_step_sampling,
            start_gen_offset=start_gen_offset,
            max_new_tokens=max_new_tokens,
            active_adapter=active_adapter,
            generator=generator,
            row_seeds=row_seeds,
            critic=critic,
            for_eval=for_eval,
            cache_step_records=cache_step_records,
            row_score_temps=row_score_temps,
        )
    row_temps_tensor: Optional[torch.Tensor] = None
    if (not for_eval) and (row_score_temps is not None) and (not adapter.is_phased_dmd):
        row_temps_tensor = torch.tensor(
            [float(t) for t in row_score_temps], device=device, dtype=torch.float64
        ).view(b, 1, 1)
    block = int(rollout_cfg.block_length)
    max_tokens = int(max_new_tokens if max_new_tokens is not None else rollout_cfg.max_new_tokens)
    remaining_tokens = max(0, max_tokens - start_gen_offset)
    if remaining_tokens == 0:
        empty = [
            Trajectory(prompt_ids=p.cpu(), gen_ids=torch.empty(0, dtype=torch.long), blocks=[])
            for p in prompt_ids_list
        ]
        return empty, 0, 0

    num_blocks = math.ceil(remaining_tokens / block)
    record_steps = rollout_cfg.cache_step_records if cache_step_records is None else cache_step_records

    gamma_grid_by_steps: Dict[int, torch.Tensor] = {}

    def _get_grid(s_val: int) -> torch.Tensor:
        if s_val not in gamma_grid_by_steps:
            gamma_grid_by_steps[s_val] = adapter.get_gamma_grid(
                steps=s_val,
                time_schedule=rollout_cfg.time_schedule,
                sampling_gamma_bounds=rollout_cfg.sampling_gamma_bounds,
                time_rho=rollout_cfg.time_rho,
                device=device,
            )
        return gamma_grid_by_steps[s_val]

    gamma_grid = _get_grid(steps)
    embedding_matrix = adapter.embedding_matrix()

    cache = initial_cache.clone()
    key_valid = initial_key_valid.to(device=device, dtype=torch.bool)
    cur_prompt_lengths = prompt_lengths.to(device=device, dtype=torch.long)
    alive = list(range(b))
    finished = [False] * b

    per_seq_blocks: List[List[BlockRecord]] = [[] for _ in range(b)]
    per_seq_nfe = [0] * b
    prev_mid_ent = [0.0] * b
    prev_final_ent = [0.0] * b
    prev_step_norm = [0.5] * b
    total_nfe = 0
    total_tokens = 0
    cur_generated = 0

    for block_offset in range(num_blocks):
        if not alive:
            break

        cur = len(alive)
        block_idx = (start_gen_offset // block) + block_offset
        block_position_ids = (
            cur_prompt_lengths[:, None]
            + start_gen_offset
            + cur_generated
            + torch.arange(block, device=device, dtype=torch.long)[None, :]
        )

        if row_seeds is not None:
            z = _row_noise(
                [row_seeds[orig] for orig in alive],
                block_idx,
                None,
                block,
                adapter.config.embed_dim,
                device,
            )
        else:
            z = torch.randn(
                cur,
                block,
                adapter.config.embed_dim,
                device=device,
                dtype=torch.float64,
                generator=generator,
            )

        decisions_for_cur: List[Optional[RouterDecision]] = [None] * cur
        alive_seeds = [row_seeds[orig] for orig in alive] if row_seeds is not None else None

        if adaptive_router is None:
            (
                final_logits,
                mid_entropies,
                final_entropies,
                critic_qs,
                step_records_per_row,
                nfe_per_row,
                _,
            ) = _denoise_subbatch(
                adapter=adapter,
                z=z,
                cache=cache,
                key_valid=key_valid,
                block_position_ids=block_position_ids,
                embedding_matrix=embedding_matrix,
                gamma_grid=gamma_grid,
                steps=steps,
                sampler=sampler,
                guidance_scale=guidance_scale,
                score_temp=score_temp,
                active_adapter=active_adapter,
                row_seeds=alive_seeds,
                block_idx=block_idx,
                block_len=block,
                record_steps=record_steps,
                critic=critic,
                generator=generator,
                row_score_temps=row_temps_tensor,
            )
        elif adaptive_router.mode == "adastep":
            feats = extract_prefix_kv_features(
                cache=cache,
                key_valid=key_valid,
                block_idx=block_idx,
                prev_mid_ent=[prev_mid_ent[o] for o in alive],
                prev_final_ent=[prev_final_ent[o] for o in alive],
                prev_step_norm=[prev_step_norm[o] for o in alive],
            )
            r_logits = adaptive_router(feats)
            r_dist = Categorical(logits=r_logits)
            if for_eval:
                actions_t = r_logits.argmax(dim=-1)
            elif generator is not None:
                actions_t = torch.multinomial(r_dist.probs, 1, generator=generator).squeeze(-1)
            else:
                actions_t = r_dist.sample()
            log_probs_t = r_dist.log_prob(actions_t)
            chosen_actions = [int(actions_t[r].item()) for r in range(cur)]
            chosen_steps = [adaptive_router.step_choices[a] for a in chosen_actions]

            final_logits_slots: List[Optional[torch.Tensor]] = [None] * cur
            mid_entropies = [0.0] * cur
            final_entropies = [0.0] * cur
            critic_qs = [None] * cur
            step_records_per_row = [[] for _ in range(cur)]
            nfe_per_row = [0] * cur

            for s_val in sorted(set(chosen_steps)):
                sub_idx = [r for r, cs in enumerate(chosen_steps) if cs == s_val]
                idx_t = torch.tensor(sub_idx, device=device, dtype=torch.long)
                sub_seeds = [alive_seeds[r] for r in sub_idx] if alive_seeds is not None else None
                (
                    sub_logits,
                    sub_mid,
                    sub_fin,
                    sub_q,
                    sub_recs,
                    sub_nfe,
                    _,
                ) = _denoise_subbatch(
                    adapter=adapter,
                    z=z.index_select(0, idx_t),
                    cache=cache.select_batch(idx_t),
                    key_valid=key_valid.index_select(0, idx_t),
                    block_position_ids=block_position_ids.index_select(0, idx_t),
                    embedding_matrix=embedding_matrix,
                    gamma_grid=_get_grid(s_val),
                    steps=s_val,
                    sampler=sampler,
                    guidance_scale=guidance_scale,
                    score_temp=score_temp,
                    active_adapter=active_adapter,
                    row_seeds=sub_seeds,
                    block_idx=block_idx,
                    block_len=block,
                    record_steps=record_steps,
                    critic=critic,
                    generator=generator,
                    row_score_temps=(
                        row_temps_tensor.index_select(0, idx_t)
                        if row_temps_tensor is not None
                        else None
                    ),
                )
                for k_i, r in enumerate(sub_idx):
                    final_logits_slots[r] = sub_logits[k_i]
                    mid_entropies[r] = sub_mid[k_i]
                    final_entropies[r] = sub_fin[k_i]
                    critic_qs[r] = sub_q[k_i]
                    step_records_per_row[r] = sub_recs[k_i]
                    nfe_per_row[r] = sub_nfe[k_i]

            final_logits = torch.stack([t for t in final_logits_slots if t is not None], dim=0)
            for r in range(cur):
                decisions_for_cur[r] = RouterDecision(
                    features=feats[r].detach().cpu(),
                    action=chosen_actions[r],
                    log_prob=float(log_probs_t[r].item()),
                    steps_used=chosen_steps[r],
                    escalated=False,
                )
        elif adaptive_router.mode == "draft_escalate":
            d_steps = adaptive_router.draft_steps
            e_steps = adaptive_router.escalate_steps
            (
                final_logits,
                mid_entropies,
                final_entropies,
                critic_qs,
                step_records_per_row,
                nfe_per_row,
                draft_hidden,
            ) = _denoise_subbatch(
                adapter=adapter,
                z=z,
                cache=cache,
                key_valid=key_valid,
                block_position_ids=block_position_ids,
                embedding_matrix=embedding_matrix,
                gamma_grid=_get_grid(d_steps),
                steps=d_steps,
                sampler=sampler,
                guidance_scale=guidance_scale,
                score_temp=score_temp,
                active_adapter=active_adapter,
                row_seeds=alive_seeds,
                block_idx=block_idx,
                block_len=block,
                record_steps=record_steps,
                critic=critic,
                generator=generator,
                return_last_hidden=True,
                row_score_temps=row_temps_tensor,
            )
            assert draft_hidden is not None
            draft_tokens = final_logits.argmax(dim=-1)
            draft_valid = build_post_eos_mask(draft_tokens, adapter.stop_token_ids)
            feats = extract_draft_block_features(
                draft_hidden=draft_hidden,
                draft_logits=final_logits,
                valid_mask=draft_valid,
                block_idx=block_idx,
                draft_mid_ent=mid_entropies,
            )
            r_logits = adaptive_router(feats)
            r_dist = Categorical(logits=r_logits)
            if for_eval:
                actions_t = r_logits.argmax(dim=-1)
            elif generator is not None:
                actions_t = torch.multinomial(r_dist.probs, 1, generator=generator).squeeze(-1)
            else:
                actions_t = r_dist.sample()
            log_probs_t = r_dist.log_prob(actions_t)
            chosen_actions = [int(actions_t[r].item()) for r in range(cur)]
            esc_rows = [r for r, act in enumerate(chosen_actions) if act == 1]

            if esc_rows:
                idx_t = torch.tensor(esc_rows, device=device, dtype=torch.long)
                if alive_seeds is not None:
                    esc_seeds = [alive_seeds[r] for r in esc_rows]
                    z_esc = _row_noise(
                        [int(s) + 77777 for s in esc_seeds],
                        block_idx,
                        None,
                        block,
                        adapter.config.embed_dim,
                        device,
                    )
                else:
                    esc_seeds = None
                    z_esc = torch.randn(
                        len(esc_rows),
                        block,
                        adapter.config.embed_dim,
                        device=device,
                        dtype=torch.float64,
                        generator=generator,
                    )
                (
                    esc_logits,
                    esc_mid,
                    esc_fin,
                    esc_q,
                    esc_recs,
                    esc_nfe,
                    _,
                ) = _denoise_subbatch(
                    adapter=adapter,
                    z=z_esc,
                    cache=cache.select_batch(idx_t),
                    key_valid=key_valid.index_select(0, idx_t),
                    block_position_ids=block_position_ids.index_select(0, idx_t),
                    embedding_matrix=embedding_matrix,
                    gamma_grid=_get_grid(e_steps),
                    steps=e_steps,
                    sampler=sampler,
                    guidance_scale=guidance_scale,
                    score_temp=score_temp,
                    active_adapter=active_adapter,
                    row_seeds=esc_seeds,
                    block_idx=block_idx,
                    block_len=block,
                    record_steps=record_steps,
                    critic=critic,
                    generator=generator,
                    seed_salt=77777,
                    row_score_temps=(
                        row_temps_tensor.index_select(0, idx_t)
                        if row_temps_tensor is not None
                        else None
                    ),
                )
                final_logits = final_logits.clone()
                for k_i, r in enumerate(esc_rows):
                    final_logits[r] = esc_logits[k_i]
                    mid_entropies[r] = esc_mid[k_i]
                    final_entropies[r] = esc_fin[k_i]
                    if esc_q[k_i] is not None:
                        critic_qs[r] = esc_q[k_i]
                    step_records_per_row[r] = esc_recs[k_i]
                    nfe_per_row[r] += esc_nfe[k_i]

            for r in range(cur):
                act = chosen_actions[r]
                decisions_for_cur[r] = RouterDecision(
                    features=feats[r].detach().cpu(),
                    action=act,
                    log_prob=float(log_probs_t[r].item()),
                    steps_used=(d_steps if act == 0 else d_steps + e_steps),
                    escalated=(act == 1),
                )
        else:
            raise ValueError(f"Unknown adaptive_router.mode '{adaptive_router.mode}'")

        for r_idx, orig in enumerate(alive):
            per_seq_nfe[orig] += nfe_per_row[r_idx]
            total_nfe += nfe_per_row[r_idx]

        assert final_logits is not None
        if last_step_sampling in ("softmax", "top_p"):
            r_temp = float(rollout_cfg.last_step_temp) if not for_eval else 1.0
            r_top_p = (
                float(rollout_cfg.last_step_top_p)
                if (last_step_sampling == "top_p" and not for_eval)
                else 1.0
            )
            token_ids = _sample_top_p_logits(
                logits=final_logits,
                temp=r_temp,
                top_p=r_top_p,
                row_seeds=row_seeds,
                alive=alive,
                block_idx=block_idx,
                generator=generator,
            )
        else:
            token_ids = final_logits.argmax(dim=-1)

        valid_masks = build_post_eos_mask(token_ids, adapter.stop_token_ids)
        token_ids_cpu = token_ids.detach().cpu()
        valid_masks_cpu = valid_masks.detach().cpu()

        s_min = min(adaptive_router.step_choices) if (adaptive_router is not None and adaptive_router.step_choices) else 8
        s_max = max(adaptive_router.step_choices) if (adaptive_router is not None and adaptive_router.step_choices) else 32
        s_span = max(s_max - s_min, 1)

        for r_idx, orig in enumerate(alive):
            dec = decisions_for_cur[r_idx]
            per_seq_blocks[orig].append(
                BlockRecord(
                    block_idx=block_idx,
                    token_ids=token_ids_cpu[r_idx],
                    valid_mask=valid_masks_cpu[r_idx],
                    mid_entropy=mid_entropies[r_idx],
                    critic_q=critic_qs[r_idx],
                    step_records=step_records_per_row[r_idx],
                    router_decision=dec,
                )
            )
            prev_mid_ent[orig] = mid_entropies[r_idx]
            prev_final_ent[orig] = final_entropies[r_idx]
            if dec is not None:
                prev_step_norm[orig] = (dec.steps_used - s_min) / s_span

            valid_count = int(valid_masks_cpu[r_idx].sum().item())
            total_tokens += valid_count
            if valid_count < block or any(
                int(t) in adapter.stop_token_ids for t in token_ids_cpu[r_idx].tolist()
            ):
                finished[orig] = True

        cur_generated += block
        if block_offset + 1 >= num_blocks:
            break

        keep = [r_idx for r_idx, orig in enumerate(alive) if not finished[orig]]
        if not keep:
            break

        if len(keep) < cur:
            idx_tensor = torch.tensor(keep, device=device, dtype=torch.long)
            cache = cache.select_batch(idx_tensor)
            key_valid = key_valid.index_select(0, idx_tensor)
            cur_prompt_lengths = cur_prompt_lengths.index_select(0, idx_tensor)
            block_position_ids = block_position_ids.index_select(0, idx_tensor)
            token_ids = token_ids.index_select(0, idx_tensor)
            if row_temps_tensor is not None:
                row_temps_tensor = row_temps_tensor.index_select(0, idx_tensor)
            alive = [alive[r_idx] for r_idx in keep]

        new_valid = torch.ones(len(alive), block, dtype=torch.bool, device=device)
        key_valid = torch.cat([key_valid, new_valid], dim=1)
        context_len = cache.seq_length()
        adapter.encode_clean(
            token_ids=token_ids,
            start=context_len,
            position_ids=block_position_ids,
            key_valid=key_valid,
            cache=cache,
            require_grad=False,
            active_adapter=active_adapter,  # type: ignore[arg-type]
        )

    trajectories: List[Trajectory] = []
    for idx in range(b):
        if per_seq_blocks[idx]:
            raw_gen = torch.cat([blk.token_ids for blk in per_seq_blocks[idx]], dim=0)
            trimmed_gen, stopped = _trim_after_first_stop(raw_gen, adapter.stop_token_ids)
            if trimmed_gen.numel() > remaining_tokens:
                trimmed_gen = trimmed_gen[:remaining_tokens]
        else:
            trimmed_gen = torch.empty(0, dtype=torch.long)
            stopped = False
        trajectories.append(
            Trajectory(
                prompt_ids=prompt_ids_list[idx].cpu(),
                gen_ids=trimmed_gen,
                blocks=per_seq_blocks[idx],
                total_nfe=per_seq_nfe[idx],
                stopped_by_eos=stopped,
            )
        )
    return trajectories, total_tokens, total_nfe


@torch.no_grad()
def _rollout_flung_from_cache(
    adapter: Any,
    prompt_ids_list: List[torch.Tensor],
    initial_cache: SigmaKVCache,
    initial_key_valid: torch.Tensor,
    prompt_lengths: torch.Tensor,
    rollout_cfg: RolloutConfig,
    steps: int,
    score_temp: float,
    last_step_sampling: str,
    start_gen_offset: int = 0,
    max_new_tokens: Optional[int] = None,
    active_adapter: str = "old",
    generator: Optional[torch.Generator] = None,
    row_seeds: Optional[Sequence[int]] = None,
    critic: Optional[ContextualBlockCritic] = None,
    for_eval: bool = False,
    cache_step_records: Optional[bool] = None,
    row_score_temps: Optional[Sequence[float]] = None,
) -> Tuple[List[Trajectory], int, int]:
    """Batched FLUNG semi-AR flow-map sampling with SDE backtrack, early stop, and EOS compaction."""
    device = adapter.device
    b = len(prompt_ids_list)
    block = int(getattr(adapter, "block_size", rollout_cfg.block_length))
    max_tokens = int(max_new_tokens if max_new_tokens is not None else rollout_cfg.max_new_tokens)
    remaining_tokens = max(0, max_tokens - start_gen_offset)
    if remaining_tokens == 0 or b == 0:
        empty = [
            Trajectory(prompt_ids=p.cpu(), gen_ids=torch.empty(0, dtype=torch.long), blocks=[])
            for p in prompt_ids_list
        ]
        return empty, 0, 0

    record_steps = rollout_cfg.cache_step_records if cache_step_records is None else cache_step_records
    eff_top_p = float(
        rollout_cfg.eval_top_p
        if for_eval and rollout_cfg.eval_top_p is not None
        else rollout_cfg.top_p
    )
    stable_stop = int(getattr(rollout_cfg, "stable_stop", 0) or 0)
    ed = int(adapter.config.embed_dim)
    ts = adapter.get_gamma_grid(steps=steps, device=device)

    row_temps_tensor: Optional[torch.Tensor] = None
    if (not for_eval) and (row_score_temps is not None):
        row_temps_tensor = torch.tensor(
            [float(t) for t in row_score_temps], device=device, dtype=torch.float32
        ).view(b, 1, 1)

    cache = initial_cache.clone()
    key_valid = initial_key_valid.to(device=device, dtype=torch.bool)
    cur_prompt_lengths = prompt_lengths.to(device=device, dtype=torch.long)
    alive = list(range(b))
    finished = [False] * b

    per_seq_blocks: List[List[BlockRecord]] = [[] for _ in range(b)]
    per_seq_nfe = [0] * b
    total_nfe = 0
    total_tokens = 0
    cur_generated = 0
    num_blocks = math.ceil(remaining_tokens / block)

    for block_offset in range(num_blocks):
        if not alive:
            break
        cur = len(alive)
        cur_block = min(block, remaining_tokens - cur_generated)
        block_idx = (start_gen_offset // block) + block_offset
        block_position_ids = (
            cur_prompt_lengths[:, None]
            + start_gen_offset
            + cur_generated
            + torch.arange(cur_block, device=device, dtype=torch.long)[None, :]
        )
        alive_seeds = [row_seeds[orig] for orig in alive] if row_seeds is not None else None
        if alive_seeds is not None:
            x = _row_noise(alive_seeds, block_idx, None, cur_block, ed, device).float()
        else:
            x = torch.randn(cur, cur_block, ed, device=device, dtype=torch.float32, generator=generator)

        hint = torch.zeros_like(x)
        prev_ids: Optional[torch.Tensor] = None
        unchanged = [0] * cur
        stopped_early = [False] * cur
        mid_entropies = [0.0] * cur
        critic_qs: List[Optional[float]] = [None] * cur
        step_records_per_row: List[List[DenoiseStepRecord]] = [[] for _ in range(cur)]
        nfe_per_row = [0] * cur
        saved_logits: Optional[torch.Tensor] = None
        mid_step = steps // 2

        for i in range(steps):
            t_val = float(ts[i].item())
            t_next_val = float(ts[i + 1].item())
            if t_val > FLUNG_EPS_MIN:
                a = min(1.0, max(0.0, 1.0 - FLUNG_SDE_GAMMA * max(0.0, t_val - t_next_val)))
                s_val = 1.0 - a * (1.0 - t_val)
                std = math.sqrt(max(0.0, s_val * s_val - (a * t_val) ** 2))
                if alive_seeds is not None:
                    n_bt = _row_noise(alive_seeds, block_idx, i * 2 + 1, cur_block, ed, device).float()
                else:
                    n_bt = torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)
                x = a * x + std * n_bt
                t_cur = s_val
            else:
                t_cur = t_val

            want_hidden = critic is not None and i == mid_step
            out = adapter.denoise_block(
                z=x,
                gamma_t=torch.full((cur,), t_cur, device=device, dtype=torch.float32),
                cache=cache,
                key_valid=key_valid,
                block_position_ids=block_position_ids,
                embedding_matrix=None,
                x_selfcond=hint,
                active_adapter=active_adapter,
                compute_mean=False,
                return_hidden=want_hidden,
                check_finite=False,
                t_ref=torch.full((cur,), t_next_val, device=device, dtype=torch.float32),
                return_flow=(t_next_val <= FLUNG_EPS_MIN),
            )
            if saved_logits is None:
                saved_logits = out.logits.clone()

            if record_steps:
                x_cpu = x.detach().to(dtype=torch.bfloat16, device="cpu")
                sc_cpu = hint.detach().to(dtype=torch.bfloat16, device="cpu")
                for r_idx in range(cur):
                    if not stopped_early[r_idx]:
                        step_records_per_row[r_idx].append(
                            DenoiseStepRecord(
                                step_idx=i,
                                gamma=t_cur,
                                z=x_cpu[r_idx],
                                x_selfcond=sc_cpu[r_idx],
                                t_ref=t_next_val,
                            )
                        )

            ids_step = out.logits.argmax(dim=-1)
            for r_idx in range(cur):
                if stopped_early[r_idx]:
                    continue
                nfe_per_row[r_idx] += out.nfe
                saved_logits[r_idx] = out.logits[r_idx]
                if i == mid_step:
                    lp = F.log_softmax(out.logits[r_idx].float(), dim=-1)
                    mid_entropies[r_idx] = float(-(lp.exp() * lp).sum(dim=-1).mean().item())
                    if critic is not None and out.hidden is not None:
                        q_pred = critic(
                            out.hidden[r_idx : r_idx + 1],
                            torch.tensor([t_cur], device=device, dtype=torch.float32),
                        )
                        critic_qs[r_idx] = float(q_pred[0].item())
                if prev_ids is not None:
                    unchanged[r_idx] = (
                        unchanged[r_idx] + 1 if bool(torch.equal(ids_step[r_idx], prev_ids[r_idx])) else 0
                    )
                if stable_stop > 0 and unchanged[r_idx] >= stable_stop:
                    stopped_early[r_idx] = True

            if all(stopped_early) or i == steps - 1:
                break
            prev_ids = ids_step

            if row_temps_tensor is not None:
                logits_scaled = out.logits.float() / row_temps_tensor.clamp(min=1e-5)
                x0 = adapter.expected_clean_state(logits_scaled, temperature=1.0, top_p=eff_top_p)
            else:
                x0 = adapter.expected_clean_state(out.logits, temperature=score_temp, top_p=eff_top_p)
            hint = x0.detach()

            if t_next_val > FLUNG_EPS_MIN:
                if alive_seeds is not None:
                    n_arr = _row_noise(alive_seeds, block_idx, i * 2 + 2, cur_block, ed, device).float()
                else:
                    n_arr = torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)
                x = (1.0 - t_next_val) * x0 + t_next_val * n_arr
            else:
                r_flow = (
                    out.flow_residual.float()
                    if out.flow_residual is not None
                    else torch.zeros_like(x)
                )
                x = x + ((x - x0) / max(t_cur, FLUNG_EPS_MIN) + FLUNG_FLOW_RESIDUAL_SCALE * r_flow) * (
                    t_next_val - t_cur
                )

        assert saved_logits is not None
        for r_idx, orig in enumerate(alive):
            per_seq_nfe[orig] += nfe_per_row[r_idx]
            total_nfe += nfe_per_row[r_idx]

        if last_step_sampling in ("softmax", "top_p") and not for_eval:
            token_ids = _sample_top_p_logits(
                logits=saved_logits,
                temp=float(rollout_cfg.last_step_temp),
                top_p=(float(rollout_cfg.last_step_top_p) if last_step_sampling == "top_p" else 1.0),
                row_seeds=row_seeds,
                alive=alive,
                block_idx=block_idx,
                generator=generator,
            )
        else:
            token_ids = saved_logits.argmax(dim=-1)

        valid_masks = build_post_eos_mask(token_ids, adapter.stop_token_ids)
        token_ids_cpu = token_ids.detach().cpu()
        valid_masks_cpu = valid_masks.detach().cpu()

        for r_idx, orig in enumerate(alive):
            recs = step_records_per_row[r_idx]
            if len(recs) > 12:
                idxs = [int(round(j * (len(recs) - 1) / 11)) for j in range(12)]
                uniq = list(dict.fromkeys(idxs))
                recs = [recs[j] for j in uniq]
            per_seq_blocks[orig].append(
                BlockRecord(
                    block_idx=block_idx,
                    token_ids=token_ids_cpu[r_idx],
                    valid_mask=valid_masks_cpu[r_idx],
                    mid_entropy=mid_entropies[r_idx],
                    critic_q=critic_qs[r_idx],
                    step_records=recs,
                )
            )
            valid_count = int(valid_masks_cpu[r_idx].sum().item())
            total_tokens += valid_count
            if valid_count < cur_block or any(
                int(t) in adapter.stop_token_ids for t in token_ids_cpu[r_idx].tolist()
            ):
                finished[orig] = True

        cur_generated += cur_block
        if block_offset + 1 >= num_blocks:
            break

        keep = [r_idx for r_idx, orig in enumerate(alive) if not finished[orig]]
        if not keep:
            break

        if len(keep) < cur:
            idx_tensor = torch.tensor(keep, device=device, dtype=torch.long)
            cache = cache.select_batch(idx_tensor)
            key_valid = key_valid.index_select(0, idx_tensor)
            cur_prompt_lengths = cur_prompt_lengths.index_select(0, idx_tensor)
            block_position_ids = block_position_ids.index_select(0, idx_tensor)
            token_ids = token_ids.index_select(0, idx_tensor)
            if row_temps_tensor is not None:
                row_temps_tensor = row_temps_tensor.index_select(0, idx_tensor)
            alive = [alive[r_idx] for r_idx in keep]

        new_valid = torch.ones(len(alive), cur_block, dtype=torch.bool, device=device)
        key_valid = torch.cat([key_valid, new_valid], dim=1)
        context_len = cache.seq_length()
        adapter.encode_clean(
            token_ids=token_ids,
            start=context_len,
            position_ids=block_position_ids,
            key_valid=key_valid,
            cache=cache,
            require_grad=False,
            active_adapter=active_adapter,
        )

    trajectories: List[Trajectory] = []
    for idx in range(b):
        if per_seq_blocks[idx]:
            raw_gen = torch.cat([blk.token_ids for blk in per_seq_blocks[idx]], dim=0)
            trimmed_gen, stopped = _trim_after_first_stop(raw_gen, adapter.stop_token_ids)
            if trimmed_gen.numel() > remaining_tokens:
                trimmed_gen = trimmed_gen[:remaining_tokens]
        else:
            trimmed_gen = torch.empty(0, dtype=torch.long)
            stopped = False
        trajectories.append(
            Trajectory(
                prompt_ids=prompt_ids_list[idx].cpu(),
                gen_ids=trimmed_gen,
                blocks=per_seq_blocks[idx],
                total_nfe=per_seq_nfe[idx],
                stopped_by_eos=stopped,
            )
        )
    return trajectories, total_tokens, total_nfe


def _grade_trajectories(
    adapter: SigmaAdapter,
    trajectories: List[Trajectory],
    ground_truth: Any,
    verifier_fn: Callable[[str, Any], Tuple[float, Optional[str], bool, bool]],
) -> List[float]:
    rewards: List[float] = []
    for traj in trajectories:
        text = adapter.tokenizer.decode(traj.gen_ids.tolist(), skip_special_tokens=True)
        reward, parsed, is_correct, has_format = verifier_fn(text, ground_truth)
        traj.text = text
        traj.reward = float(reward)
        traj.parsed_answer = parsed
        traj.is_correct = bool(is_correct)
        traj.has_format = bool(has_format)
        rewards.append(float(reward))
    return rewards


def _encode_single_prefix(
    adapter: Any,
    prefix_ids: torch.Tensor,
    active_adapter: str = "old",
    orig_prompt_len: Optional[int] = None,
) -> Tuple[SigmaKVCache, torch.Tensor, torch.Tensor]:
    """Encode a 1D prefix tensor into a clean KV cache of batch size 1."""
    device = adapter.device
    ids = prefix_ids.to(device=device, dtype=torch.long).unsqueeze(0)
    length = ids.shape[1]
    p_len_for_offset = int(orig_prompt_len) if orig_prompt_len is not None else length
    pos_off = adapter.prompt_pos_offset(p_len_for_offset) if hasattr(adapter, "prompt_pos_offset") else 0
    key_valid = torch.ones(1, length, dtype=torch.bool, device=device)
    position_ids = (pos_off + torch.arange(length, device=device, dtype=torch.long)).unsqueeze(0)
    cache = adapter.new_cache()
    adapter.encode_clean(
        token_ids=ids,
        start=0,
        position_ids=position_ids,
        key_valid=key_valid,
        cache=cache,
        require_grad=False,
        active_adapter=active_adapter,  # type: ignore[arg-type]
    )
    return cache, key_valid, torch.tensor([pos_off + length], dtype=torch.long, device=device)


def _select_branch_points(
    roots: List[Trajectory],
    branch_cfg: BranchingConfig,
) -> List[Tuple[int, int]]:
    """Select up to `num_branch_points` (root_idx, block_idx) boundaries to branch from."""
    candidates: List[Tuple[float, int, int]] = []
    for r_idx, traj in enumerate(roots):
        if len(traj.blocks) == 0:
            continue
        if branch_cfg.uncertainty_metric == "critic" and all(
            b.critic_q is not None for b in traj.blocks
        ):
            q_vals = [float(b.critic_q) for b in traj.blocks]  # type: ignore[arg-type]
            scores = compute_critic_branch_scores(q_vals)
        else:
            scores = [b.mid_entropy for b in traj.blocks]

        start_pos = (
            branch_cfg.min_branch_block_idx
            if len(traj.blocks) > branch_cfg.min_branch_block_idx
            else 0
        )
        for b_pos in range(start_pos, len(traj.blocks)):
            # Prefix is blocks[:b_pos]; since rollout stops at first EOS block, prefix has no EOS.
            candidates.append((scores[b_pos], r_idx, b_pos))

    if not candidates:
        return []

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: List[Tuple[int, int]] = []
    used_roots = set()
    # Prefer distinct root trajectories first to keep prefix diversity high.
    for _, r_idx, b_pos in candidates:
        if r_idx in used_roots:
            continue
        selected.append((r_idx, b_pos))
        used_roots.add(r_idx)
        if len(selected) >= branch_cfg.num_branch_points:
            return selected

    for _, r_idx, b_pos in candidates:
        pair = (r_idx, b_pos)
        if pair not in selected:
            selected.append(pair)
            if len(selected) >= branch_cfg.num_branch_points:
                break
    return selected


def _emit_trajectory_samples(
    traj: Trajectory,
    traj_id: int,
    base_advantage: float,
    base_weight: float,
    start_block_pos: int = 0,
    discount: float = 1.0,
    is_branch: bool = False,
    only_first_block: bool = False,
    max_blocks: int = 0,
    group_id: int = 0,
) -> List[TrainingBlockSample]:
    """Emit trajectory-normalized block samples so total weight per trajectory == base_weight.

    Length-normalizing block weights prevents long rambling wrong trajectories from
    outweighing concise correct trajectories, preserving exact 1:1 positive/negative balance.
    Geometric decay `discount ** rel_step` concentrates weight on the decision block `b*`.
    """
    raw: List[Tuple[TrainingBlockSample, float]] = []
    if not traj.blocks or start_block_pos >= len(traj.blocks):
        return []

    end_pos = start_block_pos + 1 if only_first_block else len(traj.blocks)
    prefix_chunks = [blk.token_ids for blk in traj.blocks[:start_block_pos]]

    for pos in range(start_block_pos, end_pos):
        blk = traj.blocks[pos]
        if int(blk.valid_mask.sum().item()) == 0:
            break
        prefix_gen = (
            torch.cat(prefix_chunks, dim=0)
            if prefix_chunks
            else torch.empty(0, dtype=torch.long)
        )
        rel_step = pos - start_block_pos
        rel_w = float(discount ** rel_step)
        raw.append(
            (
                TrainingBlockSample(
                    traj_id=traj_id,
                    prompt_ids=traj.prompt_ids,
                    prefix_gen_ids=prefix_gen,
                    block_token_ids=blk.token_ids,
                    valid_mask=blk.valid_mask,
                    block_idx=blk.block_idx,
                    advantage=float(base_advantage),
                    sample_weight=rel_w,
                    reward=traj.reward,
                    step_records=blk.step_records,
                    is_branch=is_branch,
                    group_id=group_id,
                    is_finished_eos=bool(traj.stopped_by_eos),
                    traj_len=int(traj.num_gen_tokens),
                ),
                rel_w,
            )
        )
        prefix_chunks.append(blk.token_ids)

    if not raw:
        return []

    if max_blocks > 0 and len(raw) > max_blocks:
        # Always keep raw[0] (the split/decision block for branches) + evenly spaced tail blocks.
        if max_blocks == 1:
            selected = [raw[0]]
        else:
            tail = raw[1:]
            k_tail = max_blocks - 1
            idxs = [int(round(i * (len(tail) - 1) / max(k_tail - 1, 1))) for i in range(k_tail)]
            # Deduplicate while preserving order
            uniq_idxs = list(dict.fromkeys(idxs))
            selected = [raw[0]] + [tail[idx] for idx in uniq_idxs]
    else:
        selected = raw

    w_sum = sum(w for _, w in selected)
    samples: List[TrainingBlockSample] = []
    for sample, w in selected:
        sample.sample_weight = float(base_weight) * (w / max(w_sum, 1e-8))
        samples.append(sample)
    return samples


def generate_sequence_group(
    adapter: SigmaAdapter,
    prompt_ids: torch.Tensor,
    ground_truth: Any,
    verifier_fn: Callable[[str, Any], Tuple[float, Optional[str], bool, bool]],
    rollout_cfg: RolloutConfig,
    branch_cfg: BranchingConfig,
    traj_id_start: int = 0,
    generator: Optional[torch.Generator] = None,
    base_seed: Optional[int] = None,
    critic: Optional[ContextualBlockCritic] = None,
    adaptive_router: Optional[AdaptiveBlockComputePolicy] = None,
) -> Tuple[List[TrainingBlockSample], List[Trajectory], RolloutBatchStats]:
    """Sequence-level GRPO/DiffusionNFT rollout group (exp0 baseline)."""
    g = int(branch_cfg.group_size)
    cache, key_valid, prompt_len = _encode_single_prefix(adapter, prompt_ids)
    batch_cache = cache.repeat_interleave(g)
    batch_valid = key_valid.repeat_interleave(g, dim=0)
    batch_plen = prompt_len.repeat_interleave(g, dim=0)
    row_seeds = [int(base_seed) + i for i in range(g)] if base_seed is not None else None
    temps = rollout_cfg.group_score_temps
    row_temps = [float(temps[i % len(temps)]) for i in range(g)] if temps else None

    trajs, tok_count, nfe = rollout_from_cache(
        adapter=adapter,
        prompt_ids_list=[prompt_ids] * g,
        initial_cache=batch_cache,
        initial_key_valid=batch_valid,
        prompt_lengths=batch_plen,
        rollout_cfg=rollout_cfg,
        start_gen_offset=0,
        active_adapter="old",
        generator=generator,
        row_seeds=row_seeds,
        critic=critic,
        for_eval=False,
        adaptive_router=adaptive_router,
        row_score_temps=row_temps,
    )
    rewards = _grade_trajectories(adapter, trajs, ground_truth, verifier_fn)
    advs, has_var = normalize_group_advantages(rewards, mode=branch_cfg.advantage_mode)

    stats = RolloutBatchStats(
        rollout_tokens=tok_count,
        rollout_blocks=sum(t.num_blocks for t in trajs),
        rollout_nfe=nfe,
        num_roots=g,
        num_branches=0,
        active_groups=1 if has_var else 0,
        total_groups=1,
    )

    samples: List[TrainingBlockSample] = []
    if has_var or not branch_cfg.skip_zero_variance:
        for i, traj in enumerate(trajs):
            samples.extend(
                _emit_trajectory_samples(
                    traj=traj,
                    traj_id=traj_id_start + i,
                    base_advantage=advs[i],
                    base_weight=1.0,
                    start_block_pos=0,
                    discount=1.0,
                    is_branch=False,
                    max_blocks=int(branch_cfg.max_train_blocks_per_traj),
                    group_id=traj_id_start,
                )
            )
    return samples, trajs, stats


def generate_branched_group(
    adapter: SigmaAdapter,
    prompt_ids: torch.Tensor,
    ground_truth: Any,
    verifier_fn: Callable[[str, Any], Tuple[float, Optional[str], bool, bool]],
    rollout_cfg: RolloutConfig,
    branch_cfg: BranchingConfig,
    traj_id_start: int = 0,
    generator: Optional[torch.Generator] = None,
    base_seed: Optional[int] = None,
    critic: Optional[ContextualBlockCritic] = None,
    adaptive_router: Optional[AdaptiveBlockComputePolicy] = None,
) -> Tuple[List[TrainingBlockSample], List[Trajectory], RolloutBatchStats]:
    """Block-level KV-shared branching rollout group (main proposed method)."""
    g_root = int(branch_cfg.root_group_size)
    k_branch = int(branch_cfg.branch_width)

    cache, key_valid, prompt_len = _encode_single_prefix(adapter, prompt_ids)
    root_cache = cache.repeat_interleave(g_root)
    root_valid = key_valid.repeat_interleave(g_root, dim=0)
    root_plen = prompt_len.repeat_interleave(g_root, dim=0)
    root_seeds = [int(base_seed) + i for i in range(g_root)] if base_seed is not None else None
    temps = rollout_cfg.group_score_temps
    root_temps = [float(temps[i % len(temps)]) for i in range(g_root)] if temps else None

    roots, root_tokens, root_nfe = rollout_from_cache(
        adapter=adapter,
        prompt_ids_list=[prompt_ids] * g_root,
        initial_cache=root_cache,
        initial_key_valid=root_valid,
        prompt_lengths=root_plen,
        rollout_cfg=rollout_cfg,
        start_gen_offset=0,
        active_adapter="old",
        generator=generator,
        row_seeds=root_seeds,
        critic=critic,
        for_eval=False,
        adaptive_router=adaptive_router,
        row_score_temps=root_temps,
    )
    root_rewards = _grade_trajectories(adapter, roots, ground_truth, verifier_fn)
    root_advs, root_has_var = normalize_group_advantages(
        root_rewards, mode=branch_cfg.advantage_mode
    )

    stats = RolloutBatchStats(
        rollout_tokens=root_tokens,
        rollout_blocks=sum(t.num_blocks for t in roots),
        rollout_nfe=root_nfe,
        num_roots=g_root,
        num_branches=0,
        active_groups=1 if root_has_var else 0,
        total_groups=1,
    )

    samples: List[TrainingBlockSample] = []
    next_traj_id = traj_id_start
    if (root_has_var or not branch_cfg.skip_zero_variance) and branch_cfg.root_loss_weight > 0.0:
        for i, traj in enumerate(roots):
            samples.extend(
                _emit_trajectory_samples(
                    traj=traj,
                    traj_id=next_traj_id,
                    base_advantage=root_advs[i],
                    base_weight=branch_cfg.root_loss_weight,
                    start_block_pos=0,
                    discount=1.0,
                    is_branch=False,
                    max_blocks=int(branch_cfg.max_train_blocks_per_traj),
                    group_id=traj_id_start,
                )
            )
            next_traj_id += 1

    # Skip branching only if every single root already got full success (all-correct ceiling).
    all_solved = all(t.is_correct for t in roots)
    all_trajs = list(roots)
    if all_solved or branch_cfg.num_branch_points <= 0 or k_branch <= 1:
        return samples, all_trajs, stats

    branch_points = _select_branch_points(roots, branch_cfg)
    for bp_idx, (r_idx, b_pos) in enumerate(branch_points):
        parent = roots[r_idx]
        prefix_blocks = [blk.token_ids for blk in parent.blocks[:b_pos]]
        if prefix_blocks:
            prefix_gen = torch.cat(prefix_blocks, dim=0)
            full_prefix = torch.cat([prompt_ids.cpu(), prefix_gen], dim=0)
        else:
            prefix_gen = torch.empty(0, dtype=torch.long)
            full_prefix = prompt_ids.cpu()

        p_cache, p_valid, _ = _encode_single_prefix(
            adapter, full_prefix, orig_prompt_len=int(prompt_ids.numel())
        )
        b_cache = p_cache.repeat_interleave(k_branch)
        b_valid = p_valid.repeat_interleave(k_branch, dim=0)
        # Keep prompt_lengths as original prompt length; start_gen_offset carries prefix_gen length.
        b_plen = prompt_len.repeat_interleave(k_branch, dim=0)
        br_seeds = (
            [int(base_seed) + 10000 + bp_idx * 100 + k for k in range(k_branch)]
            if base_seed is not None
            else None
        )
        br_temps = [float(temps[k % len(temps)]) for k in range(k_branch)] if temps else None

        branches, br_tokens, br_nfe = rollout_from_cache(
            adapter=adapter,
            prompt_ids_list=[prompt_ids] * k_branch,
            initial_cache=b_cache,
            initial_key_valid=b_valid,
            prompt_lengths=b_plen,
            rollout_cfg=rollout_cfg,
            start_gen_offset=int(prefix_gen.numel()),
            active_adapter="old",
            generator=generator,
            row_seeds=br_seeds,
            critic=critic,
            for_eval=False,
            adaptive_router=adaptive_router,
            row_score_temps=br_temps,
        )
        # Reconstruct FULL trajectories (parent prefix + branch suffix) BEFORE grading so
        # answers spanning the boundary (or code definitions in prefix) are graded accurately.
        merged_branches: List[Trajectory] = []
        for br in branches:
            full_blocks = list(parent.blocks[:b_pos]) + list(br.blocks)
            full_gen_ids = (
                torch.cat([prefix_gen, br.gen_ids], dim=0)
                if prefix_gen.numel() > 0
                else br.gen_ids
            )
            merged_branches.append(
                Trajectory(
                    prompt_ids=prompt_ids.cpu(),
                    gen_ids=full_gen_ids,
                    blocks=full_blocks,
                    total_nfe=br.total_nfe,
                    stopped_by_eos=br.stopped_by_eos,
                )
            )

        br_rewards = _grade_trajectories(adapter, merged_branches, ground_truth, verifier_fn)
        br_advs, br_has_var = normalize_group_advantages(
            br_rewards, mode=branch_cfg.advantage_mode
        )

        stats.rollout_tokens += br_tokens
        stats.rollout_blocks += sum(t.num_blocks for t in branches)
        stats.rollout_nfe += br_nfe
        stats.num_branches += k_branch
        stats.total_groups += 1
        if br_has_var:
            stats.active_groups += 1

        all_trajs.extend(merged_branches)
        if br_has_var or not branch_cfg.skip_zero_variance:
            branch_group_id = next_traj_id
            for k_idx, merged in enumerate(merged_branches):
                samples.extend(
                    _emit_trajectory_samples(
                        traj=merged,
                        traj_id=next_traj_id,
                        base_advantage=br_advs[k_idx],
                        base_weight=branch_cfg.branch_loss_weight,
                        start_block_pos=b_pos,
                        discount=branch_cfg.block_discount,
                        is_branch=True,
                        only_first_block=branch_cfg.branch_only_split_block,
                        max_blocks=int(branch_cfg.max_train_blocks_per_traj),
                        group_id=branch_group_id,
                    )
                )
                next_traj_id += 1

    return samples, all_trajs, stats
