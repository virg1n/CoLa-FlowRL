"""Batched block-diffusion rollout and KV-shared block branching engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .config import BranchingConfig, RolloutConfig
from .critic import ContextualBlockCritic, compute_critic_branch_scores
from .losses import build_post_eos_mask
from .sigma_adapter import SigmaAdapter, SigmaKVCache


@dataclass
class DenoiseStepRecord:
    step_idx: int
    gamma: float
    z: torch.Tensor  # [L, D] on CPU (bfloat16)
    x_selfcond: Optional[torch.Tensor]  # [L, D] on CPU (bfloat16) or None


@dataclass
class BlockRecord:
    block_idx: int
    token_ids: torch.Tensor  # [L] on CPU (long)
    valid_mask: torch.Tensor  # [L] on CPU (float32), 0 after first stop token
    mid_entropy: float
    critic_q: Optional[float] = None
    step_records: List[DenoiseStepRecord] = field(default_factory=list)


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
) -> Tuple[List[Trajectory], int, int]:
    """Run batched block-diffusion sampling with per-row seeding and dynamic EOS compaction."""
    device = adapter.device
    b = len(prompt_ids_list)
    if b == 0:
        return [], 0, 0
    if row_seeds is not None and len(row_seeds) != b:
        raise ValueError(f"Expected {b} row_seeds, got {len(row_seeds)}")

    steps, sampler, guidance_scale, score_temp, last_step_sampling = _resolve_sampler_contract(
        adapter, rollout_cfg, for_eval=for_eval
    )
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
    mid_step_idx = steps // 2

    gamma_grid = adapter.get_gamma_grid(
        steps=steps,
        time_schedule=rollout_cfg.time_schedule,
        sampling_gamma_bounds=rollout_cfg.sampling_gamma_bounds,
        time_rho=rollout_cfg.time_rho,
        device=device,
    )
    embedding_matrix = adapter.embedding_matrix()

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
        x_selfcond: Optional[torch.Tensor] = None
        step_records_per_row: List[List[DenoiseStepRecord]] = [[] for _ in range(cur)]
        mid_entropies = [0.0] * cur
        critic_qs: List[Optional[float]] = [None] * cur
        final_logits: Optional[torch.Tensor] = None

        for i in range(steps + 1):
            gamma_t = gamma_grid[i : i + 1]
            want_hidden = critic is not None and i == mid_step_idx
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
            total_nfe += cur * out.nfe
            for orig in alive:
                per_seq_nfe[orig] += out.nfe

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
                final_logits = out.logits
                break

            x_selfcond = out.cond_mean.detach().float()
            alpha_sq_t = torch.sigmoid(-gamma_t)
            sigma_t = torch.sigmoid(gamma_t).sqrt()
            alpha_t = alpha_sq_t.sqrt()
            x64 = out.x_guided.double()
            epsilon = (z - alpha_t * x64) / sigma_t.clamp(min=1e-8)
            if score_temp != 1.0:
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
                        [row_seeds[orig] for orig in alive],
                        block_idx,
                        i,
                        block,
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
                        [row_seeds[orig] for orig in alive],
                        block_idx,
                        i,
                        block,
                        adapter.config.embed_dim,
                        device,
                    )
                else:
                    noise = torch.randn(z.shape, device=device, dtype=z.dtype, generator=generator)
                z = alpha_s * x64 + sigma_s * noise
            else:  # ddim
                z = alpha_s * x64 + sigma_s * epsilon

        assert final_logits is not None
        if last_step_sampling == "softmax":
            probs = F.softmax(final_logits, dim=-1)
            if row_seeds is not None:
                tok_rows = []
                for r_idx, orig in enumerate(alive):
                    g_tok = torch.Generator(device=device)
                    g_tok.manual_seed(
                        (int(row_seeds[orig]) * 1000003 + block_idx * 7919 + 99991) % (2 ** 63 - 1)
                    )
                    tok_rows.append(torch.multinomial(probs[r_idx], 1, generator=g_tok).squeeze(-1))
                token_ids = torch.stack(tok_rows, dim=0)
            else:
                token_ids = torch.multinomial(
                    probs.reshape(-1, probs.shape[-1]), 1, generator=generator
                ).reshape(cur, block)
        else:
            token_ids = final_logits.argmax(dim=-1)

        valid_masks = build_post_eos_mask(token_ids, adapter.stop_token_ids)
        token_ids_cpu = token_ids.detach().cpu()
        valid_masks_cpu = valid_masks.detach().cpu()

        for r_idx, orig in enumerate(alive):
            per_seq_blocks[orig].append(
                BlockRecord(
                    block_idx=block_idx,
                    token_ids=token_ids_cpu[r_idx],
                    valid_mask=valid_masks_cpu[r_idx],
                    mid_entropy=mid_entropies[r_idx],
                    critic_q=critic_qs[r_idx],
                    step_records=step_records_per_row[r_idx],
                )
            )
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
    adapter: SigmaAdapter,
    prefix_ids: torch.Tensor,
    active_adapter: str = "old",
) -> Tuple[SigmaKVCache, torch.Tensor, torch.Tensor]:
    """Encode a 1D prefix tensor into a clean KV cache of batch size 1."""
    device = adapter.device
    ids = prefix_ids.to(device=device, dtype=torch.long).unsqueeze(0)
    length = ids.shape[1]
    key_valid = torch.ones(1, length, dtype=torch.bool, device=device)
    position_ids = torch.arange(length, device=device, dtype=torch.long).unsqueeze(0)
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
    return cache, key_valid, torch.tensor([length], dtype=torch.long, device=device)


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
) -> Tuple[List[TrainingBlockSample], List[Trajectory], RolloutBatchStats]:
    """Sequence-level GRPO/DiffusionNFT rollout group (exp0 baseline)."""
    g = int(branch_cfg.group_size)
    cache, key_valid, prompt_len = _encode_single_prefix(adapter, prompt_ids)
    batch_cache = cache.repeat_interleave(g)
    batch_valid = key_valid.repeat_interleave(g, dim=0)
    batch_plen = prompt_len.repeat_interleave(g, dim=0)
    row_seeds = [int(base_seed) + i for i in range(g)] if base_seed is not None else None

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
) -> Tuple[List[TrainingBlockSample], List[Trajectory], RolloutBatchStats]:
    """Block-level KV-shared branching rollout group (main proposed method)."""
    g_root = int(branch_cfg.root_group_size)
    k_branch = int(branch_cfg.branch_width)

    cache, key_valid, prompt_len = _encode_single_prefix(adapter, prompt_ids)
    root_cache = cache.repeat_interleave(g_root)
    root_valid = key_valid.repeat_interleave(g_root, dim=0)
    root_plen = prompt_len.repeat_interleave(g_root, dim=0)
    root_seeds = [int(base_seed) + i for i in range(g_root)] if base_seed is not None else None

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

        p_cache, p_valid, _ = _encode_single_prefix(adapter, full_prefix)
        b_cache = p_cache.repeat_interleave(k_branch)
        b_valid = p_valid.repeat_interleave(k_branch, dim=0)
        # Keep prompt_lengths as original prompt length; start_gen_offset carries prefix_gen length.
        b_plen = prompt_len.repeat_interleave(k_branch, dim=0)
        br_seeds = (
            [int(base_seed) + 10000 + bp_idx * 100 + k for k in range(k_branch)]
            if base_seed is not None
            else None
        )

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
