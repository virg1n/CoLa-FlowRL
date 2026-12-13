"""CDLM-native adaptive per-block compute routing & draft-verify-escalate RL policies."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .config import AdaptiveComputeConfig
from .sigma_adapter import SigmaKVCache


@dataclass
class RouterDecision:
    """Single block-level compute routing / verification decision recorded during rollout."""

    features: torch.Tensor  # 1D CPU fp32 tensor
    action: int
    log_prob: float
    steps_used: int
    escalated: bool = False


def extract_prefix_kv_features(
    cache: SigmaKVCache,
    key_valid: torch.Tensor,
    block_idx: int,
    prev_mid_ent: Sequence[float],
    prev_final_ent: Sequence[float],
    prev_step_norm: Sequence[float],
    window: int = 32,
) -> torch.Tensor:
    """Pool recent valid KV entries from the last backbone layer + scalar block stats (zero extra forward)."""
    device = key_valid.device
    b, seq_len = key_valid.shape
    k_last = cache.keys[-1]
    v_last = cache.values[-1]
    if k_last is None or v_last is None or seq_len == 0:
        raise RuntimeError("extract_prefix_kv_features requires a populated prefix KV cache.")

    # [B, H_kv, L, D_head] -> slice recent window
    win = min(int(window), int(k_last.shape[-2]))
    k_win = k_last[:, :, -win:, :].float()
    v_win = v_last[:, :, -win:, :].float()
    kv_valid = key_valid[:, -win:].float().unsqueeze(1).unsqueeze(-1)  # [B, 1, win, 1]
    denom = kv_valid.sum(dim=2).clamp_min(1.0)  # [B, 1, 1]

    k_mean = (k_win * kv_valid).sum(dim=2) / denom  # [B, H_kv, D_head]
    v_mean = (v_win * kv_valid).sum(dim=2) / denom  # [B, H_kv, D_head]
    k_flat = k_mean.reshape(b, -1)
    v_flat = v_mean.reshape(b, -1)

    scalars = torch.tensor(
        [
            [
                float(block_idx) / 32.0,
                float(prev_mid_ent[i]),
                float(prev_final_ent[i]),
                float(prev_step_norm[i]),
            ]
            for i in range(b)
        ],
        device=device,
        dtype=torch.float32,
    )
    return torch.cat([k_flat, v_flat, scalars], dim=-1)


def extract_draft_block_features(
    draft_hidden: torch.Tensor,
    draft_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    block_idx: int,
    draft_mid_ent: Sequence[float],
) -> torch.Tensor:
    """Pool draft block hidden states and token uncertainty statistics for accept-vs-escalate gate."""
    h = draft_hidden.float()
    b = int(h.shape[0])
    m = valid_mask.to(device=h.device, dtype=torch.float32)
    m_col = m.unsqueeze(-1)
    denom = m.sum(dim=1).clamp_min(1.0)
    pooled_h = (h * m_col).sum(dim=1) / denom.unsqueeze(-1)  # [B, H]

    probs = F.softmax(draft_logits.float(), dim=-1)
    log_p = F.log_softmax(draft_logits.float(), dim=-1)
    tok_ent = -(probs * log_p).sum(dim=-1)  # [B, L]
    top2 = torch.topk(probs, k=min(2, probs.shape[-1]), dim=-1).values
    top1 = top2[..., 0]
    margin = (top2[..., 0] - top2[..., 1]) if top2.shape[-1] >= 2 else top1

    bool_m = m > 0.5
    mean_ent = (tok_ent * m).sum(dim=1) / denom
    max_ent = tok_ent.masked_fill(~bool_m, -1e9).max(dim=1).values.clamp_min(0.0)
    min_margin = margin.masked_fill(~bool_m, 1e9).min(dim=1).values.clamp(0.0, 1.0)
    mean_conf = (top1 * m).sum(dim=1) / denom

    scalars = torch.stack(
        [
            torch.full((b,), float(block_idx) / 32.0, device=h.device, dtype=torch.float32),
            torch.tensor([float(x) for x in draft_mid_ent], device=h.device, dtype=torch.float32),
            mean_ent,
            max_ent,
            min_margin,
            mean_conf,
        ],
        dim=-1,
    )
    return torch.cat([pooled_h, scalars], dim=-1)


class AdaptiveBlockComputePolicy(nn.Module):
    """Lightweight MLP policy for per-block denoising steps (AdaStep) or escalation (Draft-Verify)."""

    def __init__(
        self,
        in_dim: int,
        mode: str = "adastep",
        step_choices: Sequence[int] = (8, 16, 32),
        draft_steps: int = 8,
        escalate_steps: int = 32,
        hidden_dim: int = 256,
        initial_accept_bias: float = 0.7,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.mode = str(mode)
        self.step_choices = [int(s) for s in step_choices]
        self.draft_steps = int(draft_steps)
        self.escalate_steps = int(escalate_steps)
        if self.mode == "adastep":
            self.num_actions = len(self.step_choices)
        elif self.mode == "draft_escalate":
            self.num_actions = 2
        else:
            raise ValueError(f"Unknown adaptive_compute.mode '{self.mode}'")

        mid_dim = max(32, int(hidden_dim) // 2)
        self.norm = nn.LayerNorm(self.in_dim)
        self.fc1 = nn.Linear(self.in_dim, int(hidden_dim))
        self.fc2 = nn.Linear(int(hidden_dim), mid_dim)
        self.head = nn.Linear(mid_dim, self.num_actions)

        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.bias)
        if self.mode == "draft_escalate":
            with torch.no_grad():
                self.head.bias[0] = float(initial_accept_bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.fc1(self.norm(features.float())))
        x = F.silu(self.fc2(x))
        return self.head(x)


def build_adaptive_router(
    adapter_config: Any,
    cfg: AdaptiveComputeConfig,
    device: torch.device,
) -> AdaptiveBlockComputePolicy:
    """Build an AdaptiveBlockComputePolicy sized to the Sigma backbone config."""
    if cfg.mode == "adastep":
        num_kv_heads = int(getattr(adapter_config, "num_key_value_heads", getattr(adapter_config, "num_attention_heads", 4)))
        head_dim = int(getattr(adapter_config, "head_dim", int(adapter_config.hidden_size) // int(getattr(adapter_config, "num_attention_heads", 4))))
        kv_dim = num_kv_heads * head_dim
        in_dim = 2 * kv_dim + 4
    elif cfg.mode == "draft_escalate":
        in_dim = int(adapter_config.hidden_size) + 6
    else:
        raise ValueError(f"Unknown adaptive_compute.mode '{cfg.mode}'")

    return AdaptiveBlockComputePolicy(
        in_dim=in_dim,
        mode=cfg.mode,
        step_choices=cfg.step_choices,
        draft_steps=cfg.draft_steps,
        escalate_steps=cfg.escalate_steps,
        hidden_dim=cfg.hidden_dim,
        initial_accept_bias=cfg.initial_accept_bias,
    ).to(device=device, dtype=torch.float32)


def compute_router_grpo_loss(
    router: AdaptiveBlockComputePolicy,
    traj_groups: List[List[Any]],
    cfg: AdaptiveComputeConfig,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
    """Compute collapse-proof group-relative clipped policy gradient loss for the block router."""
    s_min = min(cfg.step_choices) if cfg.step_choices else 8
    s_max = max(cfg.step_choices) if cfg.step_choices else 32
    s_span = max(s_max - s_min, 1)

    feats_list: List[torch.Tensor] = []
    actions_list: List[int] = []
    old_lp_list: List[float] = []
    adv_list: List[float] = []
    weight_list: List[float] = []

    all_steps: List[int] = []
    all_esc: List[bool] = []
    all_u: List[float] = []

    for group in traj_groups:
        traj_decs: List[Tuple[Any, List[RouterDecision], float]] = []
        comp_rewards: List[float] = []

        for traj in group:
            decs = [b.router_decision for b in traj.blocks if getattr(b, "router_decision", None) is not None]
            if not decs:
                continue
            if cfg.mode == "draft_escalate":
                u_i = sum(1 for d in decs if d.escalated) / len(decs)
            else:
                u_i = sum((d.steps_used - s_min) / s_span for d in decs) / len(decs)
            # Collapse-proof reward: wrong answers get strictly 0.0 regardless of compute saved.
            r_eff = float(traj.reward) * (1.0 - float(cfg.nfe_penalty) * float(u_i))
            traj_decs.append((traj, decs, r_eff))
            comp_rewards.append(r_eff)

            for d in decs:
                all_steps.append(int(d.steps_used))
                all_esc.append(bool(d.escalated))
            all_u.append(float(u_i))

        if len(comp_rewards) < 2 or (max(comp_rewards) - min(comp_rewards)) < 1e-6:
            continue

        mean_r = sum(comp_rewards) / len(comp_rewards)
        var_r = sum((r - mean_r) ** 2 for r in comp_rewards) / len(comp_rewards)
        std_r = max(math.sqrt(var_r), 0.1)

        for _, decs, r_eff in traj_decs:
            adv_i = max(-3.0, min(3.0, (r_eff - mean_r) / std_r))
            w_block = 1.0 / len(decs)
            for d in decs:
                feats_list.append(d.features)
                actions_list.append(int(d.action))
                old_lp_list.append(float(d.log_prob))
                adv_list.append(float(adv_i))
                weight_list.append(w_block)

    mean_steps = sum(all_steps) / max(len(all_steps), 1)
    esc_rate = sum(int(e) for e in all_esc) / max(len(all_esc), 1)
    frac_fast = sum(1 for s in all_steps if s <= s_min) / max(len(all_steps), 1)
    frac_deep = sum(1 for s in all_steps if s >= s_max) / max(len(all_steps), 1)

    base_stats = {
        "router_loss": 0.0,
        "router_entropy": 0.0,
        "avg_block_steps": float(mean_steps),
        "escalate_rate": float(esc_rate),
        "frac_fast": float(frac_fast),
        "frac_deep": float(frac_deep),
    }
    if not feats_list:
        return None, base_stats

    feats_b = torch.stack(feats_list, dim=0).to(device=device, dtype=torch.float32)
    actions_b = torch.tensor(actions_list, device=device, dtype=torch.long)
    old_lp_b = torch.tensor(old_lp_list, device=device, dtype=torch.float32)
    adv_b = torch.tensor(adv_list, device=device, dtype=torch.float32)
    w_b = torch.tensor(weight_list, device=device, dtype=torch.float32)
    w_b = w_b / w_b.sum().clamp_min(1e-8)

    logits = router(feats_b)
    dist = Categorical(logits=logits)
    new_lp = dist.log_prob(actions_b)
    ent = dist.entropy()

    ratio = torch.exp((new_lp - old_lp_b).clamp(-10.0, 10.0))
    eps = float(cfg.clip_eps)
    surr1 = ratio * adv_b
    surr2 = ratio.clamp(1.0 - eps, 1.0 + eps) * adv_b
    pg_loss = -torch.minimum(surr1, surr2)
    loss_per = pg_loss - float(cfg.entropy_coef) * ent
    loss = (loss_per * w_b).sum()

    base_stats["router_loss"] = float(loss.item())
    base_stats["router_entropy"] = float((ent * w_b).sum().item())
    return loss, base_stats
