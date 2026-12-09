"""Lightweight contextual block critic Q_eta(c, y_{1:b-1}, z_b) over denoiser hidden states."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sigma_adapter import gamma_embed


class ContextualBlockCritic(nn.Module):
    """Predicts trajectory success probability from pooled noisy-block hidden states and gamma."""

    def __init__(
        self,
        backbone_hidden_size: int,
        critic_hidden_dim: int = 512,
        gamma_dim: int = 64,
    ) -> None:
        super().__init__()
        self.gamma_dim = int(gamma_dim)
        in_dim = int(backbone_hidden_size) + self.gamma_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, critic_hidden_dim),
            nn.SiLU(),
            nn.Linear(critic_hidden_dim, critic_hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(critic_hidden_dim // 2, 1),
        )

    def forward_logits(
        self,
        block_hidden: torch.Tensor,
        gamma: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return scalar logit [B] from block_hidden [B, L, H] and gamma [B] or scalar."""
        h = block_hidden.float()
        if token_mask is not None:
            m = token_mask.to(device=h.device, dtype=h.dtype).unsqueeze(-1)
            denom = m.sum(dim=1).clamp_min(1.0)
            pooled = (h * m).sum(dim=1) / denom
        else:
            pooled = h.mean(dim=1)

        g = torch.as_tensor(gamma, device=h.device, dtype=torch.float32)
        if g.ndim == 0:
            g = g.expand(pooled.shape[0])
        elif g.ndim == 1 and g.shape[0] == 1 and pooled.shape[0] > 1:
            g = g.expand(pooled.shape[0])
        elif g.ndim == 2:
            g = g[:, 0]
        t_emb = gamma_embed(g, dim=self.gamma_dim)
        feats = torch.cat([pooled, t_emb], dim=-1)
        return self.net(feats).squeeze(-1)

    def forward(
        self,
        block_hidden: torch.Tensor,
        gamma: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(block_hidden, gamma, token_mask=token_mask))

    def compute_loss(
        self,
        block_hidden: torch.Tensor,
        gamma: torch.Tensor,
        target_success: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits = self.forward_logits(block_hidden.detach(), gamma, token_mask=token_mask)
        target = target_success.detach().float().clamp(0.0, 1.0)
        return F.binary_cross_entropy_with_logits(logits, target)


def compute_critic_branch_scores(q_values: list[float]) -> list[float]:
    """Score each block boundary using uncertainty q*(1-q) + downward drop -delta_q."""
    scores: list[float] = []
    for i, q in enumerate(q_values):
        uncertainty = 4.0 * q * (1.0 - q)  # scaled to [0, 1]
        drop = max(0.0, q_values[i - 1] - q) if i > 0 else 0.0
        scores.append(uncertainty + 1.5 * drop)
    return scores
