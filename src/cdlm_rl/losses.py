"""Loss functions for Block-Level Continuous Diffusion RL (DiffusionNFT, AWR, Categorical KL)."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


def build_post_eos_mask(
    token_ids: torch.Tensor,
    stop_token_ids: Sequence[int],
) -> torch.Tensor:
    """Return [B, L] float mask: 1.0 up to and including the first stop token, 0.0 strictly after."""
    b, length = token_ids.shape
    if not stop_token_ids:
        return torch.ones(b, length, device=token_ids.device, dtype=torch.float32)

    is_stop = torch.zeros(b, length, device=token_ids.device, dtype=torch.bool)
    for sid in stop_token_ids:
        is_stop = is_stop | (token_ids == int(sid))

    # Count how many stop tokens appeared strictly BEFORE each position.
    prior_stops = torch.cumsum(is_stop.long(), dim=1) - is_stop.long()
    return (prior_stops == 0).to(torch.float32)


def compute_time_weight(
    gamma: torch.Tensor,
    mode: str = "uniform",
) -> torch.Tensor:
    """Compute per-sample timestep weight lambda(gamma). Note: gamma = negative log-SNR."""
    g = gamma.float()
    if mode == "uniform":
        return torch.ones_like(g)
    if mode == "min_snr":
        snr = torch.exp(-g.clamp(-20.0, 20.0))
        return snr.clamp(max=5.0) / 5.0
    if mode == "sigmoid":
        return torch.sigmoid(-g)
    raise ValueError(f"Unknown time_weight_mode '{mode}'")


def _masked_mean(values: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return values.mean()
    m = mask.to(dtype=values.dtype, device=values.device)
    denom = m.sum().clamp_min(1.0)
    return (values * m).sum() / denom


def _broadcast_sample_scalar(vec: Optional[torch.Tensor], ref: torch.Tensor) -> torch.Tensor:
    if vec is None:
        return torch.ones(ref.shape[0], 1, device=ref.device, dtype=ref.dtype)
    v = vec.to(device=ref.device, dtype=ref.dtype)
    if v.ndim == 0:
        return v.view(1, 1).expand(ref.shape[0], 1)
    if v.ndim == 1:
        return v.view(-1, 1)
    return v


def compute_diffusion_nft_loss(
    x_theta: torch.Tensor,
    x_old: torch.Tensor,
    x_0: torch.Tensor,
    advantage: torch.Tensor,
    beta: float = 1.0,
    token_mask: Optional[torch.Tensor] = None,
    time_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """DiffusionNFT objective in clean-embedding space.

    Args:
        x_theta: [B, L, D] clean embedding prediction from current policy.
        x_old: [B, L, D] clean embedding prediction from old policy (detached internally).
        x_0: [B, L, D] target clean token embeddings E[y_b].
        advantage: [B] normalized advantage in [-1, 1].
        beta: step interpolation/extrapolation scale.
        token_mask: optional [B, L] mask (1 for valid tokens, 0 for masked/post-EOS).
        time_weight: optional [B] timestep weight lambda(t).

    Returns:
        (scalar_loss, mean_delta_norm)
    """
    x_th = x_theta.float()
    x_o = x_old.detach().float()
    target = x_0.detach().float()

    adv = advantage.detach().float().clamp(-1.0, 1.0)
    rho = 0.5 * (1.0 + adv)
    rho = _broadcast_sample_scalar(rho, x_th[..., 0])

    delta = x_th - x_o
    x_pos = x_o + float(beta) * delta
    x_neg = x_o - float(beta) * delta

    err_pos = (x_pos - target).pow(2).sum(dim=-1)
    err_neg = (x_neg - target).pow(2).sum(dim=-1)
    loss_tok = rho * err_pos + (1.0 - rho) * err_neg

    w_t = _broadcast_sample_scalar(time_weight, loss_tok)
    loss = _masked_mean(loss_tok * w_t, token_mask)

    with torch.no_grad():
        delta_norm = _masked_mean(delta.pow(2).sum(dim=-1).sqrt(), token_mask)

    return loss, delta_norm


def compute_awr_loss(
    x_theta: torch.Tensor,
    x_0: torch.Tensor,
    advantage: torch.Tensor,
    tau: float = 0.5,
    clip_min: float = 0.05,
    clip_max: float = 5.0,
    token_mask: Optional[torch.Tensor] = None,
    time_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Advantage-Weighted Denoising loss: E[clip(exp(A / tau)) * lambda(t) * ||x_theta - x_0||^2]."""
    x_th = x_theta.float()
    target = x_0.detach().float()
    adv = advantage.detach().float()
    weights = torch.exp(adv / max(float(tau), 1e-4)).clamp(min=float(clip_min), max=float(clip_max))
    w_adv = _broadcast_sample_scalar(weights, x_th[..., 0])
    loss_tok = w_adv * (x_th - target).pow(2).sum(dim=-1)
    w_t = _broadcast_sample_scalar(time_weight, loss_tok)
    return _masked_mean(loss_tok * w_t, token_mask)


def compute_rft_loss(
    x_theta: torch.Tensor,
    x_0: torch.Tensor,
    reward: torch.Tensor,
    token_mask: Optional[torch.Tensor] = None,
    time_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Rejection Sampling Fine-Tuning (RFT) denoising loss on positive (reward >= 0.5) samples."""
    x_th = x_theta.float()
    target = x_0.detach().float()
    pos_mask = (reward.detach().float() >= 0.5).to(dtype=x_th.dtype)
    w_pos = _broadcast_sample_scalar(pos_mask, x_th[..., 0])
    loss_tok = w_pos * (x_th - target).pow(2).sum(dim=-1)
    w_t = _broadcast_sample_scalar(time_weight, loss_tok)
    return _masked_mean(loss_tok * w_t, token_mask)


def compute_categorical_kl(
    logits_theta: torch.Tensor,
    logits_ref: torch.Tensor,
    token_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Forward KL D_KL(p_theta || p_ref) on denoiser vocabulary logits."""
    log_p_theta = F.log_softmax(logits_theta.float(), dim=-1)
    log_p_ref = F.log_softmax(logits_ref.detach().float(), dim=-1)
    kl_tok = F.kl_div(log_p_ref, log_p_theta, log_target=True, reduction="none").sum(dim=-1)
    kl_tok = kl_tok.clamp_min(0.0)
    return _masked_mean(kl_tok, token_mask)


def compute_l2_anchor(
    x_theta: torch.Tensor,
    x_ref: torch.Tensor,
    token_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """L2 anchor ||x_theta - x_ref||^2 in 16-D clean embedding space."""
    diff = x_theta.float() - x_ref.detach().float()
    l2_tok = diff.pow(2).sum(dim=-1)
    return _masked_mean(l2_tok, token_mask)


def compute_masked_ce_per_row(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    token_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-row [B] masked token cross-entropy over denoiser logits."""
    b, length, vocab = logits.shape
    ce = F.cross_entropy(
        logits.float().reshape(b * length, vocab),
        target_ids.reshape(b * length),
        reduction="none",
    ).reshape(b, length)
    if token_mask is None:
        return ce.mean(dim=-1)
    m = token_mask.to(dtype=torch.float32, device=ce.device)
    return (ce * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)


def compute_masked_l2_per_row(
    x_theta: torch.Tensor,
    x_0: torch.Tensor,
    token_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-row [B] masked 16D clean-embedding squared L2 error."""
    l2 = (x_theta.float() - x_0.detach().float()).pow(2).sum(dim=-1)
    if token_mask is None:
        return l2.mean(dim=-1)
    m = token_mask.to(dtype=torch.float32, device=l2.device)
    return (l2 * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)


def compute_dual_space_per_row(
    logits: torch.Tensor,
    x_theta: torch.Tensor,
    target_ids: torch.Tensor,
    x_0: torch.Tensor,
    gamma_t: torch.Tensor,
    token_mask: Optional[torch.Tensor] = None,
    dual_l2_weight: float = 2.0,
    dual_ce_weight: float = 0.5,
) -> torch.Tensor:
    """SNR-blended per-row loss: 16D L2 on noisy steps + token readout CE on clean steps."""
    e_l2 = compute_masked_l2_per_row(x_theta, x_0, token_mask=token_mask)
    e_ce = compute_masked_ce_per_row(logits, target_ids, token_mask=token_mask)
    alpha_sq = torch.sigmoid(-gamma_t.detach().float()).reshape(-1)
    return float(dual_l2_weight) * (1.0 - alpha_sq) * e_l2 + float(dual_ce_weight) * alpha_sq * e_ce


def compute_diffusion_dpo_rft_loss(
    l_pos_theta: torch.Tensor,
    l_pos_ref: torch.Tensor,
    l_neg_theta: torch.Tensor,
    l_neg_ref: torch.Tensor,
    beta: float = 1.0,
    rft_weight: float = 0.25,
) -> Tuple[torch.Tensor, float, float]:
    """Rao-Blackwellized Diffusion-DPO contrastive loss + positive RFT anchor."""
    delta_pos = l_pos_theta.float() - l_pos_ref.detach().float()
    delta_neg = l_neg_theta.float() - l_neg_ref.detach().float()
    margin = -float(beta) * (delta_pos - delta_neg)
    dpo_per = -F.logsigmoid(margin)
    rft_per = l_pos_theta.float()
    loss = (dpo_per + float(rft_weight) * rft_per).mean()
    with torch.no_grad():
        mean_margin = float(margin.mean().item())
        mean_acc = float((margin > 0).float().mean().item())
    return loss, mean_margin, mean_acc


def compute_ce_awr_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    advantage: torch.Tensor,
    tau: float = 0.5,
    clip_min: float = 0.05,
    clip_max: float = 5.0,
    token_mask: Optional[torch.Tensor] = None,
    time_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Advantage-Weighted Variational Cross-Entropy loss for discrete-output flow models (FLUNG)."""
    b, length, vocab = logits.shape
    ce_tok = F.cross_entropy(
        logits.float().reshape(b * length, vocab),
        target_ids.reshape(b * length),
        reduction="none",
    ).reshape(b, length)
    adv = advantage.detach().float()
    weights = torch.exp(adv / max(float(tau), 1e-4)).clamp(min=float(clip_min), max=float(clip_max))
    w_adv = _broadcast_sample_scalar(weights, ce_tok)
    w_t = _broadcast_sample_scalar(time_weight, ce_tok)
    return _masked_mean(w_adv * ce_tok * w_t, token_mask)


def compute_ce_grpo_loss(
    logits_theta: torch.Tensor,
    logits_old: torch.Tensor,
    target_ids: torch.Tensor,
    advantage: torch.Tensor,
    clip_eps: float = 0.2,
    clip_eps_high: float = 0.28,
    token_mask: Optional[torch.Tensor] = None,
    time_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Signed Variational Flow GRPO/DAPO clipped surrogate on token log-likelihoods log p_theta(y|x_s)."""
    b, length, vocab = logits_theta.shape
    tgt = target_ids.reshape(b * length)
    log_p_theta = -F.cross_entropy(
        logits_theta.float().reshape(b * length, vocab),
        tgt,
        reduction="none",
    ).reshape(b, length)
    with torch.no_grad():
        log_p_old = -F.cross_entropy(
            logits_old.detach().float().reshape(b * length, vocab),
            tgt,
            reduction="none",
        ).reshape(b, length)

    log_ratio = (log_p_theta - log_p_old).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    adv = _broadcast_sample_scalar(advantage.detach().float().clamp(-1.0, 1.0), ratio)

    surr1 = ratio * adv
    surr2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps_high)) * adv
    loss_tok = -torch.minimum(surr1, surr2)

    w_t = _broadcast_sample_scalar(time_weight, loss_tok)
    loss = _masked_mean(loss_tok * w_t, token_mask)
    with torch.no_grad():
        mean_abs_log_ratio = _masked_mean(log_ratio.abs(), token_mask)
    return loss, mean_abs_log_ratio
