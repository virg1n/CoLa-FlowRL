"""Unit tests for Stream-Gated LoRA and DiffusionNFT/AWR/KL loss properties."""

import torch
import torch.nn as nn

from cdlm_rl.config import LoRAConfig
from cdlm_rl.lora import (
    LoRAController,
    StreamGatedLoRALinear,
    inject_stream_gated_lora,
    load_lora_checkpoint,
    save_lora_checkpoint,
    sync_ema_adapter,
    sync_old_adapter,
)
from cdlm_rl.losses import (
    build_post_eos_mask,
    compute_awr_loss,
    compute_categorical_kl,
    compute_diffusion_dpo_rft_loss,
    compute_diffusion_nft_loss,
    compute_dual_space_per_row,
    compute_masked_ce_per_row,
    compute_masked_l2_per_row,
    compute_rft_loss,
)


def test_stream_gated_lora_clean_parity_and_gradients():
    torch.manual_seed(0)
    layer = nn.Linear(16, 16, bias=False)
    ctrl = LoRAController(stream_gated=True, active_adapter="policy", stream_mode="noisy")
    wrapped = StreamGatedLoRALinear(layer, ctrl, r=4, alpha=8.0)

    # Make lora_B non-zero so policy != old != None on noisy stream.
    with torch.no_grad():
        wrapped.lora_B.fill_(0.25)
        wrapped.old_lora_B.fill_(0.10)

    x = torch.randn(2, 5, 16)
    with ctrl.use(None, "clean"):
        out_ref_clean = wrapped(x)
    with ctrl.use("policy", "clean"):
        out_pol_clean = wrapped(x)
    with ctrl.use("old", "clean"):
        out_old_clean = wrapped(x)

    assert torch.equal(out_ref_clean, out_pol_clean)
    assert torch.equal(out_ref_clean, out_old_clean)

    with ctrl.use("policy", "noisy"):
        out_pol_noisy = wrapped(x)
    with ctrl.use("old", "noisy"):
        out_old_noisy = wrapped(x)
    assert not torch.allclose(out_pol_noisy, out_old_noisy)

    loss = out_pol_noisy.pow(2).sum()
    loss.backward()
    assert wrapped.lora_A.grad is not None and wrapped.lora_A.grad.abs().sum() > 0
    assert wrapped.lora_B.grad is not None and wrapped.lora_B.grad.abs().sum() > 0
    assert wrapped.base_layer.weight.grad is None


def test_diffusion_nft_exact_gradient_identity():
    """Verify grad_theta L_NFT == beta * A_b * grad_theta ||x_theta - x_0||^2 at theta = theta_old."""
    torch.manual_seed(42)
    beta = 1.3
    for adv_val in (-1.0, -0.4, 0.0, 0.4, 1.0):
        net = nn.Linear(16, 16)
        x_in = torch.randn(3, 8, 16)
        x_0 = torch.randn(3, 8, 16)
        adv = torch.full((3,), adv_val)
        mask = torch.ones(3, 8)
        mask[:, 6:] = 0.0  # test masked tokens too

        # At theta == theta_old, x_old == x_theta.detach()
        x_theta = net(x_in)
        x_old = x_theta.detach().clone()

        net.zero_grad()
        loss_nft, delta_norm = compute_diffusion_nft_loss(
            x_theta=x_theta,
            x_old=x_old,
            x_0=x_0,
            advantage=adv,
            beta=beta,
            token_mask=mask,
        )
        assert float(loss_nft.item()) >= 0.0
        assert float(delta_norm.item()) == 0.0
        loss_nft.backward()
        grad_nft = torch.cat([p.grad.detach().flatten() for p in net.parameters()])

        net.zero_grad()
        x_theta_ref = net(x_in)
        err = ((x_theta_ref - x_0).pow(2).sum(dim=-1) * mask).sum() / mask.sum()
        (beta * adv_val * err).backward()
        grad_expected = torch.cat([p.grad.detach().flatten() for p in net.parameters()])

        assert torch.allclose(grad_nft, grad_expected, atol=1e-5, rtol=1e-5), (
            f"Gradient mismatch for adv={adv_val}: max_diff={(grad_nft - grad_expected).abs().max()}"
        )


def test_awr_cat_kl_and_post_eos_mask():
    torch.manual_seed(1)
    logits_p = torch.randn(2, 6, 32, requires_grad=True)
    logits_r = torch.randn(2, 6, 32)
    kl_self = compute_categorical_kl(logits_p, logits_p.detach())
    assert float(kl_self.item()) < 1e-6

    kl_diff = compute_categorical_kl(logits_p, logits_r)
    assert float(kl_diff.item()) > 0.0

    tokens = torch.tensor([[5, 6, 11, 8, 9], [1, 2, 3, 4, 5]])
    mask = build_post_eos_mask(tokens, stop_token_ids=[11])
    assert torch.equal(mask[0], torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0]))
    assert torch.equal(mask[1], torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0]))

    x_th = torch.randn(2, 5, 16, requires_grad=True)
    x_0 = torch.randn(2, 5, 16)
    adv = torch.tensor([-10.0, 10.0])
    loss_awr = compute_awr_loss(x_th, x_0, adv, tau=0.5, clip_min=0.05, clip_max=5.0, token_mask=mask)
    assert torch.isfinite(loss_awr) and float(loss_awr.item()) > 0.0


def test_sync_old_adapter_ema():
    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.layers = nn.ModuleList([nn.Module()])
            self.encoder.layers[0].q_proj = nn.Linear(8, 8, bias=False)

    m = Dummy()
    inject_stream_gated_lora(m, LoRAConfig(r=2, alpha=4.0, target_modules=["q_proj"]))
    q = m.encoder.layers[0].q_proj
    with torch.no_grad():
        q.lora_B.fill_(1.0)
        q.old_lora_B.fill_(0.0)
    sync_old_adapter(m, ema_decay=0.5)
    assert torch.allclose(q.old_lora_B, torch.full_like(q.old_lora_B, 0.5))
    sync_old_adapter(m, ema_decay=0.0)
    assert torch.allclose(q.old_lora_B, torch.ones_like(q.old_lora_B))


def test_advantage_zero_sum_and_length_invariance():
    from cdlm_rl.rollout import BlockRecord, Trajectory, _emit_trajectory_samples, normalize_group_advantages

    # 1/8 winner, 7/8 losers: MUST stay strictly zero-sum in [-1, 1]
    for mode in ("centered", "grpo_balanced"):
        for r in ([1.0] + [0.0] * 7, [1.0] * 7 + [0.0], [1.0, 1.0, 0.0, 0.0]):
            advs, has_var = normalize_group_advantages(r, mode=mode)
            assert has_var is True
            assert abs(sum(advs)) < 1e-6, f"Non-zero-sum advantages in {mode}: {advs}"
            assert all(-1.0 - 1e-6 <= a <= 1.0 + 1e-6 for a in advs)

    # Format-only noise [0.05, 0, 0, 0] must NOT amplify to +1.0 under centered mode
    adv_fmt, _ = normalize_group_advantages([0.05, 0.0, 0.0, 0.0], mode="centered")
    assert max(adv_fmt) < 0.1
    assert abs(sum(adv_fmt)) < 1e-6

    # Length invariance: 2-block winner (+1.0) vs 10-block loser (-1.0) -> exact 1:1 balance
    def _mk_traj(n_blocks: int, rew: float) -> Trajectory:
        blocks = [
            BlockRecord(
                block_idx=i,
                token_ids=torch.full((8,), 12 + i, dtype=torch.long),
                valid_mask=torch.ones(8),
                mid_entropy=0.5,
            )
            for i in range(n_blocks)
        ]
        return Trajectory(
            prompt_ids=torch.tensor([1, 2, 3]),
            gen_ids=torch.cat([b.token_ids for b in blocks]),
            blocks=blocks,
            reward=rew,
        )

    s_win = _emit_trajectory_samples(_mk_traj(2, 1.0), 0, base_advantage=1.0, base_weight=1.0, discount=0.95, max_blocks=6)
    s_lose = _emit_trajectory_samples(_mk_traj(10, 0.0), 1, base_advantage=-1.0, base_weight=1.0, discount=0.95, max_blocks=6)
    assert len(s_lose) == 6
    assert s_lose[0].block_idx == 0  # decision/first block always retained
    assert s_lose[0].sample_weight > s_lose[-1].sample_weight  # geometric focus on decision block
    pos_mass = sum(s.sample_weight * s.advantage for s in s_win)
    neg_mass = sum(s.sample_weight * s.advantage for s in s_lose)
    assert abs(pos_mass + neg_mass) < 1e-6


def test_rft_loss_filters_negatives():
    torch.manual_seed(7)
    x_th = torch.randn(2, 5, 16, requires_grad=True)
    x_0 = torch.randn(2, 5, 16)

    loss_zero = compute_rft_loss(x_th, x_0, torch.tensor([0.0, 0.0]))
    assert float(loss_zero.item()) == 0.0
    loss_zero.backward()
    assert x_th.grad is not None and float(x_th.grad.abs().sum().item()) == 0.0

    x_th.grad.zero_()
    loss_pos = compute_rft_loss(x_th, x_0, torch.tensor([1.0, 0.0]))
    assert float(loss_pos.item()) > 0.0
    loss_pos.backward()
    assert float(x_th.grad[0].abs().sum().item()) > 0.0
    assert float(x_th.grad[1].abs().sum().item()) == 0.0


def test_eval_ema_sync_and_checkpoint_roundtrip(tmp_path):
    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.layers = nn.ModuleList([nn.Module()])
            self.encoder.layers[0].q_proj = nn.Linear(8, 8, bias=False)

    m = Dummy()
    ctrl = inject_stream_gated_lora(m, LoRAConfig(r=2, alpha=4.0, target_modules=["q_proj"]))
    q = m.encoder.layers[0].q_proj
    with torch.no_grad():
        q.lora_B.fill_(2.0)
        q.old_lora_B.fill_(0.5)

    sync_ema_adapter(m, ema_decay=0.95, step_count=1)
    assert float(q.ema_lora_B.abs().sum().item()) > 0.0
    assert not torch.allclose(q.ema_lora_B, q.lora_B)

    x = torch.randn(1, 3, 8)
    with ctrl.use("ema", "noisy"):
        out_ema = m.encoder.layers[0].q_proj(x)
    with ctrl.use("policy", "noisy"):
        out_pol = m.encoder.layers[0].q_proj(x)
    assert not torch.allclose(out_ema, out_pol)

    ckpt_path = tmp_path / "ema.pt"
    save_lora_checkpoint(ckpt_path, m, source="ema", include_ema=True, metadata={"eval_adapter": "ema"})

    m2 = Dummy()
    inject_stream_gated_lora(m2, LoRAConfig(r=2, alpha=4.0, target_modules=["q_proj"]))
    meta = load_lora_checkpoint(ckpt_path, m2)
    assert meta["eval_adapter"] == "ema"
    assert torch.allclose(
        m2.encoder.layers[0].q_proj.lora_B,
        q.ema_lora_B.to(torch.bfloat16).float(),
        atol=1e-2,
    )


def test_dual_space_and_diffusion_dpo_rft_losses():
    torch.manual_seed(11)
    b, length, vocab, dim = 2, 6, 32, 16
    logits = torch.randn(b, length, vocab, requires_grad=True)
    x_theta = torch.randn(b, length, dim, requires_grad=True)
    target_ids = torch.randint(0, vocab, (b, length))
    x_0 = torch.randn(b, length, dim)
    mask = torch.ones(b, length)
    mask[:, 4:] = 0.0

    # Pure noisy gamma=+10 -> sigmoid(-10) ~ 4.5e-5 -> ~100% 16D L2 weight
    e_l2 = compute_masked_l2_per_row(x_theta, x_0, token_mask=mask)
    e_ce = compute_masked_ce_per_row(logits, target_ids, token_mask=mask)
    dual_noisy = compute_dual_space_per_row(
        logits, x_theta, target_ids, x_0, torch.full((b,), 10.0),
        token_mask=mask, dual_l2_weight=2.0, dual_ce_weight=0.5,
    )
    assert torch.allclose(dual_noisy, 2.0 * e_l2, atol=1e-3, rtol=1e-3)

    # Pure clean gamma=-10 -> sigmoid(+10) ~ 0.99995 -> ~100% Token CE weight
    dual_clean = compute_dual_space_per_row(
        logits, x_theta, target_ids, x_0, torch.full((b,), -10.0),
        token_mask=mask, dual_l2_weight=2.0, dual_ce_weight=0.5,
    )
    assert torch.allclose(dual_clean, 0.5 * e_ce, atol=1e-3, rtol=1e-3)

    # Diffusion-DPO+RFT loss decreases when positive improves and negative worsens relative to ref
    l_pos_ref = torch.tensor([2.0, 2.0])
    l_neg_ref = torch.tensor([2.0, 2.0])
    l_pos_bad = torch.tensor([2.2, 2.2], requires_grad=True)
    l_neg_bad = torch.tensor([1.8, 1.8], requires_grad=True)
    loss_high, mar_low, acc_low = compute_diffusion_dpo_rft_loss(
        l_pos_bad, l_pos_ref, l_neg_bad, l_neg_ref, beta=1.0, rft_weight=0.25
    )
    loss_high.backward()
    assert float(l_pos_bad.grad.mean().item()) > 0.0  # wants l_pos_theta lower
    assert float(l_neg_bad.grad.mean().item()) < 0.0  # wants l_neg_theta higher

    l_pos_good = torch.tensor([1.5, 1.5])
    l_neg_good = torch.tensor([2.5, 2.5])
    loss_low, mar_high, acc_high = compute_diffusion_dpo_rft_loss(
        l_pos_good, l_pos_ref, l_neg_good, l_neg_ref, beta=1.0, rft_weight=0.25
    )
    assert float(loss_low.item()) < float(loss_high.item())
    assert mar_high > mar_low and acc_high == 1.0 and acc_low == 0.0
