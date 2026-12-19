"""Offline unit and end-to-end mock tests for FLUNG 8B adapter, v9 configs, and AR preservation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from cdlm_rl.config import LoRAConfig, RolloutConfig, load_config
from cdlm_rl.data import PromptItem, format_prompt_text
from cdlm_rl.flung_adapter import FlungAdapter, load_cdlm_model
from cdlm_rl.lora import inject_stream_gated_lora, iter_lora_modules, save_lora_checkpoint
from cdlm_rl.rollout import generate_sequence_group, rollout_from_cache
from cdlm_rl.sigma_adapter import SigmaAdapter
from cdlm_rl.trainer import CDLMTrainer
from eval_ar_preservation import evaluate_ar_preservation
from test_end_to_end_mock import TinySigmaConfig, TinySigmaModel, TinyTokenizer


@dataclass
class TinyFlungConfig:
    vocab_size: int = 128
    d_model: int = 64
    depth: int = 2
    n_heads: int = 4
    embed_rep_dim: int = 64
    embed_scale: float = 1.2
    onehot_scale: float = 1.0
    rep_mode: str = "embedding"
    self_conditioning: bool = True
    flow_map: bool = True
    block_size: int = 8
    pad_token_id: int = 0
    eos_token_id: int = 2
    sampler_fixed: dict = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.sampler_fixed is None:
            self.sampler_fixed = {"block_size": self.block_size}


class TinyFlungBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.mod1 = SimpleNamespace(lin=nn.Linear(d_model, 3 * d_model, bias=False))
        self.mod2 = SimpleNamespace(lin=nn.Linear(d_model, 3 * d_model, bias=False))
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.attn.proj = nn.Linear(d_model, d_model, bias=False)
        # Register mod1/mod2 as actual submodules so parameters are tracked.
        self.mod1_mod = nn.Linear(d_model, 3 * d_model, bias=False)
        self.mod2_mod = nn.Linear(d_model, 3 * d_model, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model, bias=False),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model, bias=False),
        )

    def forward(self, x, c, pe, attn_mask=None, past_kv=None, return_kv=False):
        b, n, d = x.shape
        qkv = self.attn.qkv(x).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        cur_kv = (k, v)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).reshape(b, n, d)
        x = x + 0.1 * self.attn.proj(attn_out) + 0.01 * self.mod1_mod(c)[..., :d]
        x = x + 0.1 * self.mlp(x) + 0.01 * self.mod2_mod(c)[..., :d]
        return (x, cur_kv) if return_kv else x


class TinyOutputHead(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h)


class TinyFlungModel(nn.Module):
    def __init__(self, cfg: TinyFlungConfig):
        super().__init__()
        self.config = cfg
        self.vocab_size = cfg.vocab_size
        self.d_model = cfg.d_model
        self.embed_rep_dim = cfg.embed_rep_dim
        self.rep_mode = cfg.rep_mode
        self.self_conditioning = cfg.self_conditioning
        self.embed_scale = cfg.embed_scale
        self.onehot_scale = cfg.onehot_scale
        self.flow_map = cfg.flow_map

        self.embed_table = nn.Embedding(cfg.vocab_size, cfg.embed_rep_dim)
        self.self_cond_proj = nn.Linear(cfg.embed_rep_dim * 2, cfg.embed_rep_dim)
        self.input_head = nn.Identity()
        self.time_embed = nn.Linear(1, cfg.d_model)
        self.ref_time_embed = nn.Linear(1, cfg.d_model)
        self.blocks = nn.ModuleList([TinyFlungBlock(cfg.d_model, cfg.n_heads) for _ in range(cfg.depth)])
        self.norm_out = nn.LayerNorm(cfg.d_model)
        self.output_head = TinyOutputHead(cfg.d_model, cfg.vocab_size)
        self.flow_velocity_head = nn.Linear(cfg.d_model, cfg.embed_rep_dim)

    def clean_state_from_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.embed_table(token_ids), dim=-1) * self.embed_scale

    def _normalized_embed_weight(self, dtype: torch.dtype) -> torch.Tensor:
        return F.normalize(self.embed_table.weight.detach(), dim=-1).to(dtype)

    def _embed_inputs(self, x_t: torch.Tensor, self_cond: torch.Tensor | None) -> torch.Tensor:
        if self_cond is None:
            self_cond = torch.zeros_like(x_t)
        return self.self_cond_proj(torch.cat([x_t, self_cond.to(x_t.dtype)], dim=-1))

    def _time_cond(self, t: torch.Tensor, t_ref: torch.Tensor | None) -> torch.Tensor:
        c = self.time_embed(t.float().unsqueeze(-1))
        if t_ref is not None:
            c = c + self.ref_time_embed(t_ref.float().unsqueeze(-1)) * (t != 0).unsqueeze(-1).to(c.dtype)
        return c

    def rope(self, batch_size: int, seq_len: int, position_ids: torch.Tensor | None, device) -> torch.Tensor:
        return torch.zeros(batch_size, seq_len, device=device)


def _build_flung_adapter(stream_gated: bool = True, grad_ckpt: bool = True) -> FlungAdapter:
    torch.manual_seed(11)
    cfg = TinyFlungConfig()
    model = TinyFlungModel(cfg)
    tok = TinyTokenizer()
    ctrl = inject_stream_gated_lora(
        model,
        LoRAConfig(
            r=4,
            alpha=8.0,
            target_modules=["qkv", "proj", "mlp.0", "mlp.2"],
            stream_gated=stream_gated,
        ),
    )
    return FlungAdapter(model=model, tokenizer=tok, controller=ctrl, gradient_checkpointing=grad_ckpt)


def test_flung_lora_injection_clean_stream_and_rollout() -> None:
    adapter = _build_flung_adapter(stream_gated=True, grad_ckpt=True)
    wrapped_names = [n for n, _ in iter_lora_modules(adapter.model)]
    assert len(wrapped_names) == 2 * 4  # 2 blocks * (qkv, proj, mlp.0, mlp.2)
    assert all(not n.endswith("mod1_mod") and "output_head" not in n for n in wrapped_names)

    # Modify lora_B to non-zero to verify stream-gating isolates clean KV cache 100%.
    with torch.no_grad():
        for _, m in iter_lora_modules(adapter.model):
            m.lora_B.fill_(0.25)

    p_ids = torch.tensor([[5, 6, 7, 8, 9]], dtype=torch.long)
    pos_off = adapter.prompt_pos_offset(int(p_ids.shape[1]))
    assert pos_off == 3  # (-5) % 8 == 3
    pos = (pos_off + torch.arange(p_ids.shape[1])).unsqueeze(0)
    kv = torch.ones_like(p_ids, dtype=torch.bool)

    c_ref = adapter.new_cache()
    h_ref = adapter.encode_clean(p_ids, 0, pos, kv, c_ref, active_adapter=None)
    c_pol = adapter.new_cache()
    h_pol = adapter.encode_clean(p_ids, 0, pos, kv, c_pol, active_adapter="policy")
    assert torch.allclose(h_ref, h_pol, atol=1e-6)
    assert torch.allclose(c_ref.keys[0], c_pol.keys[0], atol=1e-6)

    # Test FLUNG rollout + stable_stop + deterministic seeding + for_eval greedy argmax
    rcfg = RolloutConfig(
        max_new_tokens=16,
        block_length=8,
        steps=6,
        score_temp=0.3,
        group_score_temps=[0.25, 0.5],
        last_step_sampling="top_p",
        last_step_temp=0.7,
        last_step_top_p=0.9,
        top_p=0.9,
        stable_stop=2,
        eval_steps=6,
        eval_top_p=0.9,
        cache_step_records=False,
    )
    from cdlm_rl.config import BranchingConfig

    bcfg = BranchingConfig(enabled=False, group_size=4, skip_zero_variance=False)
    _, trajs1, st1 = generate_sequence_group(
        adapter=adapter,
        prompt_ids=p_ids[0],
        ground_truth="4",
        verifier_fn=lambda text, gt: (1.0 if "4" in text else 0.0, None, "4" in text, True),
        rollout_cfg=rcfg,
        branch_cfg=bcfg,
        base_seed=42,
    )
    _, trajs2, _ = generate_sequence_group(
        adapter=adapter,
        prompt_ids=p_ids[0],
        ground_truth="4",
        verifier_fn=lambda text, gt: (1.0 if "4" in text else 0.0, None, "4" in text, True),
        rollout_cfg=rcfg,
        branch_cfg=bcfg,
        base_seed=42,
    )
    assert len(trajs1) == 4 and st1.rollout_blocks >= 4
    for t1, t2 in zip(trajs1, trajs2):
        assert torch.equal(t1.gen_ids, t2.gen_ids)


def test_v9_flung_configs_end_to_end_mock(tmp_path: Path) -> None:
    train_items = [
        PromptItem(prompt_id=f"tr_{i}", question=f"Solve {i}+{i}.", ground_truth=str(2 * i))
        for i in range(4)
    ]
    eval_items = train_items[:2]
    for cfg_name in (
        "v11_flung_snr_ce_awr.yaml",
        "v10_flung_traj_ce_awr.yaml",
        "v10_flung_active_ce_dpo.yaml",
        "v9_flung_ce_grpo.yaml",
        "v9_flung_ce_dpo_adakl.yaml",
        "v9_flung_bfl_ce_proxy.yaml",
        "v9_flung_awr_adakl.yaml",
        "v9_flung_dual_dpo_adakl.yaml",
    ):
        cfg = load_config(ROOT / "configs" / cfg_name)
        cfg.rollout.max_new_tokens = 16
        cfg.rollout.block_length = 8
        cfg.rollout.steps = 4
        cfg.rollout.eval_steps = 4
        cfg.branching.group_size = 4
        cfg.branching.dynamic_sampling = False
        cfg.branching.skip_zero_variance = False
        cfg.train.total_steps = 1
        cfg.train.prompts_per_step = 1
        cfg.eval.run_initial_eval = True
        cfg.eval.initial_eval_mode = "full"
        cfg.eval.full_eval_num_samples = 2
        cfg.eval.eval_batch_size = 2
        cfg.storage.output_dir = str(tmp_path / cfg.name)
        cfg.storage.runs_root_dir = str(tmp_path)

        adapter = _build_flung_adapter(stream_gated=cfg.lora.stream_gated, grad_ckpt=True)
        trainer = CDLMTrainer(cfg=cfg, adapter=adapter, train_items=train_items, eval_items=eval_items)
        summary = trainer.train()
        assert summary["final_step"] == 1
        assert (Path(cfg.storage.output_dir) / "final_adapter.pt").exists()
        assert (Path(cfg.storage.output_dir) / "train_metrics.jsonl").exists()


def test_ar_preservation_stream_gated_vs_full_lora(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = TinySigmaConfig()
    model = TinySigmaModel(cfg)
    tok = TinyTokenizer()
    ctrl = inject_stream_gated_lora(model, LoRAConfig(r=4, alpha=8.0, stream_gated=True))
    adapter = SigmaAdapter(model, tok, controller=ctrl)

    # Save a non-zero LoRA checkpoint to simulate trained RL weights.
    with torch.no_grad():
        for _, mod in iter_lora_modules(adapter.model):
            mod.lora_B.fill_(0.2)
    ckpt_path = tmp_path / "trained.pt"
    save_lora_checkpoint(ckpt_path, adapter.model, metadata={"step": 50})
    with torch.no_grad():
        for _, mod in iter_lora_modules(adapter.model):
            mod.lora_B.zero_()

    items = [PromptItem(prompt_id="p0", question="Find 2+3.", ground_truth="5")]
    report = evaluate_ar_preservation(
        adapter=adapter,
        items=items,
        checkpoints=[
            ("base_frozen", None, True),
            ("stream_gated_rl", ckpt_path, True),
            ("full_lora_rl", ckpt_path, False),
        ],
    )
    by_label = {r["label"]: r for r in report["results"]}
    assert by_label["stream_gated_rl"]["kv_cache_max_abs_diff"] == 0.0
    assert by_label["stream_gated_rl"]["ar_kl_base_to_pol"] == 0.0
    assert by_label["stream_gated_rl"]["ar_top1_agreement"] == 1.0

    assert by_label["full_lora_rl"]["kv_cache_max_abs_diff"] > 0.0
    assert by_label["full_lora_rl"]["ar_kl_base_to_pol"] > 0.0


def test_flung_format_prompt_and_launch_script_lf() -> None:
    class FakeFlungTok:
        chat_template = "mock"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            assert len(msgs) == 1 and msgs[0]["role"] == "user"
            return f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    fake_adapter = SimpleNamespace(model_family="flung", has_chat_template=True, tokenizer=FakeFlungTok())
    item = PromptItem(prompt_id="q0", question="What is 1+1?", ground_truth="2")
    prompt = format_prompt_text(item, fake_adapter)
    assert "<think>" not in prompt
    assert "<|im_start|>assistant\n" in prompt

    sh_path = ROOT / "scripts" / "launch_v9_ar_and_flung.sh"
    raw = sh_path.read_bytes()
    assert b"\r" not in raw, "launch_v9_ar_and_flung.sh must use LF (\\n) line endings only"
    assert b"eval_ar_preservation.py" in raw
    assert b"black-forest-labs/flung-8b" in raw
    assert callable(load_cdlm_model)


def test_ar_preservation_bfloat16_no_dtype_mismatch(tmp_path: Path) -> None:
    torch.manual_seed(13)
    cfg = TinySigmaConfig()
    model = TinySigmaModel(cfg).to(dtype=torch.bfloat16)
    tok = TinyTokenizer()
    ctrl = inject_stream_gated_lora(model, LoRAConfig(r=4, alpha=8.0, stream_gated=True))
    adapter = SigmaAdapter(model, tok, controller=ctrl)

    with torch.no_grad():
        for _, mod in iter_lora_modules(adapter.model):
            mod.lora_B.fill_(0.15)
    ckpt_path = tmp_path / "trained_bf16.pt"
    save_lora_checkpoint(ckpt_path, adapter.model, metadata={"step": 10})
    with torch.no_grad():
        for _, mod in iter_lora_modules(adapter.model):
            mod.lora_B.zero_()

    items = [PromptItem(prompt_id="p0", question="Find 2+3.", ground_truth="5")]
    report = evaluate_ar_preservation(
        adapter=adapter,
        items=items,
        checkpoints=[
            ("base_frozen", None, True),
            ("stream_gated_rl", ckpt_path, True),
            ("full_lora_rl", ckpt_path, False),
        ],
    )
    by_label = {r["label"]: r for r in report["results"]}
    assert by_label["stream_gated_rl"]["kv_cache_max_abs_diff"] == 0.0
    assert by_label["stream_gated_rl"]["ar_kl_base_to_pol"] == 0.0
    assert by_label["full_lora_rl"]["kv_cache_max_abs_diff"] > 0.0
    assert by_label["full_lora_rl"]["ar_kl_base_to_pol"] > 0.0


def test_flung_bfloat16_encode_denoise_backward_and_rollout() -> None:
    torch.manual_seed(19)
    cfg = TinyFlungConfig()
    model = TinyFlungModel(cfg).to(dtype=torch.bfloat16)
    tok = TinyTokenizer()
    ctrl = inject_stream_gated_lora(
        model,
        LoRAConfig(
            r=4,
            alpha=8.0,
            target_modules=["qkv", "proj", "mlp.0", "mlp.2"],
            stream_gated=True,
        ),
    )
    adapter = FlungAdapter(model=model, tokenizer=tok, controller=ctrl, gradient_checkpointing=True)

    p_ids = torch.tensor([[5, 6, 7, 8, 9]], dtype=torch.long)
    pos_off = adapter.prompt_pos_offset(int(p_ids.shape[1]))
    pos = (pos_off + torch.arange(p_ids.shape[1])).unsqueeze(0)
    kv = torch.ones_like(p_ids, dtype=torch.bool)

    cache = adapter.new_cache()
    h_clean = adapter.encode_clean(p_ids, 0, pos, kv, cache, active_adapter="policy")
    assert h_clean.dtype == torch.bfloat16

    # Denoise block with float32 noisy state & float32 self-conditioning + gradient checkpointing backward
    b_pos = (pos_off + p_ids.shape[1] + torch.arange(cfg.block_size)).unsqueeze(0)
    z = torch.randn(1, cfg.block_size, cfg.embed_rep_dim, dtype=torch.float32)
    sc = torch.randn(1, cfg.block_size, cfg.embed_rep_dim, dtype=torch.float32)
    gamma_t = torch.tensor([0.5], dtype=torch.float32)
    out = adapter.denoise_block(
        z=z,
        gamma_t=gamma_t,
        cache=cache,
        key_valid=kv,
        block_position_ids=b_pos,
        x_selfcond=sc,
        active_adapter="policy",
        compute_mean=True,
        return_flow=True,
    )
    assert out.logits.dtype == torch.float32
    assert out.cond_mean.dtype == torch.float32
    loss = out.cond_mean.pow(2).mean()
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters() if p.requires_grad)
    assert has_grad

    # Also test rollout in bfloat16
    from cdlm_rl.config import BranchingConfig

    rcfg = RolloutConfig(
        max_new_tokens=16,
        block_length=8,
        steps=4,
        score_temp=0.3,
        last_step_sampling="top_p",
        last_step_temp=0.7,
        last_step_top_p=0.9,
        top_p=0.9,
        stable_stop=2,
        eval_steps=4,
        eval_top_p=0.9,
        cache_step_records=False,
    )
    bcfg = BranchingConfig(enabled=False, group_size=2, skip_zero_variance=False)
    _, trajs, _ = generate_sequence_group(
        adapter=adapter,
        prompt_ids=p_ids[0],
        ground_truth="4",
        verifier_fn=lambda text, gt: (1.0 if "4" in text else 0.0, None, "4" in text, True),
        rollout_cfg=rcfg,
        branch_cfg=bcfg,
        base_seed=7,
    )
    assert len(trajs) == 2


def test_flung_batched_left_padded_encode_clean_exact_parity() -> None:
    """Left-padded b>1 FLUNG prefill must match b=1 prefill exactly on valid KV positions and logits."""
    from cdlm_rl.evaluator import _left_pad_batch

    adapter = _build_flung_adapter(stream_gated=True, grad_ckpt=False)
    adapter.model.eval()
    prompts = [
        torch.tensor([5, 6, 7], dtype=torch.long),
        torch.tensor([8, 9, 10, 11, 12, 13, 14], dtype=torch.long),
        torch.tensor([15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25], dtype=torch.long),
    ]
    offsets = [adapter.prompt_pos_offset(int(p.numel())) for p in prompts]
    input_ids, key_valid, pos_ids, prompt_lens = _left_pad_batch(
        prompts, adapter.pad_token_id, adapter.device, pos_offsets=offsets
    )
    batch_cache = adapter.new_cache()
    adapter.encode_clean(input_ids, 0, pos_ids, key_valid, batch_cache, active_adapter="policy")

    torch.manual_seed(99)
    z = torch.randn(1, adapter.block_size, adapter.config.embed_dim)
    gamma_t = torch.tensor([0.5])
    t_ref = torch.tensor([0.3])

    for r, p in enumerate(prompts):
        single_cache = adapter.new_cache()
        off = offsets[r]
        s_pos = (off + torch.arange(p.numel())).unsqueeze(0)
        s_kv = torch.ones((1, p.numel()), dtype=torch.bool)
        adapter.encode_clean(p.unsqueeze(0), 0, s_pos, s_kv, single_cache, active_adapter="policy")

        valid_cols = torch.nonzero(key_valid[r], as_tuple=False).squeeze(-1)
        for layer_idx in range(adapter.config.num_hidden_layers):
            assert torch.allclose(
                batch_cache.keys[layer_idx][r, :, valid_cols, :],
                single_cache.keys[layer_idx][0],
                atol=1e-5,
            )
            assert torch.allclose(
                batch_cache.values[layer_idx][r, :, valid_cols, :],
                single_cache.values[layer_idx][0],
                atol=1e-5,
            )

        b_pos = (int(prompt_lens[r].item()) + torch.arange(adapter.block_size)).unsqueeze(0)
        out_single = adapter.denoise_block(
            z=z, gamma_t=gamma_t, cache=single_cache, key_valid=s_kv,
            block_position_ids=b_pos, active_adapter="policy", compute_mean=False, t_ref=t_ref,
        )
        out_batch = adapter.denoise_block(
            z=z, gamma_t=gamma_t, cache=batch_cache.select_batch([r]),
            key_valid=key_valid[r : r + 1], block_position_ids=b_pos,
            active_adapter="policy", compute_mean=False, t_ref=t_ref,
        )
        assert torch.allclose(out_single.logits, out_batch.logits, atol=1e-5)


def test_ce_grpo_loss_signed_gradient_and_clipping() -> None:
    from cdlm_rl.losses import compute_ce_grpo_loss

    torch.manual_seed(3)
    logits_old = torch.randn(2, 4, 16)
    targets = torch.randint(0, 16, (2, 4))
    mask = torch.ones(2, 4)

    # On-policy (logits_theta == logits_old): positive adv -> push target logit UP, negative -> DOWN.
    logits_pol = logits_old.clone().requires_grad_(True)
    adv = torch.tensor([1.0, -1.0])
    loss, mean_lr = compute_ce_grpo_loss(
        logits_pol, logits_old, targets, adv, clip_eps=0.2, clip_eps_high=0.28, token_mask=mask
    )
    assert mean_lr.item() < 1e-6
    loss.backward()
    assert logits_pol.grad is not None
    # For row 0 (adv=+1), minimizing loss decreases target CE -> negative grad on target logit.
    tgt_grad_pos = logits_pol.grad[0].gather(-1, targets[0].unsqueeze(-1)).mean().item()
    tgt_grad_neg = logits_pol.grad[1].gather(-1, targets[1].unsqueeze(-1)).mean().item()
    assert tgt_grad_pos < 0.0
    assert tgt_grad_neg > 0.0

    # Clipped region: if ratio >> 1 + clip_eps_high for adv > 0, gradient must be zero.
    logits_far = logits_old.clone()
    logits_far[0].scatter_(-1, targets[0].unsqueeze(-1), 20.0)
    logits_far = logits_far.detach().requires_grad_(True)
    loss_clip, _ = compute_ce_grpo_loss(
        logits_far[0:1], logits_old[0:1], targets[0:1], torch.tensor([1.0]),
        clip_eps=0.2, clip_eps_high=0.28, token_mask=mask[0:1],
    )
    loss_clip.backward()
    assert logits_far.grad is not None and logits_far.grad[0].abs().max().item() < 1e-6


def test_v10_flung_trajectory_cap_active_window_and_launcher_lf() -> None:
    import random
    from cdlm_rl.config import BranchingConfig
    from cdlm_rl.trainer import _sample_block_timesteps

    adapter = _build_flung_adapter(stream_gated=True, grad_ckpt=False)
    p_ids = torch.tensor([5, 6, 7, 8, 9], dtype=torch.long)

    # 1. Verify cache_step_records=True stores t_ref and caps cached records at <= 12 per block.
    rcfg = RolloutConfig(
        max_new_tokens=16,
        block_length=8,
        steps=18,
        score_temp=0.3,
        last_step_sampling="argmax",
        top_p=0.9,
        stable_stop=0,  # force all 18 steps to trigger cap <= 12
        eval_steps=18,
        eval_top_p=0.9,
        cache_step_records=True,
    )
    bcfg = BranchingConfig(enabled=False, group_size=2, skip_zero_variance=False)
    samples, trajs, _ = generate_sequence_group(
        adapter=adapter,
        prompt_ids=p_ids,
        ground_truth="4",
        verifier_fn=lambda text, gt: (1.0 if "4" in text else 0.0, None, "4" in text, True),
        rollout_cfg=rcfg,
        branch_cfg=bcfg,
        base_seed=17,
    )
    assert len(trajs) == 2 and len(samples) > 0
    for blk in trajs[0].blocks:
        assert 1 <= len(blk.step_records) <= 12
        assert all(rec.t_ref is not None for rec in blk.step_records)

    # 2. Verify flung_active_t_min=0.40 restricts forward sampling strictly to s >= 0.40.
    cfg = load_config(ROOT / "configs" / "v10_flung_active_ce_dpo.yaml")
    cfg.loss.num_train_timesteps_per_block = 6
    gamma_grid = adapter.get_gamma_grid(steps=48, device=adapter.device)
    rng = random.Random(123)
    _, gamma_m, _, t_ref_m = _sample_block_timesteps(
        sample=samples[0],
        adapter=adapter,
        cfg=cfg,
        embedding_matrix=None,  # type: ignore[arg-type]
        gamma_grid=gamma_grid,
        rng=rng,
    )
    assert t_ref_m is not None
    assert bool((gamma_m >= 0.40).all().item()), f"Expected all s >= 0.40, got {gamma_m}"

    # 3. Verify launch_v10_flung_boost.sh uses LF-only line endings.
    sh_path = ROOT / "scripts" / "launch_v10_flung_boost.sh"
    raw = sh_path.read_bytes()
    assert b"\r" not in raw, "launch_v10_flung_boost.sh must use LF (\\n) line endings only"
    assert b"v10_flung_traj_ce_awr" in raw and b"v10_flung_active_ce_dpo" in raw

    # 4. Verify v11 active band [0.35, 0.82] filters trajectory records strictly inside the band.
    cfg_v11 = load_config(ROOT / "configs" / "v11_flung_snr_ce_awr.yaml")
    cfg_v11.loss.num_train_timesteps_per_block = 3
    from cdlm_rl.rollout import DenoiseStepRecord
    z_dummy = torch.zeros(8, adapter.config.embed_dim, dtype=torch.bfloat16)
    samples[0].step_records = [
        DenoiseStepRecord(step_idx=i, gamma=g, z=z_dummy, x_selfcond=z_dummy, t_ref=max(0.01, g - 0.02))
        for i, g in enumerate([0.98, 0.90, 0.78, 0.62, 0.45, 0.25, 0.12])
    ]
    _, gamma_v11, _, t_ref_v11 = _sample_block_timesteps(
        sample=samples[0],
        adapter=adapter,
        cfg=cfg_v11,
        embedding_matrix=None,  # type: ignore[arg-type]
        gamma_grid=gamma_grid,
        rng=rng,
    )
    assert t_ref_v11 is not None
    assert bool(((gamma_v11 >= 0.35) & (gamma_v11 <= 0.82)).all().item()), (
        f"Expected all gamma in [0.35, 0.82], got {gamma_v11}"
    )

    sh_v11 = ROOT / "scripts" / "launch_v11_flung_snr.sh"
    raw_v11 = sh_v11.read_bytes()
    assert b"\r" not in raw_v11, "launch_v11_flung_snr.sh must use LF (\\n) line endings only"
    assert b"v11_flung_snr_ce_awr" in raw_v11
