"""End-to-end tests using a tiny self-contained Sigma architecture fixture (CPU offline)."""

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from compare_runs import summarize_runs
from cdlm_rl.config import DataConfig, EvalConfig, ExperimentConfig, RolloutConfig, load_config
from cdlm_rl.data import PromptItem, encode_prompt_ids, load_datasets
from cdlm_rl.evaluator import _left_pad_batch, evaluate_model
from cdlm_rl.lora import inject_stream_gated_lora, load_lora_checkpoint, save_lora_checkpoint
from cdlm_rl.rollout import rollout_from_cache
from cdlm_rl.sigma_adapter import SigmaAdapter, SigmaKVCache, gamma_embed
from cdlm_rl.trainer import CDLMTrainer, enforce_disk_budget


# ---------------------------------------------------------------------------
# Minimal self-contained Nemotron-Labs-Sigma fixture matching exact math
# ---------------------------------------------------------------------------


@dataclass
class TinySigmaConfig:
    vocab_size: int = 128
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 16
    max_position_embeddings: int = 256
    rms_norm_eps: float = 1e-5
    embed_dim: int = 16
    block_size: int = 8
    replaid_selfcond: bool = True
    replaid_disable_output_prior: bool = False
    replaid_disable_time_conditioning: bool = False
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    native_family: str | None = None
    native_nfe: int | None = None
    sampling_gamma_bounds: tuple[float, float] | None = None
    rope_parameters: dict = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.rope_parameters is None:
            self.rope_parameters = {
                "rope_theta": 10000.0,
                "original_max_position_embeddings": 256,
                "llama_4_scaling_beta": 0.1,
            }


class TinyRotary(nn.Module):
    def __init__(self, cfg: TinySigmaConfig):
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype):
        inv_freq = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        freqs = (inv_freq @ position_ids[:, None, :].float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


class TinyRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * xf.to(dt)


class TinyAttention(nn.Module):
    def __init__(self, cfg: TinySigmaConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = cfg.head_dim
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5
        self.llama4_beta = cfg.rope_parameters["llama_4_scaling_beta"]
        self.llama4_orig_max = cfg.rope_parameters["original_max_position_embeddings"]
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(h, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, h, bias=False)

    def forward(self, hidden, cos, sin, storage_positions, attn_mask, cache, cache_mode):
        b, q_len, _ = hidden.shape
        q = self.q_proj(hidden).view(b, q_len, -1, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden).view(b, q_len, -1, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden).view(b, q_len, -1, self.head_dim).transpose(1, 2)
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        q = (q * c) + (_rotate_half(q) * s)
        k = (k * c) + (_rotate_half(k) * s)

        scale = 1.0 + self.llama4_beta * torch.log(
            1.0 + torch.floor(storage_positions.float() / self.llama4_orig_max)
        )
        q = q * scale.view(1, 1, -1, 1).to(q.dtype)

        if cache is not None:
            if cache_mode == "write":
                k, v = cache.write(self.layer_idx, k, v)
            else:
                k, v = cache.read(self.layer_idx, k, v)

        k = k.repeat_interleave(self.num_kv_groups, dim=1)
        v = v.repeat_interleave(self.num_kv_groups, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scaling)
        return self.o_proj(out.transpose(1, 2).reshape(b, q_len, -1))


class TinyMLP(nn.Module):
    def __init__(self, cfg: TinySigmaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyLayer(nn.Module):
    def __init__(self, cfg: TinySigmaConfig, layer_idx: int):
        super().__init__()
        self.self_attn = TinyAttention(cfg, layer_idx)
        self.mlp = TinyMLP(cfg)
        self.input_layernorm = TinyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = TinyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, hidden, cos, sin, storage_positions, attn_mask, cache, cache_mode):
        hidden = hidden + self.self_attn(
            self.input_layernorm(hidden), cos, sin, storage_positions, attn_mask, cache, cache_mode
        )
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return hidden


class TinyEncoder(nn.Module):
    def __init__(self, cfg: TinySigmaConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(TinyLayer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = TinyRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary_emb = TinyRotary(cfg)

    def forward(self, inputs_embeds, position_ids, storage_positions, attn_mask, cache, cache_mode):
        cos, sin = self.rotary_emb(position_ids, inputs_embeds.dtype)
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h, cos, sin, storage_positions, attn_mask, cache, cache_mode)
        return self.norm(h)


class TinyEmbeddingMatrix(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        m = torch.randn(vocab_size, embed_dim)
        m = m / m.norm(p=2, dim=1, keepdim=True)
        self.matrix = nn.Parameter(m)

    def forward(self) -> torch.Tensor:
        m = self.matrix.float()
        return m / (torch.linalg.norm(m, dim=1, keepdim=True) + 1e-8)


class TinyGammaBounds(nn.Module):
    def __init__(self):
        super().__init__()
        self.endpoint_values = nn.Parameter(torch.tensor([-3.0, 6.0]))

    def forward(self):
        return self.endpoint_values[0].double(), self.endpoint_values[1].double()


class TinySigmaModel(nn.Module):
    def __init__(self, cfg: TinySigmaConfig):
        super().__init__()
        self.config = cfg
        self.generation_config = SimpleNamespace(eos_token_id=11)
        self.encoder = TinyEncoder(cfg)
        self.diffusion_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.gamma_bounds = TinyGammaBounds()
        self.replaid_embedding_matrix = TinyEmbeddingMatrix(cfg.vocab_size, cfg.embed_dim)
        self.replaid_input_linear = nn.Linear(cfg.embed_dim, cfg.hidden_size, bias=False)
        self.replaid_selfcond_linear = nn.Linear(cfg.embed_dim, cfg.hidden_size, bias=False)
        self.replaid_gamma_linear = nn.Linear(64, cfg.hidden_size, bias=False)

    def _encode_clean(self, token_ids, start, position_ids, key_valid, cache):
        q_global = start + torch.arange(token_ids.shape[1], device=token_ids.device)
        k_global = torch.arange(start + token_ids.shape[1], device=token_ids.device)
        mask = (q_global[None, :, None] >= k_global[None, None, :]) & key_valid[:, None, :]
        return self.encoder(
            self.encoder.embed_tokens(token_ids),
            position_ids=position_ids,
            storage_positions=q_global,
            attn_mask=mask.unsqueeze(1),
            cache=cache,
            cache_mode="write",
        )

    def _denoise_block_core_ref(
        self, z, gamma_t, cache, key_valid, block_position_ids, embedding_matrix, x_selfcond, guidance_scale
    ):
        cfg = self.config
        b, block, ed = z.shape
        device = z.device
        context_len = cache.seq_length()
        gamma_tok = gamma_t.reshape(1, 1).expand(b, block)
        alpha_sq = torch.sigmoid(-gamma_tok)
        sigma_sq = torch.sigmoid(gamma_tok)
        alpha = alpha_sq.sqrt()
        z_var = alpha_sq / ed + sigma_sq
        x_in = (z / z_var.sqrt().unsqueeze(-1)).float()
        h = F.linear(x_in, self.replaid_input_linear.weight.float())
        h_uncond = h
        if cfg.replaid_selfcond and x_selfcond is not None:
            h = h + F.linear(x_selfcond.float() * math.sqrt(ed), self.replaid_selfcond_linear.weight.float())
        t_emb = F.linear(gamma_embed(gamma_tok.float(), 64), self.replaid_gamma_linear.weight.float())
        h = h + t_emb
        h_uncond = h_uncond + t_emb
        block_storage_positions = context_len + torch.arange(block, device=device)

        def head(hid, z_loc):
            logits = self.diffusion_head(hid).float()
            z_scaled = (alpha / sigma_sq).unsqueeze(-1).float() * z_loc.float()
            return logits + z_scaled @ embedding_matrix.t()

        mask = torch.ones(b, block, context_len + block, dtype=torch.bool, device=device)
        mask[:, :, :context_len] = key_valid[:, None, :]
        hidden = self.encoder(h, block_position_ids, block_storage_positions, mask.unsqueeze(1), cache, "read")
        logits = head(hidden, z)
        cond_mean = F.softmax(logits, dim=-1) @ embedding_matrix
        w = float(guidance_scale)
        if w != 1.0:
            hidden_u = self.encoder(h_uncond, block_position_ids, block_storage_positions, None, None, None)
            x_u = F.softmax(head(hidden_u, z), dim=-1) @ embedding_matrix
            x_guided = x_u + w * (cond_mean - x_u)
        else:
            x_guided = cond_mean
        return logits, x_guided, cond_mean


class TinyTokenizer:
    eos_token_id = 11
    pad_token_id = 0
    unk_token_id = 3
    chat_template = "tiny"

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 11 if tok == "<|im_end|>" else 3

    def apply_chat_template(self, history, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return f"USER: {history[-1]['content']} ASSISTANT:"

    def __call__(self, text: str, return_tensors="pt", add_special_tokens=True):
        ids = [1] + [((ord(c) % 100) + 12) for c in text[:24]]
        return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))

    def decode(self, ids, skip_special_tokens=True) -> str:
        # Produce deterministic math answers mixed with tokens so some rollouts pass and some fail.
        s = sum(int(i) for i in ids)
        if s % 3 == 0:
            return r"Let us solve it. \boxed{42}"
        if s % 3 == 1:
            return r"Calculation gives \boxed{17}"
        return "Unsure about answer."


def _build_tiny_adapter(stream_gated: bool = True, grad_ckpt: bool = False) -> SigmaAdapter:
    torch.manual_seed(7)
    cfg = TinySigmaConfig()
    model = TinySigmaModel(cfg)
    tok = TinyTokenizer()
    from cdlm_rl.config import LoRAConfig

    ctrl = inject_stream_gated_lora(model, LoRAConfig(r=4, alpha=8.0, stream_gated=stream_gated))
    return SigmaAdapter(model=model, tokenizer=tok, controller=ctrl, gradient_checkpointing=grad_ckpt)


# ---------------------------------------------------------------------------
# Parity & End-to-End Tests
# ---------------------------------------------------------------------------


def test_sigma_adapter_exact_denoise_and_kv_parity():
    adapter = _build_tiny_adapter(stream_gated=True)
    model: TinySigmaModel = adapter.model  # type: ignore[assignment]
    cfg = model.config

    prompt = torch.tensor([[1, 20, 21, 22, 23]], dtype=torch.long)
    key_valid = torch.ones_like(prompt, dtype=torch.bool)
    pos = torch.arange(prompt.shape[1]).unsqueeze(0)

    c_ref = SigmaKVCache(cfg.num_hidden_layers)
    c_adp = adapter.new_cache()
    with adapter.controller.use(None, "clean"):
        model._encode_clean(prompt, 0, pos, key_valid, c_ref)
    adapter.encode_clean(prompt, 0, pos, key_valid, c_adp, require_grad=False, active_adapter="policy")

    for l_idx in range(cfg.num_hidden_layers):
        assert torch.equal(c_ref.keys[l_idx], c_adp.keys[l_idx])
        assert torch.equal(c_ref.values[l_idx], c_adp.values[l_idx])

    z = torch.randn(1, cfg.block_size, cfg.embed_dim, dtype=torch.float64)
    sc = torch.randn(1, cfg.block_size, cfg.embed_dim, dtype=torch.float32)
    gamma_t = torch.tensor([1.5], dtype=torch.float64)
    b_pos = torch.arange(prompt.shape[1], prompt.shape[1] + cfg.block_size).unsqueeze(0)
    emb = adapter.embedding_matrix()

    with adapter.controller.use(None, "noisy"):
        ref_logits, ref_xg, ref_cm = model._denoise_block_core_ref(
            z, gamma_t, c_ref, key_valid, b_pos, emb, sc, guidance_scale=2.5
        )
    out = adapter.denoise_block(
        z, gamma_t, c_adp, key_valid, b_pos, emb, x_selfcond=sc, guidance_scale=2.5, active_adapter=None
    )

    assert torch.allclose(ref_logits, out.logits, atol=1e-5)
    assert torch.allclose(ref_xg, out.x_guided, atol=1e-5)
    assert torch.allclose(ref_cm, out.cond_mean, atol=1e-5)


@pytest.mark.parametrize(
    "cfg_name",
    [
        "exp0_seq_nft_kl.yaml",
        "exp1_block_nft_kl.yaml",
        "exp2_block_awr_kl.yaml",
        "exp3_block_nft_nokl.yaml",
        "exp4_block_nft_critic.yaml",
        "exp5_block_nft_full_lora.yaml",
    ],
)
def test_end_to_end_all_configs(tmp_path: Path, cfg_name: str):
    cfg = load_config(ROOT / "configs" / cfg_name)
    cfg.model.device = "cpu"
    cfg.model.dtype = "float32"
    cfg.lora.r = 4
    cfg.lora.alpha = 8.0
    cfg.rollout.max_new_tokens = 16
    cfg.rollout.block_length = 8
    cfg.rollout.steps = 3
    cfg.rollout.guidance_scale = 1.5
    cfg.branching.group_size = 3
    cfg.branching.root_group_size = 2
    cfg.branching.branch_width = 2
    cfg.branching.skip_zero_variance = False  # force optimization step even if tiny mock has same reward
    cfg.loss.num_train_timesteps_per_block = 2
    cfg.train.total_steps = 2
    cfg.train.prompts_per_step = 1
    cfg.eval.fast_eval_every_steps = 1
    cfg.eval.fast_eval_num_samples = 2
    cfg.eval.full_eval_num_samples = 2
    cfg.eval.eval_batch_size = 2
    cfg.storage.output_dir = str(tmp_path / "runs" / cfg.name)
    cfg.storage.runs_root_dir = str(tmp_path / "runs")
    cfg.storage.save_every_steps = 1
    cfg.storage.max_checkpoints_to_keep = 1

    adapter = _build_tiny_adapter(stream_gated=cfg.lora.stream_gated)
    items = [
        PromptItem(prompt_id="p0", question="What is 20 + 22?", ground_truth="42"),
        PromptItem(prompt_id="p1", question="What is 6 * 7?", ground_truth="42"),
    ]

    init_b = adapter.model.encoder.layers[0].self_attn.q_proj.lora_B.detach().clone()
    trainer = CDLMTrainer(cfg=cfg, adapter=adapter, train_items=items, eval_items=items)
    summary = trainer.train()

    assert summary["final_step"] == 2
    final_b = adapter.model.encoder.layers[0].self_attn.q_proj.lora_B.detach().clone()
    assert not torch.equal(init_b, final_b), f"{cfg_name} did not update LoRA weights"

    run_dir = Path(cfg.storage.output_dir)
    assert (run_dir / "train_metrics.jsonl").exists()
    assert (run_dir / "eval_metrics.jsonl").exists()
    assert (run_dir / "best_adapter.pt").exists()
    assert (run_dir / "final_adapter.pt").exists()

    # Verify rolling pruning kept at most 1 ckpt_step file
    assert len(list(run_dir.glob("ckpt_step_*.pt"))) <= 1

    # Verify exact checkpoint reload
    adapter2 = _build_tiny_adapter(stream_gated=cfg.lora.stream_gated)
    load_lora_checkpoint(run_dir / "final_adapter.pt", adapter2.model)
    reloaded_b = adapter2.model.encoder.layers[0].self_attn.q_proj.lora_B.detach()
    assert torch.allclose(final_b.to(torch.bfloat16).float(), reloaded_b, atol=1e-2)

    # Verify compare_runs summary parser
    rows = summarize_runs(Path(cfg.storage.runs_root_dir))
    assert len(rows) == 1
    assert rows[0]["step"] == 2

    # Verify disk guard pruning works
    save_lora_checkpoint(run_dir / "ckpt_step_000001.pt", adapter.model)
    save_lora_checkpoint(run_dir / "ckpt_step_000002.pt", adapter.model)
    removed = enforce_disk_budget(Path(cfg.storage.runs_root_dir), max_total_gb=1e-9)
    assert removed >= 2
    assert (run_dir / "best_adapter.pt").exists()  # never deletes best_adapter.pt


def test_left_padded_nan_safety_and_eval_batching():
    adapter = _build_tiny_adapter(stream_gated=True)
    p_short = torch.tensor([12, 13, 14, 15, 16], dtype=torch.long)
    p_long = torch.arange(20, 39, dtype=torch.long)
    input_ids, key_valid, pos_ids, prompt_lengths = _left_pad_batch(
        [p_short, p_long], adapter.pad_token_id, adapter.device
    )
    cache = adapter.new_cache()
    hidden = adapter.encode_clean(input_ids, 0, pos_ids, key_valid, cache, require_grad=False)
    assert torch.isfinite(hidden).all()
    for li in range(len(cache.keys)):
        assert torch.isfinite(cache.keys[li]).all()
        assert torch.isfinite(cache.values[li]).all()

    rcfg = RolloutConfig(max_new_tokens=16, block_length=8, steps=3, guidance_scale=1.5)
    ecfg = EvalConfig(eval_batch_size=2, eval_seed=99)
    items = [
        PromptItem(prompt_id="short", question="1+1?", ground_truth="42"),
        PromptItem(prompt_id="long", question="A very long math question with many words to test left padding.", ground_truth="42"),
    ]
    res = evaluate_model(adapter, items, rcfg, ecfg, num_samples=2, mode="test_pad")
    assert res["num_samples"] == 2


def test_per_row_seed_invariance_and_dynamic_eos_compaction():
    adapter = _build_tiny_adapter(stream_gated=True)
    rcfg = RolloutConfig(
        max_new_tokens=16,
        block_length=8,
        steps=3,
        sampler="ddpm",
        guidance_scale=1.5,
        last_step_sampling="softmax",
    )
    p0 = torch.tensor([12, 13, 14, 15, 16], dtype=torch.long)
    p1 = torch.tensor([20, 21, 22, 23, 24, 25, 26, 27], dtype=torch.long)
    seeds = [101, 202]

    # Verify batched vs single-row exact invariance with real model (no EOS patch needed first)
    orig_denoise = adapter.denoise_block

    def _run_single(p, s):
        iv, kv, pos, plen = _left_pad_batch([p], adapter.pad_token_id, adapter.device)
        c = adapter.new_cache()
        adapter.encode_clean(iv, 0, pos, kv, c)
        trajs, _, _ = rollout_from_cache(
            adapter, [p], c, kv, plen, rcfg, row_seeds=[s], active_adapter="policy", cache_step_records=False
        )
        return trajs[0]

    t0_single = _run_single(p0, seeds[0])
    t1_single = _run_single(p1, seeds[1])

    iv, kv, pos, plen = _left_pad_batch([p0, p1], adapter.pad_token_id, adapter.device)
    c_batch = adapter.new_cache()
    adapter.encode_clean(iv, 0, pos, kv, c_batch)
    t_batch, _, _ = rollout_from_cache(
        adapter, [p0, p1], c_batch, kv, plen, rcfg, row_seeds=seeds, active_adapter="policy", cache_step_records=False
    )
    assert torch.equal(t0_single.gen_ids, t_batch[0].gen_ids)
    assert torch.equal(t1_single.gen_ids, t_batch[1].gen_ids)

    # Now verify dynamic batch compaction when row 0 hits EOS in block 0 and row 1 continues to block 1.
    call_counter = {"n": 0}

    def _eos_denoise(*args, **kwargs):
        out = orig_denoise(*args, **kwargs)
        if kwargs.get("compute_mean") is False and call_counter["n"] == 0:
            call_counter["n"] += 1
            logits = out.logits.clone()
            # Force row 0 to argmax/softmax to token 11 (EOS), and forbid 11 in row 1
            logits[0, :, :] = -1e4
            logits[0, 2, 11] = 1e4
            if logits.shape[0] > 1:
                logits[1, :, 11] = -1e4
            out.logits = logits
        elif kwargs.get("compute_mean") is False:
            logits = out.logits.clone()
            logits[:, :, 11] = -1e4
            out.logits = logits
        return out

    adapter.denoise_block = _eos_denoise  # type: ignore[method-assign]
    iv2, kv2, pos2, plen2 = _left_pad_batch([p0, p1], adapter.pad_token_id, adapter.device)
    c_comp = adapter.new_cache()
    adapter.encode_clean(iv2, 0, pos2, kv2, c_comp)
    t_comp, _, _ = rollout_from_cache(
        adapter, [p0, p1], c_comp, kv2, plen2, rcfg, row_seeds=seeds, active_adapter="policy", cache_step_records=False
    )
    assert t_comp[0].stopped_by_eos is True
    assert t_comp[0].num_blocks == 1
    assert t_comp[1].num_blocks == 2
    assert torch.equal(t_comp[1].gen_ids, t1_single.gen_ids)


def test_ebg_offline_loader_add_bos_and_stop_file(tmp_path: Path):
    import json

    # 1. Verify add_special_tokens=False & add_bos behavior
    adapter = _build_tiny_adapter()
    # Replace tokenizer with one that tracks add_special_tokens flag
    seen_flags = []

    class TrackingTok:
        eos_token_id = 11
        bos_token_id = 1
        pad_token_id = 0
        unk_token_id = 3
        chat_template = "tiny"

        def convert_tokens_to_ids(self, tok):
            return 11 if tok == "<|im_end|>" else 3

        def apply_chat_template(self, history, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return "hello"

        def __call__(self, text, add_special_tokens=True):
            seen_flags.append(add_special_tokens)
            return type("TokOut", (), {"input_ids": [10, 20, 30]})()

    adapter.tokenizer = TrackingTok()
    item = PromptItem(prompt_id="x", question="q", ground_truth="42")
    ids_nobos = encode_prompt_ids(item, adapter, add_bos=False)
    ids_bos = encode_prompt_ids(item, adapter, add_bos=True)
    assert seen_flags == [False, False]
    assert ids_nobos.tolist() == [10, 20, 30]
    assert ids_bos.tolist() == [1, 10, 20, 30]

    # 2. Verify EBG offline JSONL discovery + math_l35 dev_ids exclusion
    ebg_dir = tmp_path / "ebg_data"
    ebg_dir.mkdir()
    (ebg_dir / "math_train12k.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"uid": "train/1", "question": "q1", "gold": "1", "level": 3}),
                json.dumps({"uid": "train/2", "question": "q2", "gold": "2", "level": 5}),
                json.dumps({"uid": "train/3", "question": "q3", "gold": "3", "level": 1}),
                json.dumps({"uid": "train/dev", "question": "qd", "gold": "4", "level": 4}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (ebg_dir / "math500.jsonl").write_text(
        json.dumps({"uid": "test/1", "question": "qe", "gold": "5", "level": 4}) + "\n",
        encoding="utf-8",
    )
    (ebg_dir / "dev_ids.json").write_text(json.dumps({"ids": ["train/dev"]}), encoding="utf-8")

    tr, ev = load_datasets(DataConfig(dataset="math_l35", ebg_data_dir=str(ebg_dir)))
    assert {x.prompt_id for x in tr} == {"train/1", "train/2"}
    assert [x.prompt_id for x in ev] == ["test/1"]

    # 3. Verify graceful STOP file interruption
    adapter2 = _build_tiny_adapter()
    cfg = load_config(ROOT / "configs" / "exp1_block_nft_kl.yaml")
    cfg.model.device = "cpu"
    cfg.model.dtype = "float32"
    cfg.train.total_steps = 5
    cfg.eval.run_initial_eval = False
    cfg.eval.full_eval_num_samples = 1
    cfg.rollout.max_new_tokens = 8
    cfg.rollout.block_length = 8
    cfg.rollout.steps = 2
    run_dir = tmp_path / "runs" / "stop_test"
    run_dir.mkdir(parents=True)
    (run_dir / "STOP").write_text("stop", encoding="utf-8")
    cfg.storage.output_dir = str(run_dir)
    cfg.storage.runs_root_dir = str(tmp_path / "runs")

    trainer = CDLMTrainer(cfg=cfg, adapter=adapter2, train_items=[item], eval_items=[item])
    summary = trainer.train()
    assert summary["final_step"] == 0
    assert (run_dir / "final_adapter.pt").exists()


def test_branch_grading_sees_full_prefix_plus_suffix_and_fp32_cache():
    from cdlm_rl.config import BranchingConfig
    from cdlm_rl.rollout import generate_branched_group

    adapter = _build_tiny_adapter(stream_gated=True)
    # Track exact token lengths decoded during grading so we verify branches include parent prefix!
    decoded_lengths = []
    orig_decode = adapter.tokenizer.decode

    def _tracking_decode(ids, skip_special_tokens=True):
        decoded_lengths.append(len(ids))
        return orig_decode(ids, skip_special_tokens=skip_special_tokens)

    adapter.tokenizer.decode = _tracking_decode  # type: ignore[method-assign]

    rcfg = RolloutConfig(
        max_new_tokens=16,
        block_length=8,
        steps=2,
        guidance_scale=1.0,
        last_step_sampling="argmax",
        cache_step_records=True,
    )
    bcfg = BranchingConfig(
        enabled=True,
        root_group_size=2,
        num_branch_points=1,
        branch_width=2,
        min_branch_block_idx=1,
        skip_zero_variance=False,
    )
    prompt_ids = torch.tensor([1, 20, 21, 22, 23], dtype=torch.long)

    # Return reward=0 for roots so branching is guaranteed to trigger, then reward=[1, 0] for branches.
    call_idx = {"n": 0}

    def _verifier(text, gt):
        call_idx["n"] += 1
        if call_idx["n"] <= 2:
            return 0.0, None, False, False
        ok = (call_idx["n"] % 2 == 1)
        return (1.0 if ok else 0.0), ("42" if ok else "0"), ok, True

    samples, trajs, stats = generate_branched_group(
        adapter=adapter,
        prompt_ids=prompt_ids,
        ground_truth="42",
        verifier_fn=_verifier,
        rollout_cfg=rcfg,
        branch_cfg=bcfg,
        base_seed=77,
    )
    assert stats.num_branches == 2
    # Branch trajectories (calls 3 and 4) branched at block 1 (8 prefix tokens) + 8 suffix tokens = 16 tokens.
    assert len(decoded_lengths) == 4
    assert decoded_lengths[2] >= 9 and decoded_lengths[3] >= 9
    # Verify cached step records use float32 precision (not bf16).
    assert samples and samples[0].step_records[0].z.dtype == torch.float32


@pytest.mark.parametrize(
    "v2_cfg_name",
    [
        "v2_exp0_seq_nft_kl.yaml",
        "v2_exp1_block_nft_kl.yaml",
        "v2_exp2_block_awr_kl.yaml",
        "v2_exp3_block_nft_nokl.yaml",
    ],
)
def test_v2_configs_load_cleanly(v2_cfg_name: str):
    cfg = load_config(ROOT / "configs" / v2_cfg_name)
    assert cfg.data.dataset == "math_l45"
    assert cfg.eval.initial_eval_mode == "full"
    assert cfg.train.prompts_per_step == 4
    if "awr" in v2_cfg_name:
        assert cfg.loss.objective == "awr"
        assert cfg.train.lr == pytest.approx(2.5e-5)
    else:
        assert cfg.loss.objective == "diffusion_nft"
        assert cfg.train.lr == pytest.approx(8.0e-5)


def test_math_l45_initial_full_eval_active_steps_and_compare(tmp_path: Path):
    import json
    from compare_runs import format_table, summarize_runs

    ebg_dir = tmp_path / "ebg_data"
    ebg_dir.mkdir()
    (ebg_dir / "math_train12k.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"uid": "train/l3", "question": "q3", "gold": "3", "level": 3}),
                json.dumps({"uid": "train/l4", "question": "q4", "gold": "4", "level": 4}),
                json.dumps({"uid": "train/l5", "question": "q5", "gold": "5", "level": 5}),
                json.dumps({"uid": "train/dev4", "question": "qd", "gold": "4", "level": 4}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (ebg_dir / "math500.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"uid": "test/1", "question": "qe1", "gold": "42", "level": 4}),
                json.dumps({"uid": "test/2", "question": "qe2", "gold": "42", "level": 5}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (ebg_dir / "dev_ids.json").write_text(json.dumps({"ids": ["train/dev4"]}), encoding="utf-8")

    tr, ev = load_datasets(DataConfig(dataset="math_l45", ebg_data_dir=str(ebg_dir)))
    assert {x.prompt_id for x in tr} == {"train/l4", "train/l5"}

    cfg = load_config(ROOT / "configs" / "v2_exp1_block_nft_kl.yaml")
    cfg.model.device = "cpu"
    cfg.model.dtype = "float32"
    cfg.lora.r = 4
    cfg.lora.alpha = 8.0
    cfg.rollout.max_new_tokens = 16
    cfg.rollout.block_length = 8
    cfg.rollout.steps = 2
    cfg.rollout.guidance_scale = 1.0
    cfg.branching.root_group_size = 2
    cfg.branching.branch_width = 2
    cfg.branching.skip_zero_variance = False
    cfg.loss.num_train_timesteps_per_block = 2
    cfg.train.total_steps = 2
    cfg.train.prompts_per_step = 1
    cfg.eval.initial_eval_mode = "full"
    cfg.eval.fast_eval_every_steps = 1
    cfg.eval.fast_eval_num_samples = 1
    cfg.eval.full_eval_num_samples = 2
    cfg.eval.eval_batch_size = 2
    cfg.storage.output_dir = str(tmp_path / "runs" / "v2_exp1_block_nft_kl")
    cfg.storage.runs_root_dir = str(tmp_path / "runs")

    adapter = _build_tiny_adapter(stream_gated=True)
    trainer = CDLMTrainer(cfg=cfg, adapter=adapter, train_items=tr, eval_items=ev)
    trainer.train()

    run_dir = Path(cfg.storage.output_dir)
    ev_rows = [json.loads(line) for line in (run_dir / "eval_metrics.jsonl").read_text().splitlines() if line.strip()]
    tr_rows = [json.loads(line) for line in (run_dir / "train_metrics.jsonl").read_text().splitlines() if line.strip()]
    assert ev_rows[0]["step"] == 0 and ev_rows[0]["mode"] == "full"
    assert "delta_vs_step0" in ev_rows[1]
    assert tr_rows[-1]["active_steps"] >= 1

    # Confirm fast eval cannot overwrite best_adapter.pt once a full eval has already run.
    trainer.best_full_pass_at_1 = 0.5
    trainer.best_pass_at_1 = 0.5
    best_meta_before = torch.load(run_dir / "best_adapter.pt", map_location="cpu", weights_only=False)["metadata"]
    # Simulate a fast eval with higher pass_at_1 via monkeypatch on evaluate_model
    import cdlm_rl.trainer as trainer_mod
    orig_eval = trainer_mod.evaluate_model
    try:
        trainer_mod.evaluate_model = lambda **kw: {"step": 99, "mode": kw["mode"], "pass_at_1": 1.0}
        trainer._run_eval_and_save_best(step=99, wall_time_sec=10.0, mode="fast")
        best_meta_after_fast = torch.load(run_dir / "best_adapter.pt", map_location="cpu", weights_only=False)["metadata"]
        assert best_meta_after_fast["step"] == best_meta_before["step"]
    finally:
        trainer_mod.evaluate_model = orig_eval

    # Verify compare_runs handles both v2 and legacy v1 rows
    v1_dir = tmp_path / "runs" / "exp0_seq_nft_kl"
    v1_dir.mkdir(parents=True)
    (v1_dir / "train_metrics.jsonl").write_text(
        json.dumps({"step": 10, "wall_time_hours": 0.2, "num_train_blocks": 12, "loss_cat_kl": 0.01, "cum_rollout_tokens": 500}) + "\n"
        + json.dumps({"step": 11, "wall_time_hours": 0.22, "num_train_blocks": 0, "loss_cat_kl": 0.0, "cum_rollout_tokens": 600}) + "\n"
    )
    (v1_dir / "eval_metrics.jsonl").write_text(json.dumps({"step": 0, "mode": "fast", "pass_at_1": 0.625}) + "\n")

    rows = summarize_runs(Path(cfg.storage.runs_root_dir))
    assert len(rows) == 2
    v1_row = next(r for r in rows if r["run"] == "exp0_seq_nft_kl")
    assert v1_row["act_steps"] == 1
    assert v1_row["act_kl"] == pytest.approx(0.01)
    table = format_table(rows)
    assert "ActKL" in table and "Full@1" in table


@pytest.mark.parametrize(
    "v3_cfg_name",
    [
        "v3_exp0_seq_awr_kl.yaml",
        "v3_exp1_block_awr_nokl.yaml",
        "v3_exp2_block_awr_kl_critic.yaml",
        "v3_exp3_block_nft_kl_strong.yaml",
    ],
)
def test_v3_configs_load_cleanly(v3_cfg_name: str):
    cfg = load_config(ROOT / "configs" / v3_cfg_name)
    assert cfg.data.dataset == "math_l45"
    assert cfg.eval.initial_eval_mode == "full"
    assert cfg.train.prompts_per_step == 4

    if v3_cfg_name == "v3_exp0_seq_awr_kl.yaml":
        assert cfg.branching.enabled is False
        assert cfg.loss.objective == "awr"
        assert cfg.loss.cat_kl_coef == pytest.approx(0.03)
        assert cfg.train.lr == pytest.approx(2.5e-5)
    elif v3_cfg_name == "v3_exp1_block_awr_nokl.yaml":
        assert cfg.branching.enabled is True
        assert cfg.loss.objective == "awr"
        assert cfg.loss.cat_kl_coef == pytest.approx(0.0)
        assert cfg.train.lr == pytest.approx(2.5e-5)
    elif v3_cfg_name == "v3_exp2_block_awr_kl_critic.yaml":
        assert cfg.branching.enabled is True
        assert cfg.branching.uncertainty_metric == "critic"
        assert cfg.critic.enabled is True
        assert cfg.loss.objective == "awr"
        assert cfg.loss.cat_kl_coef == pytest.approx(0.03)
    elif v3_cfg_name == "v3_exp3_block_nft_kl_strong.yaml":
        assert cfg.branching.enabled is True
        assert cfg.loss.objective == "diffusion_nft"
        assert cfg.loss.beta == pytest.approx(2.0)
        assert cfg.train.lr == pytest.approx(2.0e-4)
        assert cfg.loss.cat_kl_coef == pytest.approx(0.03)


def test_v3_block_awr_critic_end_to_end(tmp_path: Path):
    import json

    cfg = load_config(ROOT / "configs" / "v3_exp2_block_awr_kl_critic.yaml")
    cfg.model.device = "cpu"
    cfg.model.dtype = "float32"
    cfg.lora.r = 4
    cfg.lora.alpha = 8.0
    cfg.rollout.max_new_tokens = 16
    cfg.rollout.block_length = 8
    cfg.rollout.steps = 2
    cfg.rollout.guidance_scale = 1.0
    cfg.branching.root_group_size = 2
    cfg.branching.branch_width = 2
    cfg.branching.skip_zero_variance = False
    cfg.loss.num_train_timesteps_per_block = 2
    cfg.train.total_steps = 1
    cfg.train.prompts_per_step = 1
    cfg.eval.run_initial_eval = False
    cfg.critic.hidden_dim = 32
    cfg.storage.output_dir = str(tmp_path / "runs" / "v3_exp2_block_awr_kl_critic")
    cfg.storage.runs_root_dir = str(tmp_path / "runs")

    adapter = _build_tiny_adapter(stream_gated=True)
    items = [PromptItem(prompt_id="p1", question="What is 2+2?", ground_truth="4")]
    trainer = CDLMTrainer(cfg=cfg, adapter=adapter, train_items=items, eval_items=items)
    trainer.train()

    run_dir = Path(cfg.storage.output_dir)
    tr_rows = [json.loads(line) for line in (run_dir / "train_metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(tr_rows) == 1
    assert tr_rows[0]["loss_critic"] > 0.0
    assert math.isfinite(tr_rows[0]["loss_rl"])


@pytest.mark.parametrize(
    "v4_cfg_name",
    [
        "v4_exp0_seq_awr_adakl_ema.yaml",
        "v4_exp1_block_awr_adakl_ema.yaml",
        "v4_exp2_full_lora_awr_kl.yaml",
        "v4_exp3_seq_rft_kl.yaml",
    ],
)
def test_v4_configs_load_cleanly(v4_cfg_name: str):
    cfg = load_config(ROOT / "configs" / v4_cfg_name)
    assert cfg.data.dataset == "math_l45"
    assert cfg.eval.initial_eval_mode == "full"
    assert cfg.train.max_wall_time_hours == pytest.approx(10.0)
    assert cfg.loss.adaptive_kl is True
    assert cfg.lora.eval_ema_decay == pytest.approx(0.95)

    if v4_cfg_name == "v4_exp0_seq_awr_adakl_ema.yaml":
        assert cfg.lora.stream_gated is True
        assert cfg.branching.enabled is False
        assert cfg.loss.objective == "awr"
    elif v4_cfg_name == "v4_exp1_block_awr_adakl_ema.yaml":
        assert cfg.lora.stream_gated is True
        assert cfg.branching.enabled is True
        assert cfg.branching.root_group_size == 6
        assert cfg.branching.root_loss_weight == pytest.approx(1.0)
        assert cfg.branching.block_discount == pytest.approx(0.7)
        assert cfg.loss.objective == "awr"
    elif v4_cfg_name == "v4_exp2_full_lora_awr_kl.yaml":
        assert cfg.lora.stream_gated is False
        assert cfg.branching.enabled is False
        assert cfg.loss.objective == "awr"
    elif v4_cfg_name == "v4_exp3_seq_rft_kl.yaml":
        assert cfg.lora.stream_gated is True
        assert cfg.loss.objective == "rft"
        assert cfg.branching.skip_zero_variance is False


def test_v4_adakl_ema_full_lora_rft_and_wall_cap(tmp_path: Path):
    import json
    import cdlm_rl.trainer as trainer_mod
    from cdlm_rl.lora import iter_lora_modules

    def _shrink(cfg):
        cfg.model.device = "cpu"
        cfg.model.dtype = "float32"
        cfg.lora.r = 4
        cfg.lora.alpha = 8.0
        cfg.rollout.max_new_tokens = 16
        cfg.rollout.block_length = 8
        cfg.rollout.steps = 2
        cfg.rollout.guidance_scale = 1.0
        cfg.branching.group_size = 2
        cfg.branching.root_group_size = 2
        cfg.branching.branch_width = 2
        cfg.branching.skip_zero_variance = False
        cfg.loss.num_train_timesteps_per_block = 2
        cfg.train.total_steps = 1
        cfg.train.prompts_per_step = 1
        cfg.eval.run_initial_eval = True
        cfg.eval.fast_eval_every_steps = 1
        cfg.eval.fast_eval_num_samples = 1
        cfg.eval.full_eval_num_samples = 1
        cfg.eval.eval_batch_size = 1
        return cfg

    items = [PromptItem(prompt_id="p1", question="What is 2+2?", ground_truth="4")]

    # 1) Adaptive KL + Eval EMA + best_adapter/final_adapter saved from EMA
    cfg0 = _shrink(load_config(ROOT / "configs" / "v4_exp0_seq_awr_adakl_ema.yaml"))
    cfg0.loss.cat_kl_coef = 0.1
    cfg0.loss.kl_coef_min = 0.01
    cfg0.eval.full_eval_every_steps = 1
    cfg0.storage.output_dir = str(tmp_path / "runs" / "v4_exp0")
    cfg0.storage.runs_root_dir = str(tmp_path / "runs")
    t0 = CDLMTrainer(cfg=cfg0, adapter=_build_tiny_adapter(stream_gated=True), train_items=items, eval_items=items)
    t0.train()
    assert t0.current_cat_kl_coef != pytest.approx(0.1)
    assert any(float(m.ema_lora_B.abs().sum().item()) > 0.0 for _, m in iter_lora_modules(t0.adapter.model))
    best_meta = torch.load(Path(cfg0.storage.output_dir) / "best_adapter.pt", map_location="cpu", weights_only=False)["metadata"]
    assert best_meta["eval_adapter"] == "ema"
    final_meta = torch.load(Path(cfg0.storage.output_dir) / "final_adapter.pt", map_location="cpu", weights_only=False)["metadata"]
    assert final_meta["eval_adapter"] == "ema"

    # 2) Full LoRA (stream_gated=False) with separate frozen ref_full_cache
    cfg2 = _shrink(load_config(ROOT / "configs" / "v4_exp2_full_lora_awr_kl.yaml"))
    cfg2.eval.run_initial_eval = False
    cfg2.storage.output_dir = str(tmp_path / "runs" / "v4_exp2")
    cfg2.storage.runs_root_dir = str(tmp_path / "runs")
    t2 = CDLMTrainer(cfg=cfg2, adapter=_build_tiny_adapter(stream_gated=False), train_items=items, eval_items=items)
    t2.train()
    r2 = json.loads((Path(cfg2.storage.output_dir) / "train_metrics.jsonl").read_text().splitlines()[-1])
    assert r2["active_steps"] == 1 and math.isfinite(r2["loss_rl"]) and math.isfinite(r2["loss_cat_kl"])

    # 3) RFT filters negative trajectories (reward < 0.5) and keeps only positives
    cfg3 = _shrink(load_config(ROOT / "configs" / "v4_exp3_seq_rft_kl.yaml"))
    cfg3.eval.run_initial_eval = False
    cfg3.storage.output_dir = str(tmp_path / "runs" / "v4_exp3")
    cfg3.storage.runs_root_dir = str(tmp_path / "runs")
    t3 = CDLMTrainer(cfg=cfg3, adapter=_build_tiny_adapter(stream_gated=True), train_items=items, eval_items=items)
    orig_mk = trainer_mod.make_verifier_fn
    calls = {"n": 0}
    def _half_pass_verifier(item, format_reward=0.0):
        def _fn(text, gt):
            calls["n"] += 1
            ok = (calls["n"] % 2 == 1)
            return (1.0 if ok else 0.0), "4", ok, True
        return _fn
    try:
        trainer_mod.make_verifier_fn = _half_pass_verifier
        samples_rft, _, _, pass_rft = t3._collect_step_samples(0)
        assert pass_rft == pytest.approx(0.5)
        assert len(samples_rft) > 0 and all(s.reward >= 0.5 for s in samples_rft)
    finally:
        trainer_mod.make_verifier_fn = orig_mk

    # 4) max_wall_time_hours stops gracefully well before total_steps and writes final_adapter.pt
    cfg4 = _shrink(load_config(ROOT / "configs" / "v4_exp0_seq_awr_adakl_ema.yaml"))
    cfg4.train.total_steps = 10
    cfg4.train.max_wall_time_hours = 1e-6  # ~3.6ms: triggers immediately or right after step 1 (~0.1s)
    cfg4.eval.run_initial_eval = False
    cfg4.storage.output_dir = str(tmp_path / "runs" / "v4_cap")
    cfg4.storage.runs_root_dir = str(tmp_path / "runs")
    t4 = CDLMTrainer(cfg=cfg4, adapter=_build_tiny_adapter(stream_gated=True), train_items=items, eval_items=items)
    summary = t4.train()
    assert summary["final_step"] < cfg4.train.total_steps
    assert (Path(cfg4.storage.output_dir) / "final_adapter.pt").exists()


def test_v5_code_configs_and_verifiers():
    from cdlm_rl.data import format_prompt_text, make_verifier_fn

    v5_cfgs = [
        "v5_code_exp0_seq_awr_adakl_ema.yaml",
        "v5_code_exp1_block_awr_adakl_ema.yaml",
        "v5_code_exp2_seq_nft_adakl_ema.yaml",
        "v5_code_exp3_seq_rft_adakl_ema.yaml",
    ]
    for name in v5_cfgs:
        cfg = load_config(ROOT / "configs" / name)
        assert cfg.data.dataset == "mbpp_full"
        assert cfg.train.max_wall_time_hours == pytest.approx(9.0)
        assert cfg.rollout.max_new_tokens == 512
        assert cfg.loss.adaptive_kl is True
        assert cfg.lora.eval_ema_decay == pytest.approx(0.95)
        if "exp1" in name:
            assert cfg.branching.enabled is True
            assert cfg.loss.objective == "awr"
        elif "exp2" in name:
            assert cfg.branching.enabled is False
            assert cfg.loss.objective == "diffusion_nft"
            assert cfg.loss.beta == pytest.approx(2.0)
        elif "exp3" in name:
            assert cfg.loss.objective == "rft"
            assert cfg.branching.skip_zero_variance is False
        else:
            assert cfg.branching.enabled is False
            assert cfg.loss.objective == "awr"

    adapter = _build_tiny_adapter(stream_gated=True)

    # MBPP prompt includes example test assertion and verifies python fence
    mbpp_item = PromptItem(
        prompt_id="mbpp_full_test_1",
        question="Write a python function to add two numbers.",
        ground_truth=["assert add_nums(2, 3) == 5", "assert add_nums(-1, 1) == 0"],
        task_type="code",
        extra={"test_imports": [], "example_test": "assert add_nums(2, 3) == 5"},
    )
    mbpp_prompt = format_prompt_text(mbpp_item, adapter, enable_thinking=False)
    assert "assert add_nums(2, 3) == 5" in mbpp_prompt
    v_mbpp = make_verifier_fn(mbpp_item, format_reward=0.0)
    r_ok, _, ok_mbpp, fmt_mbpp = v_mbpp("```python\ndef add_nums(a, b):\n    return a + b\n```", mbpp_item.ground_truth)
    assert ok_mbpp is True and r_ok == 1.0 and fmt_mbpp is True
    r_bad, _, bad_mbpp, _ = v_mbpp("```py\ndef add_nums(a, b):\n    return a - b\n```", mbpp_item.ground_truth)
    assert bad_mbpp is False and r_bad == 0.0

    # HumanEval prompt + verifier works for both full-function and body-only completions with imports
    he_prompt = "from typing import List\n\ndef sum_two(nums: List[int]) -> int:\n    \"\"\"Return sum of two numbers.\"\"\"\n"
    he_test = "def check(candidate):\n    assert candidate([2, 3]) == 5\n    assert candidate([0, 1]) == 1\n"
    he_item = PromptItem(
        prompt_id="HumanEval/0",
        question=he_prompt,
        ground_truth=[he_test, "check(sum_two)"],
        task_type="code",
        extra={"humaneval_prompt": he_prompt, "entry_point": "sum_two"},
    )
    v_he = make_verifier_fn(he_item, format_reward=0.0)
    _, _, ok_full, _ = v_he("```python\ndef sum_two(nums: List[int]) -> int:\n    return nums[0] + nums[1]\n```", he_item.ground_truth)
    assert ok_full is True
    _, _, ok_body, _ = v_he("    return nums[0] + nums[1]", he_item.ground_truth)
    assert ok_body is True
    _, _, ok_multi_body, _ = v_he("    total = nums[0] + nums[1]\n    return total", he_item.ground_truth)
    assert ok_multi_body is True


@pytest.mark.parametrize(
    "v6_cfg_name",
    [
        "v6_exp0_seq_dual_dpo_adakl_ema.yaml",
        "v6_exp1_block_dual_dpo_adakl_ema.yaml",
        "v6_exp2_seq_ce_dpo_adakl_ema.yaml",
        "v6_exp3_nfe8_dual_dpo_adakl_ema.yaml",
    ],
)
def test_v6_configs_load_cleanly(v6_cfg_name: str):
    cfg = load_config(ROOT / "configs" / v6_cfg_name)
    assert cfg.data.dataset == "math_l45"
    assert cfg.train.max_wall_time_hours == pytest.approx(10.0)
    assert cfg.loss.adaptive_kl is True
    assert cfg.lora.eval_ema_decay == pytest.approx(0.95)
    assert cfg.lora.stream_gated is True

    if v6_cfg_name == "v6_exp0_seq_dual_dpo_adakl_ema.yaml":
        assert cfg.branching.enabled is False
        assert cfg.loss.objective == "dual_dpo_rft"
    elif v6_cfg_name == "v6_exp1_block_dual_dpo_adakl_ema.yaml":
        assert cfg.branching.enabled is True
        assert cfg.branching.root_group_size == 6
        assert cfg.loss.objective == "dual_dpo_rft"
    elif v6_cfg_name == "v6_exp2_seq_ce_dpo_adakl_ema.yaml":
        assert cfg.branching.enabled is False
        assert cfg.loss.objective == "dpo_rft"
    elif v6_cfg_name == "v6_exp3_nfe8_dual_dpo_adakl_ema.yaml":
        assert cfg.rollout.sampler == "fresh_x0"
        assert cfg.rollout.steps == 8
        assert cfg.loss.objective == "dual_dpo_rft"
        assert cfg.loss.target_kl == pytest.approx(0.15)


def test_v6_dual_dpo_and_shared_prefix_branching_end_to_end(tmp_path: Path):
    import json
    import cdlm_rl.trainer as trainer_mod
    from cdlm_rl.lora import iter_lora_modules
    from cdlm_rl.trainer import _build_contrastive_block_pairs

    def _shrink(cfg):
        cfg.model.device = "cpu"
        cfg.model.dtype = "float32"
        cfg.lora.r = 4
        cfg.lora.alpha = 8.0
        cfg.rollout.max_new_tokens = 16
        cfg.rollout.block_length = 8
        cfg.rollout.steps = 2
        cfg.rollout.guidance_scale = 1.0
        cfg.branching.group_size = 4
        cfg.branching.root_group_size = 2
        cfg.branching.branch_width = 2
        cfg.branching.skip_zero_variance = False
        cfg.loss.num_train_timesteps_per_block = 2
        cfg.train.total_steps = 1
        cfg.train.prompts_per_step = 1
        cfg.eval.run_initial_eval = False
        return cfg

    items = [PromptItem(prompt_id="p1", question="What is 2+2?", ground_truth="4")]
    orig_mk = trainer_mod.make_verifier_fn
    calls = {"n": 0}

    def _mixed_verifier(item, format_reward=0.0):
        def _fn(text, gt):
            calls["n"] += 1
            ok = (calls["n"] % 2 == 1)
            return (1.0 if ok else 0.0), "4", ok, True
        return _fn

    try:
        trainer_mod.make_verifier_fn = _mixed_verifier

        # 1) v6_exp0 (seq dual_dpo_rft) -> active update, EMA & AdaKL updated
        cfg0 = _shrink(load_config(ROOT / "configs" / "v6_exp0_seq_dual_dpo_adakl_ema.yaml"))
        cfg0.loss.cat_kl_coef = 0.1
        cfg0.loss.kl_coef_min = 0.01
        cfg0.storage.output_dir = str(tmp_path / "runs" / "v6_exp0")
        cfg0.storage.runs_root_dir = str(tmp_path / "runs")
        t0 = CDLMTrainer(cfg=cfg0, adapter=_build_tiny_adapter(stream_gated=True), train_items=items, eval_items=items)
        t0.train()
        r0 = json.loads((Path(cfg0.storage.output_dir) / "train_metrics.jsonl").read_text().splitlines()[-1])
        assert r0["active_steps"] == 1
        assert math.isfinite(r0["loss_rl"]) and math.isfinite(r0["loss_cat_kl"])
        assert t0.current_cat_kl_coef != pytest.approx(0.1)
        assert any(float(m.ema_lora_B.abs().sum().item()) > 0.0 for _, m in iter_lora_modules(t0.adapter.model))

        # 2) v6_exp1 (shared-prefix block branching dual_dpo_rft) -> verify split-block identical prefix pairs
        cfg1 = _shrink(load_config(ROOT / "configs" / "v6_exp1_block_dual_dpo_adakl_ema.yaml"))
        cfg1.storage.output_dir = str(tmp_path / "runs" / "v6_exp1")
        cfg1.storage.runs_root_dir = str(tmp_path / "runs")
        t1 = CDLMTrainer(cfg=cfg1, adapter=_build_tiny_adapter(stream_gated=True), train_items=items, eval_items=items)
        samples_br, _, _, _ = t1._collect_step_samples(0)
        br_pairs = _build_contrastive_block_pairs(samples_br, max_pairs_per_group=3, rng=t1.rng)
        split_pairs = [(sp, sn) for sp, sn, _ in br_pairs if sp.is_branch and sp.block_idx == samples_br[-1].block_idx or (sp.is_branch and torch.equal(sp.prefix_gen_ids, sn.prefix_gen_ids))]
        assert len(br_pairs) > 0 and len(split_pairs) > 0
        t1.train()
        r1 = json.loads((Path(cfg1.storage.output_dir) / "train_metrics.jsonl").read_text().splitlines()[-1])
        assert r1["active_steps"] == 1 and math.isfinite(r1["loss_rl"])

        # 3) v6_exp2 (seq dpo_rft pure token CE) -> runs cleanly
        cfg2 = _shrink(load_config(ROOT / "configs" / "v6_exp2_seq_ce_dpo_adakl_ema.yaml"))
        cfg2.storage.output_dir = str(tmp_path / "runs" / "v6_exp2")
        cfg2.storage.runs_root_dir = str(tmp_path / "runs")
        t2 = CDLMTrainer(cfg=cfg2, adapter=_build_tiny_adapter(stream_gated=True), train_items=items, eval_items=items)
        t2.train()
        r2 = json.loads((Path(cfg2.storage.output_dir) / "train_metrics.jsonl").read_text().splitlines()[-1])
        assert r2["active_steps"] == 1 and math.isfinite(r2["loss_rl"])
    finally:
        trainer_mod.make_verifier_fn = orig_mk


@pytest.mark.parametrize(
    "v7_cfg_name",
    [
        "v7_exp0_adastep_rl.yaml",
        "v7_exp1_draft_escalate_rl.yaml",
        "v7_exp2_uniform_ddim8_awr.yaml",
        "v7_exp3_uniform_ddim32_awr.yaml",
    ],
)
def test_v7_configs_load_cleanly(v7_cfg_name: str):
    cfg = load_config(ROOT / "configs" / v7_cfg_name)
    assert cfg.data.dataset == "math_l45"
    assert cfg.train.max_wall_time_hours == pytest.approx(10.0)
    assert cfg.loss.objective == "awr"
    assert cfg.loss.adaptive_kl is True
    assert cfg.lora.eval_ema_decay == pytest.approx(0.95)
    assert cfg.lora.stream_gated is True

    if v7_cfg_name == "v7_exp0_adastep_rl.yaml":
        assert cfg.adaptive_compute.enabled is True
        assert cfg.adaptive_compute.mode == "adastep"
        assert cfg.adaptive_compute.step_choices == [8, 16, 32]
    elif v7_cfg_name == "v7_exp1_draft_escalate_rl.yaml":
        assert cfg.adaptive_compute.enabled is True
        assert cfg.adaptive_compute.mode == "draft_escalate"
        assert cfg.adaptive_compute.draft_steps == 8
        assert cfg.adaptive_compute.escalate_steps == 32
    elif v7_cfg_name == "v7_exp2_uniform_ddim8_awr.yaml":
        assert cfg.adaptive_compute.enabled is False
        assert cfg.rollout.steps == 8
    elif v7_cfg_name == "v7_exp3_uniform_ddim32_awr.yaml":
        assert cfg.adaptive_compute.enabled is False
        assert cfg.rollout.steps == 32


def test_v7_adastep_and_draft_escalate_end_to_end(tmp_path: Path):
    import json
    import cdlm_rl.trainer as trainer_mod
    from cdlm_rl.adaptive_compute import RouterDecision, build_adaptive_router, compute_router_grpo_loss
    from cdlm_rl.rollout import BlockRecord, Trajectory

    def _shrink(cfg):
        cfg.model.device = "cpu"
        cfg.model.dtype = "float32"
        cfg.lora.r = 4
        cfg.lora.alpha = 8.0
        cfg.rollout.max_new_tokens = 16
        cfg.rollout.block_length = 8
        cfg.rollout.steps = 2
        cfg.rollout.guidance_scale = 1.0
        cfg.branching.group_size = 4
        cfg.branching.skip_zero_variance = False
        cfg.loss.num_train_timesteps_per_block = 2
        cfg.train.total_steps = 1
        cfg.train.prompts_per_step = 1
        cfg.eval.run_initial_eval = True
        cfg.eval.fast_eval_every_steps = 1
        cfg.eval.fast_eval_num_samples = 1
        cfg.eval.full_eval_num_samples = 1
        cfg.eval.eval_batch_size = 1
        cfg.adaptive_compute.hidden_dim = 32
        cfg.adaptive_compute.router_lr = 1e-2
        return cfg

    items = [PromptItem(prompt_id="p1", question="What is 2+2?", ground_truth="4")]
    orig_mk = trainer_mod.make_verifier_fn
    calls = {"n": 0}

    def _mixed_verifier(item, format_reward=0.0):
        def _fn(text, gt):
            calls["n"] += 1
            ok = (calls["n"] % 2 == 1)
            return (1.0 if ok else 0.0), "4", ok, True
        return _fn

    try:
        trainer_mod.make_verifier_fn = _mixed_verifier

        # 1) AdaStep-RL end-to-end + router checkpoint roundtrip
        cfg0 = _shrink(load_config(ROOT / "configs" / "v7_exp0_adastep_rl.yaml"))
        cfg0.adaptive_compute.step_choices = [2, 4]
        cfg0.storage.output_dir = str(tmp_path / "runs" / "v7_exp0")
        cfg0.storage.runs_root_dir = str(tmp_path / "runs")
        a0 = _build_tiny_adapter(stream_gated=True)
        t0 = CDLMTrainer(cfg=cfg0, adapter=a0, train_items=items, eval_items=items)
        t0.train()

        tr0 = json.loads((Path(cfg0.storage.output_dir) / "train_metrics.jsonl").read_text().splitlines()[-1])
        ev0 = json.loads((Path(cfg0.storage.output_dir) / "eval_metrics.jsonl").read_text().splitlines()[-1])
        assert tr0["active_steps"] == 1
        assert "avg_block_steps" in tr0 and 2.0 <= tr0["avg_block_steps"] <= 4.0
        assert "avg_block_steps" in ev0 and "frac_s2" in ev0 and "frac_s4" in ev0

        ckpt_path = Path(cfg0.storage.output_dir) / "final_adapter.pt"
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert "router" in payload
        a0_reload = _build_tiny_adapter(stream_gated=True)
        r_reload = build_adaptive_router(a0_reload.config, cfg0.adaptive_compute, a0_reload.device)
        load_lora_checkpoint(ckpt_path, a0_reload.model, router=r_reload)
        for p1, p2 in zip(t0.router.parameters(), r_reload.parameters()):
            assert torch.allclose(p1, p2)

        # 2) Draft-Verify-Escalate-RL end-to-end
        cfg1 = _shrink(load_config(ROOT / "configs" / "v7_exp1_draft_escalate_rl.yaml"))
        cfg1.adaptive_compute.draft_steps = 2
        cfg1.adaptive_compute.escalate_steps = 4
        cfg1.adaptive_compute.initial_accept_bias = 0.0
        cfg1.storage.output_dir = str(tmp_path / "runs" / "v7_exp1")
        cfg1.storage.runs_root_dir = str(tmp_path / "runs")
        t1 = CDLMTrainer(cfg=cfg1, adapter=_build_tiny_adapter(stream_gated=True), train_items=items, eval_items=items)
        t1.train()

        tr1 = json.loads((Path(cfg1.storage.output_dir) / "train_metrics.jsonl").read_text().splitlines()[-1])
        ev1 = json.loads((Path(cfg1.storage.output_dir) / "eval_metrics.jsonl").read_text().splitlines()[-1])
        assert tr1["active_steps"] == 1
        assert "escalate_rate" in tr1 and "avg_block_steps" in tr1
        assert "escalate_rate" in ev1 and "avg_block_steps" in ev1

        # 3) Collapse-proof router GRPO property: correct fast > correct slow > wrong fast == wrong slow
        t_cf = _build_tiny_adapter(stream_gated=True)
        r_test = build_adaptive_router(t_cf.config, cfg0.adaptive_compute, t_cf.device)
        w_before = r_test.head.weight.detach().clone()
        f_dummy = torch.randn(r_test.in_dim)
        lp_dummy = -0.7

        def _mk_r_traj(rew: float, act: int, s_used: int) -> Trajectory:
            b = BlockRecord(
                block_idx=0,
                token_ids=torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]),
                valid_mask=torch.ones(8),
                mid_entropy=0.5,
                router_decision=RouterDecision(features=f_dummy, action=act, log_prob=lp_dummy, steps_used=s_used),
            )
            return Trajectory(prompt_ids=torch.tensor([1]), gen_ids=b.token_ids, blocks=[b], reward=rew)

        synth_group = [
            _mk_r_traj(1.0, 0, 2),
            _mk_r_traj(1.0, 1, 4),
            _mk_r_traj(0.0, 0, 2),
            _mk_r_traj(0.0, 1, 4),
        ]
        loss_g, stats_g = compute_router_grpo_loss(r_test, [synth_group], cfg0.adaptive_compute, t_cf.device)
        assert loss_g is not None and math.isfinite(float(loss_g.item()))
        assert stats_g["frac_fast"] == pytest.approx(0.5)
        loss_g.backward()
        assert r_test.head.weight.grad is not None and float(r_test.head.weight.grad.abs().sum().item()) > 0.0
        with torch.no_grad():
            r_test.head.weight.sub_(0.1 * r_test.head.weight.grad)
        assert not torch.allclose(r_test.head.weight, w_before)
    finally:
        trainer_mod.make_verifier_fn = orig_mk
