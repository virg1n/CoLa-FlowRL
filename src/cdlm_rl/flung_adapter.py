"""Exact differentiable adapter for BFL FLUNG (Variational Language Flow TextDiT) models."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import LoRAConfig, ModelConfig
from .lora import AdapterName, LoRAController, inject_stream_gated_lora
from .sigma_adapter import DenoiseOutput, SigmaKVCache, _collect_stop_token_ids, _expand_gamma

FLUNG_BLOCK_SIZE = 128
FLUNG_SDE_GAMMA = 5.0
FLUNG_T_MIN = 0.01
FLUNG_EPS_MIN = 0.001
FLUNG_FLOW_RESIDUAL_SCALE = 1.0
FLUNG_EMPTY_THINK = "<think>\n\n</think>\n\n"
FLUNG_DEFAULT_LORA_TARGETS = ("qkv", "proj", "mlp.0", "mlp.2")


def flung_top_p_mask(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Keep top-ranked tokens reaching nucleus mass `p` (top-1 always retained)."""
    if float(p) >= 1.0:
        return logits
    sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
    drop = sorted_logits.softmax(dim=-1).cumsum(dim=-1) > float(p)
    drop[..., 1:] = drop[..., :-1].clone()
    drop[..., 0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, sorted_idx, drop)
    return logits.masked_fill(mask, float("-inf"))


class FlungAdapter:
    """Differentiable training/rollout wrapper around BFL FlungModel matching SigmaAdapter API."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        controller: Optional[LoRAController] = None,
        gradient_checkpointing: bool = True,
    ) -> None:
        self.model = model
        self.model_family = "flung"
        self.tokenizer = tokenizer
        self.controller = controller or getattr(model, "_lora_controller", None) or LoRAController(
            stream_gated=True, active_adapter="policy", stream_mode="noisy"
        )
        self.gradient_checkpointing = bool(gradient_checkpointing)

        raw_cfg = model.config
        sampler_fixed = getattr(raw_cfg, "sampler_fixed", None) or {}
        self.block_size = int(sampler_fixed.get("block_size", getattr(raw_cfg, "block_size", FLUNG_BLOCK_SIZE)))
        self.config = SimpleNamespace(
            vocab_size=int(getattr(raw_cfg, "vocab_size", getattr(model, "vocab_size", 151936))),
            hidden_size=int(getattr(raw_cfg, "d_model", getattr(model, "d_model", 3584))),
            embed_dim=int(getattr(model, "embed_rep_dim", getattr(raw_cfg, "embed_rep_dim", 3584))),
            num_hidden_layers=len(model.blocks),
            block_size=self.block_size,
            native_family=None,
            native_nfe=None,
            sampling_gamma_bounds=None,
        )

        self.stop_token_ids = _collect_stop_token_ids(model, tokenizer)
        pad_id = getattr(raw_cfg, "pad_token_id", None)
        if pad_id is None and tokenizer is not None:
            pad_id = getattr(tokenizer, "pad_token_id", None)
        self.pad_token_id = int(pad_id) if pad_id is not None else 151643

        self.is_phased_dmd = False
        self.native_nfe = None
        self.has_chat_template = bool(
            tokenizer is not None and getattr(tokenizer, "chat_template", None)
        )

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def enc_dtype(self) -> torch.dtype:
        return self.model.output_head.proj.weight.dtype

    def new_cache(self) -> SigmaKVCache:
        return SigmaKVCache(self.config.num_hidden_layers)

    def embedding_matrix(self) -> Optional[torch.Tensor]:
        # Avoid materializing [151936, 3584] fp32 (2.18 GB); use clean_target_embeddings / expected_clean_state.
        return None

    def prompt_pos_offset(self, prompt_len: int) -> int:
        return (-int(prompt_len)) % self.block_size

    def clean_target_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.model.clean_state_from_ids(token_ids.to(self.device)).float()

    def expected_clean_state(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        scaled = logits.float() / max(float(temperature), 1e-5)
        if float(top_p) < 1.0:
            scaled = flung_top_p_mask(scaled, float(top_p))
        probs = F.softmax(scaled, dim=-1)
        if getattr(self.model, "rep_mode", "embedding") == "embedding":
            w = self.model._normalized_embed_weight(self.enc_dtype)
            x = probs.to(dtype=w.dtype) @ w
            scale = float(getattr(self.model, "embed_scale", 1.0))
            return (x * scale if scale != 1.0 else x).float()
        onehot_scale = float(getattr(self.model, "onehot_scale", 1.0))
        return (probs * onehot_scale if onehot_scale != 1.0 else probs).float()

    def get_gamma_grid(
        self,
        steps: int,
        time_schedule: str = "linear",
        sampling_gamma_bounds: Optional[Tuple[float, float]] = None,
        time_rho: float = 7.0,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        dev = device or self.device
        return torch.linspace(1.0, FLUNG_T_MIN, int(steps) + 1, device=dev, dtype=torch.float64)

    def sample_noisy_state(
        self,
        x_0: torch.Tensor,
        noise_param: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        t = noise_param.to(device=x_0.device, dtype=torch.float64)
        while t.ndim < x_0.ndim:
            t = t.unsqueeze(-1)
        return ((1.0 - t) * x_0.double() + t * eps.double()).float()

    def next_noise_param(self, noise_param: torch.Tensor, steps: int) -> torch.Tensor:
        dt = (1.0 - FLUNG_T_MIN) / max(int(steps), 1)
        return (noise_param.to(dtype=torch.float64) - dt).clamp(min=FLUNG_T_MIN)

    def sde_backtrack_pair(self, t_val: float, t_next_val: float) -> Tuple[float, float]:
        """Match generation_flung.sde_backtrack: map grid (t, t_next) -> (s, t_next)."""
        if float(t_val) > FLUNG_EPS_MIN:
            a = min(1.0, max(0.0, 1.0 - FLUNG_SDE_GAMMA * max(0.0, float(t_val) - float(t_next_val))))
            s_val = 1.0 - a * (1.0 - float(t_val))
            return float(s_val), float(t_next_val)
        return float(t_val), float(t_next_val)

    def noise_to_log_snr(self, noise_param: torch.Tensor) -> torch.Tensor:
        t = noise_param.float().clamp(1e-4, 1.0 - 1e-4)
        return 2.0 * torch.log(t / (1.0 - t))

    def _autocast(self):
        dev = self.device
        if dev.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        dt = self.enc_dtype
        if dt in (torch.bfloat16, torch.float16):
            return torch.autocast(dev.type, dtype=dt)
        return nullcontext()

    def _run_blocks_decode(
        self,
        h: torch.Tensor,
        c: torch.Tensor,
        pe: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        cache: Optional[SigmaKVCache],
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        cur_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()
        for i, block in enumerate(self.model.blocks):
            past = (
                (cache.keys[i], cache.values[i])
                if cache is not None and cache.keys[i] is not None
                else None
            )
            if use_ckpt:
                h, cur_kv = checkpoint(
                    block,
                    h,
                    c,
                    pe,
                    attn_mask,
                    past,
                    True,
                    use_reentrant=False,
                )
            else:
                h, cur_kv = block(h, c, pe, attn_mask=attn_mask, past_kv=past, return_kv=True)
            cur_kvs.append(cur_kv)
        return self.model.norm_out(h), cur_kvs

    def encode_clean(
        self,
        token_ids: torch.Tensor,
        start: int,
        position_ids: torch.Tensor,
        key_valid: torch.Tensor,
        cache: SigmaKVCache,
        require_grad: bool = False,
        active_adapter: AdapterName = "policy",
    ) -> torch.Tensor:
        """Encode clean tokens block-by-block into FLUNG KV cache."""
        adapter: AdapterName = (
            None
            if self.controller.stream_gated
            else (active_adapter if active_adapter is not None else None)
        )

        def _encode_unpadded(
            t_ids: torch.Tensor,
            p_ids: torch.Tensor,
            kv_mask: torch.Tensor,
            target_cache: SigmaKVCache,
        ) -> torch.Tensor:
            b_loc, total_len = t_ids.shape
            dev = t_ids.device
            last_hidden = torch.empty(0, device=dev)

            pos0 = int(p_ids[0, 0].item()) if total_len > 0 else 0
            c_start = 0
            while c_start < total_len:
                if b_loc == 1:
                    c_end = min(
                        total_len,
                        c_start + self.block_size - (pos0 + c_start) % self.block_size,
                    )
                else:
                    c_end = min(total_len, c_start + self.block_size)

                chunk_ids = t_ids[:, c_start:c_end]
                chunk_pos = p_ids[:, c_start:c_end]
                chunk_len = c_end - c_start

                clean = self.model.clean_state_from_ids(chunk_ids).to(dtype=self.enc_dtype)
                sigma = torch.zeros(b_loc, chunk_len, device=dev, dtype=torch.float32)
                hint = clean if self.model.self_conditioning else None
                x_t = self.model._embed_inputs(clean, hint)
                h = self.model.input_head(x_t)
                c = self.model._time_cond(sigma, None)
                pe = self.model.rope(b_loc, chunk_len, chunk_pos, dev)

                past_len = target_cache.seq_length()
                attn_mask = None
                if past_len > 0:
                    kv_m = kv_mask[:, :past_len]
                    active = torch.ones((b_loc, chunk_len), dtype=torch.bool, device=dev)
                    attn_mask = torch.cat([kv_m, active], dim=-1)[:, None, None, :]

                h_out, cur_kvs = self._run_blocks_decode(h, c, pe, attn_mask, target_cache)
                last_hidden = h_out
                for layer_idx, (k_new, v_new) in enumerate(cur_kvs):
                    if target_cache.keys[layer_idx] is None:
                        target_cache.keys[layer_idx] = k_new
                        target_cache.values[layer_idx] = v_new
                    else:
                        target_cache.keys[layer_idx] = torch.cat([target_cache.keys[layer_idx], k_new], dim=2)
                        target_cache.values[layer_idx] = torch.cat([target_cache.values[layer_idx], v_new], dim=2)
                c_start = c_end
            return last_hidden

        def _forward() -> torch.Tensor:
            b, total_len = token_ids.shape
            dev = token_ids.device
            if total_len == 0:
                return torch.empty(0, device=dev)

            past_len = cache.seq_length()
            new_valid = key_valid[:, past_len : past_len + total_len]
            has_left_pad = (b > 1) and (past_len == 0) and (not bool(new_valid.all().item()))
            mixed_grid = (
                (b > 1)
                and (past_len == 0)
                and (len({int(position_ids[r, 0].item()) % self.block_size for r in range(b)}) > 1)
            )
            if has_left_pad or mixed_grid:
                # Prefill each prompt independently on its exact 128-token block grid with zero pad leakage,
                # then scatter into a left-padded batched KV cache matching `key_valid`.
                per_row_caches: List[SigmaKVCache] = []
                row_lens: List[int] = []
                last_h = torch.empty(0, device=dev)
                for r in range(b):
                    valid_idx = torch.nonzero(new_valid[r], as_tuple=False).squeeze(-1)
                    n_r = int(valid_idx.numel())
                    row_lens.append(n_r)
                    rc = self.new_cache()
                    if n_r > 0:
                        r_ids = token_ids[r : r + 1, valid_idx]
                        r_pos = position_ids[r : r + 1, valid_idx]
                        r_kv = torch.ones((1, n_r), dtype=torch.bool, device=dev)
                        last_h = _encode_unpadded(r_ids, r_pos, r_kv, rc)
                    per_row_caches.append(rc)

                for layer_idx in range(self.config.num_hidden_layers):
                    ref_k = next((rc.keys[layer_idx] for rc in per_row_caches if rc.keys[layer_idx] is not None), None)
                    if ref_k is None:
                        continue
                    _, n_heads, _, head_dim = ref_k.shape
                    k_full = torch.zeros((b, n_heads, total_len, head_dim), dtype=ref_k.dtype, device=dev)
                    v_full = torch.zeros((b, n_heads, total_len, head_dim), dtype=ref_k.dtype, device=dev)
                    for r, rc in enumerate(per_row_caches):
                        n_r = row_lens[r]
                        if n_r > 0 and rc.keys[layer_idx] is not None:
                            valid_idx = torch.nonzero(new_valid[r], as_tuple=False).squeeze(-1)
                            k_full[r, :, valid_idx, :] = rc.keys[layer_idx][0]
                            v_full[r, :, valid_idx, :] = rc.values[layer_idx][0]
                    cache.keys[layer_idx] = k_full
                    cache.values[layer_idx] = v_full
                return last_h

            return _encode_unpadded(token_ids, position_ids, key_valid, cache)

        with self.controller.use(adapter, stream_mode="clean"), self._autocast():
            if require_grad and not self.controller.stream_gated:
                return _forward()
            with torch.no_grad():
                return _forward()

    def denoise_block(
        self,
        z: torch.Tensor,
        gamma_t: torch.Tensor,
        cache: Optional[SigmaKVCache],
        key_valid: Optional[torch.Tensor],
        block_position_ids: torch.Tensor,
        embedding_matrix: Optional[torch.Tensor] = None,
        x_selfcond: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
        active_adapter: AdapterName = "policy",
        compute_mean: bool = True,
        return_hidden: bool = False,
        check_finite: bool = False,
        t_ref: Optional[torch.Tensor] = None,
        return_flow: bool = False,
    ) -> DenoiseOutput:
        b, block, _ = z.shape
        dev = z.device
        t_tok = _expand_gamma(gamma_t, b, block, dev).float()
        t_ref_tok: Optional[torch.Tensor] = None
        if getattr(self.model, "flow_map", False):
            if t_ref is not None:
                t_ref_tok = _expand_gamma(t_ref, b, block, dev).float()
            else:
                t_ref_tok = t_tok

        context_len = cache.seq_length() if cache is not None else 0
        attn_mask = None
        if context_len > 0 and key_valid is not None:
            kv_m = key_valid[:, :context_len]
            active = torch.ones((b, block), dtype=torch.bool, device=dev)
            attn_mask = torch.cat([kv_m, active], dim=-1)[:, None, None, :]

        with self.controller.use(active_adapter, stream_mode="noisy"), self._autocast():
            sc_in = (
                x_selfcond.to(dtype=self.enc_dtype)
                if (self.model.self_conditioning and x_selfcond is not None)
                else None
            )
            x_in = self.model._embed_inputs(z.to(dtype=self.enc_dtype), sc_in)
            h = self.model.input_head(x_in)
            c = self.model._time_cond(t_tok, t_ref_tok)
            pe = self.model.rope(b, block, block_position_ids, dev)
            h_out, _ = self._run_blocks_decode(h, c, pe, attn_mask, cache)
            logits = self.model.output_head(h_out).float()
            flow_r = (
                self.model.flow_velocity_head(h_out).float()
                if (return_flow and getattr(self.model, "flow_map", False))
                else None
            )

        cond_mean = self.expected_clean_state(logits) if compute_mean else logits
        if check_finite and compute_mean and not torch.isfinite(cond_mean).all():
            raise FloatingPointError("Non-finite clean state estimate in FlungAdapter.denoise_block")

        return DenoiseOutput(
            logits=logits,
            x_guided=cond_mean,
            cond_mean=cond_mean,
            nfe=1,
            hidden=h_out if return_hidden else None,
            flow_residual=flow_r,
        )


def load_flung_model(
    model_cfg: ModelConfig,
    lora_cfg: LoRAConfig,
) -> FlungAdapter:
    """Load black-forest-labs/flung-8b cleanly and inject Stream-Gated LoRA into TextDiT blocks."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    dtype = dtype_map[model_cfg.dtype.lower()]
    kw = {"trust_remote_code": model_cfg.trust_remote_code}

    tokenizer = AutoTokenizer.from_pretrained(model_cfg.path, **kw)
    cfg = AutoConfig.from_pretrained(model_cfg.path, **kw)
    try:
        model, _ = AutoModel.from_pretrained(
            model_cfg.path,
            config=cfg,
            dtype=dtype,
            output_loading_info=True,
            low_cpu_mem_usage=True,
            **kw,
        )
    except TypeError:  # transformers < 4.56
        model, _ = AutoModel.from_pretrained(
            model_cfg.path,
            config=cfg,
            torch_dtype=dtype,
            output_loading_info=True,
            low_cpu_mem_usage=True,
            **kw,
        )

    model = model.to(device=model_cfg.device)
    eff_lora_cfg = lora_cfg
    if set(lora_cfg.target_modules) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }:
        eff_lora_cfg = LoRAConfig(
            r=lora_cfg.r,
            alpha=lora_cfg.alpha,
            dropout=lora_cfg.dropout,
            target_modules=list(FLUNG_DEFAULT_LORA_TARGETS),
            stream_gated=lora_cfg.stream_gated,
            ema_decay=lora_cfg.ema_decay,
            eval_ema_decay=lora_cfg.eval_ema_decay,
        )
    controller = inject_stream_gated_lora(model, eff_lora_cfg)
    return FlungAdapter(
        model=model,
        tokenizer=tokenizer,
        controller=controller,
        gradient_checkpointing=model_cfg.gradient_checkpointing,
    )


def load_cdlm_model(model_cfg: ModelConfig, lora_cfg: LoRAConfig):
    """Unified loader dispatching automatically between Sigma and FLUNG architectures."""
    fam = str(getattr(model_cfg, "family", "auto")).lower()
    if fam == "flung" or (fam == "auto" and "flung" in str(model_cfg.path).lower()):
        return load_flung_model(model_cfg, lora_cfg)
    from .sigma_adapter import load_sigma_model

    return load_sigma_model(model_cfg, lora_cfg)
