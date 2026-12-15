"""Exact differentiable adapter for Nemotron-Labs-Sigma continuous diffusion models."""

from __future__ import annotations

from dataclasses import dataclass
import glob
import json
import math
import os
from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import LoRAConfig, ModelConfig
from .lora import AdapterName, LoRAController, inject_stream_gated_lora


def gamma_embed(gamma: torch.Tensor, dim: int = 64) -> torch.Tensor:
    """Exact log-SNR sinusoidal embedding matching modeling_nemotron_labs_sigma._gamma_embed."""
    freqs = torch.linspace(-5.0, 5.0, dim // 2, device=gamma.device, dtype=torch.float32).exp()
    ang = freqs * gamma.unsqueeze(-1)
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class SigmaKVCache:
    """Per-layer clean-prefix KV cache with zero-copy slicing and batch broadcasting."""

    def __init__(self, num_layers: int) -> None:
        self.num_layers = int(num_layers)
        self.keys: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.values: List[Optional[torch.Tensor]] = [None] * self.num_layers

    def seq_length(self) -> int:
        return 0 if self.keys[0] is None else int(self.keys[0].shape[-2])

    def read(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.keys[layer_idx] is None:
            return k, v
        return (
            torch.cat([self.keys[layer_idx], k], dim=-2),
            torch.cat([self.values[layer_idx], v], dim=-2),
        )

    def write(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        k_all, v_all = self.read(layer_idx, k, v)
        self.keys[layer_idx] = k_all
        self.values[layer_idx] = v_all
        return k_all, v_all

    def write_prefix(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, write_len: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        k_all, v_all = self.read(layer_idx, k, v)
        if write_len > 0:
            k_keep = k[..., :write_len, :]
            v_keep = v[..., :write_len, :]
            if self.keys[layer_idx] is None:
                self.keys[layer_idx] = k_keep.clone()
                self.values[layer_idx] = v_keep.clone()
            else:
                self.keys[layer_idx] = torch.cat([self.keys[layer_idx], k_keep], dim=-2)
                self.values[layer_idx] = torch.cat([self.values[layer_idx], v_keep], dim=-2)
        return k_all, v_all

    def trim(self, length: int) -> None:
        for i in range(self.num_layers):
            if self.keys[i] is not None:
                self.keys[i] = self.keys[i][..., :length, :]
                self.values[i] = self.values[i][..., :length, :]

    def slice_prefix(self, length: int) -> "SigmaKVCache":
        out = SigmaKVCache(self.num_layers)
        if length <= 0 or self.keys[0] is None:
            return out
        for i in range(self.num_layers):
            if self.keys[i] is not None:
                out.keys[i] = self.keys[i][..., :length, :]
                out.values[i] = self.values[i][..., :length, :]
        return out

    def select_batch(self, indices: Union[int, Sequence[int], torch.Tensor]) -> "SigmaKVCache":
        out = SigmaKVCache(self.num_layers)
        if isinstance(indices, int):
            idx = [indices]
        else:
            idx = indices
        for i in range(self.num_layers):
            if self.keys[i] is not None:
                out.keys[i] = self.keys[i][idx]
                out.values[i] = self.values[i][idx]
        return out

    def repeat_interleave(self, repeats: int) -> "SigmaKVCache":
        out = SigmaKVCache(self.num_layers)
        for i in range(self.num_layers):
            if self.keys[i] is not None:
                out.keys[i] = self.keys[i].repeat_interleave(repeats, dim=0)
                out.values[i] = self.values[i].repeat_interleave(repeats, dim=0)
        return out

    def clone(self) -> "SigmaKVCache":
        out = SigmaKVCache(self.num_layers)
        for i in range(self.num_layers):
            if self.keys[i] is not None:
                out.keys[i] = self.keys[i].clone()
                out.values[i] = self.values[i].clone()
        return out

    def detach(self) -> "SigmaKVCache":
        out = SigmaKVCache(self.num_layers)
        for i in range(self.num_layers):
            if self.keys[i] is not None:
                out.keys[i] = self.keys[i].detach()
                out.values[i] = self.values[i].detach()
        return out


@dataclass
class DenoiseOutput:
    logits: torch.Tensor
    x_guided: torch.Tensor
    cond_mean: torch.Tensor
    nfe: int
    hidden: Optional[torch.Tensor] = None
    flow_residual: Optional[torch.Tensor] = None


def _collect_stop_token_ids(model: nn.Module, tokenizer: Any) -> Tuple[int, ...]:
    candidates: List[int] = []

    def _add(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, (list, tuple)):
            for item in val:
                _add(item)
        elif isinstance(val, int) and val >= 0:
            if val not in candidates:
                candidates.append(val)

    _add(getattr(tokenizer, "eos_token_id", None))
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        _add(getattr(gen_cfg, "eos_token_id", None))
    _add(getattr(model.config, "eos_token_id", None))
    if tokenizer is not None and hasattr(tokenizer, "convert_tokens_to_ids"):
        try:
            im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
            unk_id = getattr(tokenizer, "unk_token_id", None)
            if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != unk_id:
                _add(im_end_id)
        except Exception:
            pass
    return tuple(candidates)


def _expand_gamma(gamma_t: torch.Tensor, batch_size: int, block_len: int, device: torch.device) -> torch.Tensor:
    g = torch.as_tensor(gamma_t, device=device)
    if g.ndim == 0 or (g.ndim == 1 and g.shape[0] == 1):
        return g.reshape(1, 1).expand(batch_size, block_len)
    if g.ndim == 1 and g.shape[0] == batch_size:
        return g.reshape(batch_size, 1).expand(batch_size, block_len)
    if g.ndim == 2 and g.shape == (batch_size, 1):
        return g.expand(batch_size, block_len)
    if g.ndim == 2 and g.shape == (batch_size, block_len):
        return g
    raise ValueError(
        f"Incompatible gamma_t shape {tuple(g.shape)} for batch_size={batch_size}, block_len={block_len}"
    )


class SigmaAdapter:
    """Differentiable training/rollout wrapper around NemotronLabsSigmaModel."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        controller: Optional[LoRAController] = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        self.model = model
        self.model_family = "sigma"
        self.config = model.config
        self.tokenizer = tokenizer
        self.controller = controller or getattr(model, "_lora_controller", None) or LoRAController(
            stream_gated=True, active_adapter="policy", stream_mode="noisy"
        )
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.stop_token_ids = _collect_stop_token_ids(model, tokenizer)
        pad_id = getattr(self.config, "pad_token_id", None)
        if pad_id is None and tokenizer is not None:
            pad_id = getattr(tokenizer, "pad_token_id", None)
        self.pad_token_id = int(pad_id) if pad_id is not None else 0

        self.is_phased_dmd = getattr(self.config, "native_family", None) == "phased_dmd"
        self.native_nfe = getattr(self.config, "native_nfe", None)
        self.has_chat_template = bool(
            tokenizer is not None and getattr(tokenizer, "chat_template", None)
        )

    @property
    def device(self) -> torch.device:
        return self.model.diffusion_head.weight.device

    @property
    def enc_dtype(self) -> torch.dtype:
        return self.model.diffusion_head.weight.dtype

    def new_cache(self) -> SigmaKVCache:
        return SigmaKVCache(self.config.num_hidden_layers)

    def embedding_matrix(self) -> Optional[torch.Tensor]:
        with torch.no_grad():
            return self.model.replaid_embedding_matrix().float()

    def prompt_pos_offset(self, prompt_len: int) -> int:
        return 0

    def clean_target_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding_matrix()
        assert emb is not None
        return emb[token_ids.to(self.device)]

    def sample_noisy_state(
        self,
        x_0: torch.Tensor,
        noise_param: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        g = noise_param.to(device=x_0.device, dtype=torch.float64)
        while g.ndim < x_0.ndim:
            g = g.unsqueeze(-1)
        alpha = torch.sigmoid(-g).sqrt()
        sigma = torch.sigmoid(g).sqrt()
        return (alpha * x_0.double() + sigma * eps.double()).float()

    def next_noise_param(self, noise_param: torch.Tensor, steps: int) -> Optional[torch.Tensor]:
        return None

    def noise_to_log_snr(self, noise_param: torch.Tensor) -> torch.Tensor:
        return noise_param

    def get_gamma_grid(
        self,
        steps: int,
        time_schedule: str = "log_snr",
        sampling_gamma_bounds: Optional[Tuple[float, float]] = None,
        time_rho: float = 7.0,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        dev = device or self.device
        with torch.no_grad():
            gamma_0, gamma_1 = self.model.gamma_bounds()
            bounds = sampling_gamma_bounds
            if bounds is None:
                bounds = getattr(self.config, "sampling_gamma_bounds", None)
            if bounds is not None:
                g0, g1 = bounds
                gamma_0 = torch.as_tensor(float(g0), dtype=torch.float64, device=dev)
                gamma_1 = torch.as_tensor(float(g1), dtype=torch.float64, device=dev)
            else:
                gamma_0 = gamma_0.to(dev)
                gamma_1 = gamma_1.to(dev)

            if time_schedule == "log_snr":
                return torch.linspace(
                    gamma_1.double(),
                    gamma_0.double(),
                    steps + 1,
                    device=dev,
                    dtype=torch.float64,
                )
            if time_schedule == "edm_sigma":
                sigma_max = torch.exp(gamma_1.double() / 2.0)
                sigma_min = torch.exp(gamma_0.double() / 2.0)
                i = torch.arange(steps + 1, device=dev, dtype=torch.float64)
                sigma = (
                    sigma_max ** (1.0 / time_rho)
                    + i / max(steps, 1) * (sigma_min ** (1.0 / time_rho) - sigma_max ** (1.0 / time_rho))
                ) ** time_rho
                return 2.0 * torch.log(sigma.clamp(min=1e-30))
            raise ValueError(f"Unsupported time_schedule: {time_schedule}")

    def _run_encoder(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        storage_positions: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        cache: Optional[SigmaKVCache],
        cache_mode: Optional[str],
    ) -> torch.Tensor:
        if not (self.gradient_checkpointing and torch.is_grad_enabled()):
            return self.model.encoder(
                inputs_embeds,
                position_ids=position_ids,
                storage_positions=storage_positions,
                attn_mask=attn_mask,
                cache=cache,
                cache_mode=cache_mode,
            )

        encoder = self.model.encoder
        cos, sin = encoder.rotary_emb(position_ids, inputs_embeds.dtype)
        hidden = inputs_embeds
        for layer in encoder.layers:
            hidden = checkpoint(
                layer,
                hidden,
                cos,
                sin,
                storage_positions,
                attn_mask,
                cache,
                cache_mode,
                use_reentrant=False,
            )
        return encoder.norm(hidden)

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
        """Causally encode committed clean tokens and write their K/V to `cache`."""
        if self.controller.stream_gated:
            adapter: AdapterName = None
        else:
            adapter = active_adapter if active_adapter is not None else None

        def _forward() -> torch.Tensor:
            b, length = token_ids.shape
            dev = token_ids.device
            q_global = start + torch.arange(length, device=dev)
            k_global = torch.arange(start + length, device=dev)
            mask = q_global[None, :, None] >= k_global[None, None, :]
            mask = mask & key_valid[:, None, :]
            # Prevent NaN in SDPA when left-padded query rows have zero valid keys.
            mask = mask | (q_global[None, :, None] == k_global[None, None, :])
            embeds = self.model.encoder.embed_tokens(token_ids)
            return self._run_encoder(
                embeds,
                position_ids=position_ids,
                storage_positions=q_global,
                attn_mask=mask.unsqueeze(1),
                cache=cache,
                cache_mode="write",
            )

        with self.controller.use(adapter, stream_mode="clean"):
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
        embedding_matrix: Optional[torch.Tensor],
        x_selfcond: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
        active_adapter: AdapterName = "policy",
        compute_mean: bool = True,
        return_hidden: bool = False,
        check_finite: bool = False,
        t_ref: Optional[torch.Tensor] = None,
        return_flow: bool = False,
    ) -> DenoiseOutput:
        """Differentiable block denoiser supporting batched `gamma_t` and adapter switching."""
        cfg = self.config
        b, block, ed = z.shape
        dev = z.device
        context_len = cache.seq_length() if cache is not None else 0

        gamma_tok = _expand_gamma(gamma_t, b, block, dev)
        alpha_sq = torch.sigmoid(-gamma_tok)
        sigma_sq = torch.sigmoid(gamma_tok)
        alpha = alpha_sq.sqrt()

        z_var = alpha_sq / ed + sigma_sq
        x_in = (z / z_var.sqrt().unsqueeze(-1)).float()
        h = F.linear(x_in, self.model.replaid_input_linear.weight.float())
        h_uncond = h

        if cfg.replaid_selfcond and x_selfcond is not None:
            h = h + F.linear(
                x_selfcond.float() * math.sqrt(ed),
                self.model.replaid_selfcond_linear.weight.float(),
            )
        if not cfg.replaid_disable_time_conditioning:
            t_emb = F.linear(
                gamma_embed(gamma_tok.float(), 64),
                self.model.replaid_gamma_linear.weight.float(),
            )
            h = h + t_emb
            h_uncond = h_uncond + t_emb

        h = h.to(self.enc_dtype)
        h_uncond = h_uncond.to(self.enc_dtype)
        block_storage_positions = context_len + torch.arange(block, device=dev)

        def head(hidden_states: torch.Tensor, z_local: torch.Tensor) -> torch.Tensor:
            logits = self.model.diffusion_head(hidden_states).float()
            if not cfg.replaid_disable_output_prior:
                z_scaled = (alpha / sigma_sq).unsqueeze(-1).float() * z_local.float()
                logits = logits + z_scaled @ embedding_matrix.t()
            return logits

        kv_len = context_len + block
        mask = torch.ones(b, block, kv_len, dtype=torch.bool, device=dev)
        if context_len > 0 and key_valid is not None:
            mask[:, :, :context_len] = key_valid[:, None, :context_len]

        with self.controller.use(active_adapter, stream_mode="noisy"):
            hidden = self._run_encoder(
                h,
                position_ids=block_position_ids,
                storage_positions=block_storage_positions,
                attn_mask=mask.unsqueeze(1),
                cache=cache,
                cache_mode="read" if cache is not None else None,
            )
            logits = head(hidden, z)
            nfe = 1

            w = float(guidance_scale)
            if not compute_mean and w == 1.0:
                return DenoiseOutput(
                    logits=logits,
                    x_guided=logits,  # unused when compute_mean=False
                    cond_mean=logits,
                    nfe=nfe,
                    hidden=hidden if return_hidden else None,
                )

            cond_mean = F.softmax(logits, dim=-1) @ embedding_matrix

            if w != 1.0:
                hidden_u = self._run_encoder(
                    h_uncond,
                    position_ids=block_position_ids,
                    storage_positions=block_storage_positions,
                    attn_mask=None,
                    cache=None,
                    cache_mode=None,
                )
                logits_u = head(hidden_u, z)
                nfe += 1
                x_u = F.softmax(logits_u, dim=-1) @ embedding_matrix
                x_guided = x_u + w * (cond_mean - x_u)
            else:
                x_guided = cond_mean

        if check_finite and not torch.isfinite(x_guided).all():
            raise FloatingPointError("Non-finite embedding estimate in denoise_block")

        return DenoiseOutput(
            logits=logits,
            x_guided=x_guided,
            cond_mean=cond_mean,
            nfe=nfe,
            hidden=hidden if return_hidden else None,
        )


FP32_MODULES = (
    "gamma_bounds.",
    "noise_schedule.",
    "replaid_embedding_matrix.",
    "replaid_input_linear.",
    "replaid_selfcond_linear.",
    "replaid_gamma_linear.",
)


def _checkpoint_tensors(path: str, prefixes: Tuple[str, ...]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    if not os.path.isdir(str(path)):
        return out
    from safetensors import safe_open

    idx = os.path.join(str(path), "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx, encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        files: dict[str, Optional[List[str]]] = {}
        for k, fname in wm.items():
            if k.startswith(prefixes):
                files.setdefault(fname, []).append(k)
    else:
        files = {
            os.path.basename(f): None
            for f in glob.glob(os.path.join(str(path), "*.safetensors"))
        }

    for fname, keys in files.items():
        with safe_open(os.path.join(str(path), fname), "pt") as h:
            for k in (keys if keys is not None else h.keys()):
                if k.startswith(prefixes):
                    out[k] = h.get_tensor(k)
    return out


def load_sigma_model(
    model_cfg: ModelConfig,
    lora_cfg: LoRAConfig,
) -> SigmaAdapter:
    """Load Nemotron-Labs-Sigma weights + tokenizer (with FP32 diffusion & RoPE fixes) and inject LoRA."""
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

    ckpt = _checkpoint_tensors(model_cfg.path, FP32_MODULES)
    if "gamma_bounds.endpoint_values" in ckpt:
        cfg.schedule_parameterization = "projected_bernstein"
        if "noise_schedule.increment_values" in ckpt:
            cfg.schedule_degree = int(ckpt["noise_schedule.increment_values"].numel())

    try:
        model, info = AutoModel.from_pretrained(
            model_cfg.path,
            config=cfg,
            dtype=dtype,
            output_loading_info=True,
            low_cpu_mem_usage=True,
            **kw,
        )
    except TypeError:  # transformers < 4.56
        model, info = AutoModel.from_pretrained(
            model_cfg.path,
            config=cfg,
            torch_dtype=dtype,
            output_loading_info=True,
            low_cpu_mem_usage=True,
            **kw,
        )

    missing = [k for k in info.get("missing_keys", []) if not k.startswith("ar_head")]
    if missing:
        raise RuntimeError(f"Weights missing from Sigma checkpoint: {missing[:8]}")

    # Restore non-persistent RoPE inv_freq buffer (left uninitialized by transformers >= 5 meta init).
    rot = model.encoder.rotary_emb
    fresh = type(rot)(model.config)
    inv_dev = rot.inv_freq.device if rot.inv_freq.device.type != "meta" else "cpu"
    rot.inv_freq = fresh.inv_freq.to(inv_dev)
    rot.attention_scaling = fresh.attention_scaling

    model = model.to(device=model_cfg.device)

    # Keep small diffusion schedule/embedding modules in fp32 with exact checkpoint tensors.
    for mod_prefix in FP32_MODULES:
        mod = getattr(model, mod_prefix.rstrip("."), None)
        if mod is not None:
            mod.float()
    if ckpt:
        with torch.no_grad():
            params = dict(model.named_parameters())
            for k, t in ckpt.items():
                if k in params:
                    params[k].data = t.to(device=params[k].device, dtype=torch.float32)

    assert torch.isfinite(model.encoder.rotary_emb.inv_freq).all(), "Non-finite RoPE inv_freq"
    if "gamma_bounds.endpoint_values" in ckpt:
        got = torch.stack(list(model.gamma_bounds())).float().cpu()
        assert torch.allclose(got, ckpt["gamma_bounds.endpoint_values"].float(), atol=1e-4), got

    controller = inject_stream_gated_lora(model, lora_cfg)
    return SigmaAdapter(
        model=model,
        tokenizer=tokenizer,
        controller=controller,
        gradient_checkpointing=model_cfg.gradient_checkpointing,
    )
