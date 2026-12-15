"""Stream-Gated LoRA with dual policy/old adapters for Continuous Diffusion LMs."""

from __future__ import annotations

from contextlib import contextmanager
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterator, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LoRAConfig

AdapterName = Optional[Literal["policy", "old", "ema"]]
StreamMode = Literal["clean", "noisy"]


class LoRAController:
    """Controls which LoRA adapter is active and whether clean-stream gating is active."""

    def __init__(
        self,
        stream_gated: bool = True,
        active_adapter: AdapterName = "policy",
        stream_mode: StreamMode = "noisy",
    ) -> None:
        self.stream_gated = bool(stream_gated)
        self.active_adapter: AdapterName = active_adapter
        self.stream_mode: StreamMode = stream_mode

    @contextmanager
    def use(
        self,
        adapter: AdapterName,
        stream_mode: StreamMode = "noisy",
    ) -> Iterator[None]:
        prev_adapter = self.active_adapter
        prev_mode = self.stream_mode
        self.active_adapter = adapter
        self.stream_mode = stream_mode
        try:
            yield
        finally:
            self.active_adapter = prev_adapter
            self.stream_mode = prev_mode


class StreamGatedLoRALinear(nn.Module):
    """Frozen linear layer augmented with Stream-Gated LoRA (policy + old adapters)."""

    def __init__(
        self,
        base_layer: nn.Linear,
        controller: LoRAController,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(base_layer)}")
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        self.controller = controller
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(self.r, 1)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        device = base_layer.weight.device
        in_features = base_layer.in_features
        out_features = base_layer.out_features

        # Trainable policy LoRA weights kept in fp32 to prevent bf16 underflow on small RL steps.
        self.lora_A = nn.Parameter(torch.empty(self.r, in_features, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_features, self.r, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # Frozen snapshot / EMA weights for the old sampling policy pi_old.
        self.register_buffer(
            "old_lora_A",
            self.lora_A.detach().clone(),
        )
        self.register_buffer(
            "old_lora_B",
            torch.zeros(out_features, self.r, device=device, dtype=torch.float32),
        )
        # Smoothed EMA weights for evaluation / best checkpointing.
        self.register_buffer(
            "ema_lora_A",
            self.lora_A.detach().clone(),
        )
        self.register_buffer(
            "ema_lora_B",
            torch.zeros(out_features, self.r, device=device, dtype=torch.float32),
        )

    def sync_old(self, ema_decay: float = 0.0) -> None:
        with torch.no_grad():
            if ema_decay <= 0.0:
                self.old_lora_A.copy_(self.lora_A.detach())
                self.old_lora_B.copy_(self.lora_B.detach())
            else:
                self.old_lora_A.mul_(ema_decay).add_(self.lora_A.detach(), alpha=1.0 - ema_decay)
                self.old_lora_B.mul_(ema_decay).add_(self.lora_B.detach(), alpha=1.0 - ema_decay)

    def sync_ema(self, ema_decay: float, step_count: int = 1) -> None:
        eff_decay = min(float(ema_decay), (1.0 + max(1, int(step_count))) / (10.0 + max(1, int(step_count))))
        with torch.no_grad():
            if ema_decay <= 0.0:
                self.ema_lora_A.copy_(self.lora_A.detach())
                self.ema_lora_B.copy_(self.lora_B.detach())
            else:
                self.ema_lora_A.mul_(eff_decay).add_(self.lora_A.detach(), alpha=1.0 - eff_decay)
                self.ema_lora_B.mul_(eff_decay).add_(self.lora_B.detach(), alpha=1.0 - eff_decay)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        adapter = self.controller.active_adapter
        if adapter is None:
            return base_out
        if self.controller.stream_gated and self.controller.stream_mode == "clean":
            return base_out

        dt = x.dtype
        if adapter == "policy":
            h = F.linear(self.dropout(x), self.lora_A.to(dt))
            delta = F.linear(h, self.lora_B.to(dt)) * self.scaling
            return base_out + delta
        if adapter == "old":
            h = F.linear(x, self.old_lora_A.to(dt))
            delta = F.linear(h, self.old_lora_B.to(dt)) * self.scaling
            return base_out + delta
        if adapter == "ema":
            h = F.linear(x, self.ema_lora_A.to(dt))
            delta = F.linear(h, self.ema_lora_B.to(dt)) * self.scaling
            return base_out + delta

        raise ValueError(f"Unknown adapter '{adapter}'")


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent: Any = root
    for part in parts[:-1]:
        if part.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
            parent = parent[int(part)]
        else:
            parent = getattr(parent, part)
    leaf = parts[-1]
    if leaf.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
        parent[int(leaf)] = new_module
    else:
        setattr(parent, leaf, new_module)


def inject_stream_gated_lora(
    model: nn.Module,
    cfg: LoRAConfig,
) -> LoRAController:
    """Freeze all base parameters and inject StreamGatedLoRALinear into backbone layers."""
    for p in model.parameters():
        p.requires_grad_(False)

    controller = LoRAController(
        stream_gated=cfg.stream_gated,
        active_adapter="policy",
        stream_mode="noisy",
    )

    target_set = set(cfg.target_modules)
    if hasattr(model, "encoder") and hasattr(model.encoder, "layers"):
        scope = model.encoder.layers
    elif hasattr(model, "blocks"):
        scope = model.blocks
    else:
        scope = model

    replaced = 0
    for name, module in list(scope.named_modules()):
        if not name or not isinstance(module, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        matched = (
            leaf in target_set
            or name in target_set
            or any(name.endswith(f".{t}") for t in target_set)
        )
        if matched:
            wrapped = StreamGatedLoRALinear(
                base_layer=module,
                controller=controller,
                r=cfg.r,
                alpha=cfg.alpha,
                dropout=cfg.dropout,
            )
            _set_submodule(scope, name, wrapped)
            replaced += 1

    if replaced == 0:
        raise RuntimeError(
            f"No nn.Linear modules matched target_modules={cfg.target_modules} inside backbone."
        )

    setattr(model, "_lora_controller", controller)
    return controller


def iter_lora_modules(model: nn.Module) -> Iterator[Tuple[str, StreamGatedLoRALinear]]:
    for name, module in model.named_modules():
        if isinstance(module, StreamGatedLoRALinear):
            yield name, module


def lora_parameters(model: nn.Module) -> Iterator[nn.Parameter]:
    for _, module in iter_lora_modules(model):
        yield module.lora_A
        yield module.lora_B


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def sync_old_adapter(model: nn.Module, ema_decay: float = 0.0) -> None:
    for _, module in iter_lora_modules(model):
        module.sync_old(ema_decay=ema_decay)


def sync_ema_adapter(model: nn.Module, ema_decay: float, step_count: int = 1) -> None:
    for _, module in iter_lora_modules(model):
        module.sync_ema(ema_decay=ema_decay, step_count=step_count)


def get_lora_state_dict(
    model: nn.Module,
    dtype: torch.dtype = torch.bfloat16,
    include_old: bool = False,
    source: Literal["policy", "ema"] = "policy",
    include_ema: bool = False,
) -> Dict[str, torch.Tensor]:
    state: Dict[str, torch.Tensor] = {}
    for name, module in iter_lora_modules(model):
        src_a = module.ema_lora_A if source == "ema" else module.lora_A
        src_b = module.ema_lora_B if source == "ema" else module.lora_B
        state[f"{name}.lora_A"] = src_a.detach().cpu().to(dtype)
        state[f"{name}.lora_B"] = src_b.detach().cpu().to(dtype)
        if include_old:
            state[f"{name}.old_lora_A"] = module.old_lora_A.detach().cpu().to(dtype)
            state[f"{name}.old_lora_B"] = module.old_lora_B.detach().cpu().to(dtype)
        if include_ema:
            state[f"{name}.ema_lora_A"] = module.ema_lora_A.detach().cpu().to(dtype)
            state[f"{name}.ema_lora_B"] = module.ema_lora_B.detach().cpu().to(dtype)
    return state


def load_lora_state_dict(
    model: nn.Module,
    state: Dict[str, torch.Tensor],
    sync_old_if_missing: bool = True,
) -> None:
    with torch.no_grad():
        for name, module in iter_lora_modules(model):
            ka = f"{name}.lora_A"
            kb = f"{name}.lora_B"
            if ka not in state or kb not in state:
                raise KeyError(f"Missing LoRA weights for '{name}' in checkpoint")
            module.lora_A.copy_(state[ka].to(device=module.lora_A.device, dtype=torch.float32))
            module.lora_B.copy_(state[kb].to(device=module.lora_B.device, dtype=torch.float32))
            oka = f"{name}.old_lora_A"
            okb = f"{name}.old_lora_B"
            if oka in state and okb in state:
                module.old_lora_A.copy_(state[oka].to(device=module.old_lora_A.device, dtype=torch.float32))
                module.old_lora_B.copy_(state[okb].to(device=module.old_lora_B.device, dtype=torch.float32))
            elif sync_old_if_missing:
                module.sync_old(ema_decay=0.0)
            eka = f"{name}.ema_lora_A"
            ekb = f"{name}.ema_lora_B"
            if eka in state and ekb in state:
                module.ema_lora_A.copy_(state[eka].to(device=module.ema_lora_A.device, dtype=torch.float32))
                module.ema_lora_B.copy_(state[ekb].to(device=module.ema_lora_B.device, dtype=torch.float32))
            else:
                module.ema_lora_A.copy_(module.lora_A.detach())
                module.ema_lora_B.copy_(module.lora_B.detach())


def save_lora_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    critic: Optional[nn.Module] = None,
    metadata: Optional[Dict[str, Any]] = None,
    include_old: bool = False,
    source: Literal["policy", "ema"] = "policy",
    include_ema: bool = False,
    router: Optional[nn.Module] = None,
) -> Path:
    """Save compact LoRA-only checkpoint (~49MB in bf16 for Sigma-3B r=16)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "lora": get_lora_state_dict(
            model,
            dtype=torch.bfloat16,
            include_old=include_old,
            source=source,
            include_ema=include_ema,
        ),
        "metadata": metadata or {},
    }
    if critic is not None:
        payload["critic"] = {
            k: v.detach().cpu().to(torch.bfloat16) for k, v in critic.state_dict().items()
        }
    if router is not None:
        payload["router"] = {
            k: v.detach().cpu().float() for k, v in router.state_dict().items()
        }
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, p)
    return p


def load_lora_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    critic: Optional[nn.Module] = None,
    router: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    load_lora_state_dict(model, payload["lora"], sync_old_if_missing=True)
    if critic is not None and "critic" in payload:
        critic.load_state_dict(
            {k: v.to(dtype=next(critic.parameters()).dtype) for k, v in payload["critic"].items()}
        )
    if router is not None and "router" in payload:
        router.load_state_dict(
            {k: v.to(dtype=next(router.parameters()).dtype) for k, v in payload["router"].items()}
        )
    return payload.get("metadata", {})
