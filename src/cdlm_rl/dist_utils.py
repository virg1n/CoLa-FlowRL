"""Deadlock-free distributed (4-GPU DDP) utilities for CoLa-FlowRL."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import os
from typing import Any, List, Optional, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

from .lora import iter_lora_modules, lora_parameters


@dataclass
class DistContext:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    enabled: bool = False


def is_main(ctx: Optional[DistContext]) -> bool:
    return ctx is None or not ctx.enabled or ctx.rank == 0


def init_distributed(timeout_minutes: int = 60) -> DistContext:
    """Initialize torch.distributed when launched under torchrun (WORLD_SIZE > 1)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size <= 1:
        return DistContext(rank=0, world_size=1, local_rank=0, enabled=False)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        backend = "nccl"
    else:
        backend = "gloo"

    if not dist.is_initialized():
        dist.init_process_group(
            backend=backend,
            timeout=timedelta(minutes=int(timeout_minutes)),
        )
    return DistContext(
        rank=dist.get_rank(),
        world_size=dist.get_world_size(),
        local_rank=local_rank,
        enabled=True,
    )


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier(ctx: Optional[DistContext]) -> None:
    if ctx is not None and ctx.enabled and dist.is_initialized():
        dist.barrier()


def broadcast_model_state(
    model: nn.Module,
    critic: Optional[nn.Module],
    router: Optional[nn.Module],
    ctx: Optional[DistContext],
) -> None:
    """Broadcast all LoRA weights/buffers, critic, and router from rank 0 so ranks start identical."""
    if ctx is None or not ctx.enabled or not dist.is_initialized():
        return
    with torch.no_grad():
        for p in lora_parameters(model):
            dist.broadcast(p.data, src=0)
        for _, mod in iter_lora_modules(model):
            for buf_name in ("old_lora_A", "old_lora_B", "ema_lora_A", "ema_lora_B"):
                buf = getattr(mod, buf_name, None)
                if buf is not None:
                    dist.broadcast(buf.data, src=0)
        if critic is not None:
            for p in critic.parameters():
                dist.broadcast(p.data, src=0)
        if router is not None:
            for p in router.parameters():
                dist.broadcast(p.data, src=0)


def broadcast_int_flags(
    flags: Sequence[int],
    device: torch.device,
    ctx: Optional[DistContext],
) -> List[int]:
    """Broadcast integer control flags from rank 0 so wall-clock/STOP checks never skew across ranks."""
    if ctx is None or not ctx.enabled or not dist.is_initialized():
        return [int(v) for v in flags]
    t = torch.tensor([int(v) for v in flags], dtype=torch.long, device=device)
    dist.broadcast(t, src=0)
    return [int(v) for v in t.tolist()]


def all_reduce_sum_scalar(
    val: float,
    device: torch.device,
    ctx: Optional[DistContext],
) -> float:
    if ctx is None or not ctx.enabled or not dist.is_initialized():
        return float(val)
    t = torch.tensor([float(val)], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


def all_reduce_sum_vector(
    vals: Sequence[float],
    device: torch.device,
    ctx: Optional[DistContext],
) -> List[float]:
    if ctx is None or not ctx.enabled or not dist.is_initialized():
        return [float(v) for v in vals]
    t = torch.tensor([float(v) for v in vals], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return [float(v) for v in t.tolist()]


def all_reduce_sum_grads(
    params: Sequence[nn.Parameter],
    device: torch.device,
    ctx: Optional[DistContext],
) -> None:
    """Deadlock-free flat-buffer SUM all-reduce across all trainable params (handles p.grad is None)."""
    if ctx is None or not ctx.enabled or not dist.is_initialized() or not params:
        return

    total_numel = sum(p.numel() for p in params)
    if total_numel == 0:
        return

    flat = torch.zeros(total_numel, dtype=torch.float32, device=device)
    offset = 0
    for p in params:
        n = p.numel()
        if p.grad is not None:
            flat[offset : offset + n].copy_(p.grad.detach().reshape(-1).float())
        offset += n

    dist.all_reduce(flat, op=dist.ReduceOp.SUM)

    offset = 0
    for p in params:
        n = p.numel()
        chunk = flat[offset : offset + n].view_as(p.data).to(dtype=p.dtype)
        if p.grad is None:
            p.grad = chunk.clone()
        else:
            p.grad.copy_(chunk)
        offset += n


def all_gather_objects(obj: Any, ctx: Optional[DistContext]) -> List[Any]:
    if ctx is None or not ctx.enabled or not dist.is_initialized():
        return [obj]
    out: List[Any] = [None] * ctx.world_size
    dist.all_gather_object(out, obj)
    return out
