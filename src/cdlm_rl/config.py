"""Structured configuration dataclasses and YAML loader with dotted CLI overrides."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
import os
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import yaml


@dataclass
class ModelConfig:
    path: str = "../dlm24/models/nvidia--Nemotron-Labs-Sigma-3B-instruct"
    family: str = "auto"  # "auto", "sigma", or "flung"
    dtype: str = "bfloat16"
    device: str = "cuda"
    enable_thinking: bool = False
    add_bos: bool = False
    gradient_checkpointing: bool = False
    trust_remote_code: bool = True


@dataclass
class LoRAConfig:
    r: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    stream_gated: bool = True
    ema_decay: float = 0.5  # DiffusionNFT EMA for pi_old (0.0 = exact snapshot sync)
    eval_ema_decay: float = 0.0  # EMA decay for smoothed eval/best weights (0.0 = disabled)


@dataclass
class RolloutConfig:
    max_new_tokens: int = 1024
    block_length: int = 32
    steps: int = 16
    sampler: str = "ddim"  # "ddim", "ddpm", or "fresh_x0" (auto-set for Phased DMD)
    time_schedule: str = "log_snr"  # "log_snr" or "edm_sigma"
    time_rho: float = 7.0
    sampling_gamma_bounds: Optional[Tuple[float, float]] = None
    guidance_scale: float = 3.0
    score_temp: float = 0.5
    group_score_temps: Optional[List[float]] = None  # multi-temperature exploration across group members (train only)
    last_step_sampling: str = "argmax"  # "argmax", "softmax", or "top_p"
    last_step_temp: float = 1.0
    last_step_top_p: float = 1.0
    top_p: float = 0.9  # nucleus mask on clean state estimate during denoising (FLUNG)
    stable_stop: int = 0  # stop denoising block once argmax is unchanged for N steps (FLUNG: 4)
    eval_last_step_sampling: str = "argmax"
    eval_guidance_scale: Optional[float] = None
    eval_score_temp: Optional[float] = 0.3
    eval_top_p: Optional[float] = 0.9
    eval_steps: Optional[int] = None
    cache_step_records: bool = True


@dataclass
class BranchingConfig:
    enabled: bool = False
    group_size: int = 8  # used when branching.enabled=False (sequence-level)
    root_group_size: int = 4  # G_root when branching.enabled=True
    num_branch_points: int = 1
    branch_width: int = 4  # K continuations per selected branch point
    block_discount: float = 0.95  # gamma_block for blocks b > b*
    root_loss_weight: float = 0.5
    branch_loss_weight: float = 1.0
    branch_only_split_block: bool = False
    uncertainty_metric: str = "entropy"  # "entropy" or "critic"
    min_branch_block_idx: int = 1
    max_train_blocks_per_traj: int = 6  # subsample blocks per trajectory (0 = all); always keeps split block b*
    advantage_mode: str = "centered"  # exact zero-sum in [-1, 1] ("centered" or "grpo_balanced")
    skip_zero_variance: bool = True
    dynamic_sampling: bool = False  # DAPO: resample prompts when group has 0% or 100% pass rate
    max_resample_rounds: int = 3  # cap extra draws per rank so no GPU stalls DDP barrier


@dataclass
class LossConfig:
    objective: str = "diffusion_nft"  # "diffusion_nft", "awr", "rft", "dpo_rft", "dual_dpo_rft", "ce_grpo", "ce_awr"
    beta: float = 1.0  # DiffusionNFT / DPO beta
    clip_eps: float = 0.2  # lower PPO/GRPO clip epsilon for ce_grpo
    clip_eps_high: float = 0.28  # upper DAPO clip-higher epsilon for ce_grpo
    flung_self_cond_prob: float = 0.5  # probability of 1-step no-grad self-conditioning on FLUNG training steps
    flung_active_t_min: float = 0.0  # >0 restricts FLUNG forward/DPO sampling to gamma_grid >= flung_active_t_min
    flung_active_t_max: float = 1.0  # <1.0 restricts FLUNG sampling to gamma <= flung_active_t_max (avoids pure-noise CE domination)
    rft_weight: float = 0.25
    dual_l2_weight: float = 2.0
    dual_ce_weight: float = 0.5
    max_pairs_per_group: int = 3
    awr_tau: float = 0.5
    awr_clip_min: float = 0.05
    awr_clip_max: float = 5.0
    cat_kl_coef: float = 0.03
    adaptive_kl: bool = False
    target_kl: float = 0.12
    kl_coef_min: float = 0.01
    kl_coef_max: float = 2.0
    kl_adapt_rate: float = 1.15
    l2_ref_coef: float = 0.05
    time_weight_mode: str = "uniform"  # "uniform", "min_snr", "sigmoid"
    timestep_mode: str = "hybrid"  # "trajectory", "forward", "hybrid"
    late_timestep_prob: float = 0.75  # focus mass on mid-to-late steps [steps//4, steps]
    num_train_timesteps_per_block: int = 4
    train_guidance_scale: float = 1.0  # conditional branch during training for efficiency & clean KL
    format_reward: float = 0.0  # pure verifiable binary reward by default (avoids amplifying wrong boxed answers)


@dataclass
class CriticConfig:
    enabled: bool = False
    hidden_dim: int = 512
    loss_coef: float = 0.2
    lr: float = 1e-4
    use_for_branching: bool = True
    prune_threshold: Optional[float] = None  # optional test-time pruning threshold


@dataclass
class AdaptiveComputeConfig:
    enabled: bool = False
    mode: str = "adastep"  # "adastep" or "draft_escalate"
    step_choices: List[int] = field(default_factory=lambda: [8, 16, 32])
    draft_steps: int = 8
    escalate_steps: int = 32
    hidden_dim: int = 256
    nfe_penalty: float = 0.15  # collapse-proof: R = r * (1 - nfe_penalty * u_bar)
    entropy_coef: float = 0.02
    clip_eps: float = 0.2
    router_lr: float = 3e-4
    router_epochs: int = 2
    initial_accept_bias: float = 0.7  # ~67% accept / 33% escalate initial prior for draft_escalate


@dataclass
class DataConfig:
    dataset: str = "math_l35"  # "math_l45", "math_l35", "gsm8k", "math", "mbpp", "mbpp_full", "humaneval", or "jsonl"
    cache_dir: str = "data"
    ebg_data_dir: Optional[str] = None
    train_path: Optional[str] = None
    eval_path: Optional[str] = None
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None
    seed: int = 42


@dataclass
class TrainConfig:
    seed: int = 42
    total_steps: int = 1000
    max_wall_time_hours: float = 0.0  # 0.0 = unlimited; gracefully stops and runs final eval when reached
    prompts_per_step: int = 2
    num_epochs: int = 1
    lr: float = 2e-5
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.99)
    warmup_steps: int = 20
    lr_scheduler: str = "cosine"  # "cosine" or "constant"
    max_grad_norm: float = 1.0
    grad_accum_blocks: int = 4  # optimizer step is per RL iteration; backward runs per block/microbatch
    log_every_steps: int = 1


@dataclass
class EvalConfig:
    run_initial_eval: bool = True
    initial_eval_mode: str = "fast"  # "fast" or "full"
    fast_eval_every_steps: int = 50
    fast_eval_num_samples: int = 32
    full_eval_every_hours: float = 3.0
    full_eval_every_steps: int = 0  # 0 = disabled (wall-clock 3h trigger is active)
    full_eval_num_samples: int = 128
    eval_batch_size: int = 8
    eval_seed: int = 1234
    num_rollouts: int = 1  # >1 enables avg@K / maj@K / pass@K (e.g., AIME24/25, AMC23)
    max_saved_sample_files: int = 3
    num_logged_samples: int = 10


@dataclass
class StorageConfig:
    output_dir: str = "runs/exp"
    save_every_steps: int = 100
    max_checkpoints_to_keep: int = 3
    max_total_runs_gb: float = 9.0
    runs_root_dir: str = "runs"


@dataclass
class ExperimentConfig:
    name: str = "exp"
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    branching: BranchingConfig = field(default_factory=BranchingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    adaptive_compute: AdaptiveComputeConfig = field(default_factory=AdaptiveComputeConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
        with tmp.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, allow_unicode=True)
        os.replace(tmp, p)


def _update_dataclass(obj: Any, data: dict[str, Any]) -> Any:
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict to update {type(obj).__name__}, got {type(data).__name__}")
    field_map = {f.name: f for f in fields(obj)}
    for key, val in data.items():
        if key not in field_map:
            raise KeyError(f"Unknown config field '{key}' in {type(obj).__name__}")
        cur = getattr(obj, key)
        if is_dataclass(cur):
            if val is not None:
                _update_dataclass(cur, val)
        else:
            if isinstance(cur, tuple) and isinstance(val, list):
                val = tuple(val)
            setattr(obj, key, val)
    return obj


def _parse_override_value(raw: str) -> Any:
    loaded = yaml.safe_load(raw)
    return loaded


def apply_overrides(cfg: ExperimentConfig, overrides: Sequence[str]) -> ExperimentConfig:
    """Apply dotted overrides like `train.lr=3e-5` or `branching.enabled=true`."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'; expected key=value")
        key_path, raw_val = item.split("=", 1)
        parts = key_path.strip().split(".")
        val = _parse_override_value(raw_val.strip())
        target: Any = cfg
        for part in parts[:-1]:
            if not hasattr(target, part):
                raise KeyError(f"Unknown config path '{key_path}' (missing '{part}')")
            target = getattr(target, part)
        leaf = parts[-1]
        if not hasattr(target, leaf):
            raise KeyError(f"Unknown config path '{key_path}' (missing '{leaf}')")
        cur = getattr(target, leaf)
        if isinstance(cur, tuple) and isinstance(val, list):
            val = tuple(val)
        setattr(target, leaf, val)
    return cfg


def load_config(
    path: Union[str, Path],
    overrides: Optional[Sequence[str]] = None,
) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file and apply optional dotted overrides."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = ExperimentConfig()
    _update_dataclass(cfg, copy.deepcopy(raw))
    if overrides:
        apply_overrides(cfg, overrides)
    return cfg
