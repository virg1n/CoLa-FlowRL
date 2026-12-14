"""Offline unit and end-to-end mock tests for v8 4-GPU DDP Hero RL features."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from cdlm_rl.config import EvalConfig, ExperimentConfig, LoRAConfig, RolloutConfig, load_config
from cdlm_rl.data import PromptItem, _extract_hf_math_row, encode_prompt_ids
from cdlm_rl.dist_utils import (
    DistContext,
    all_reduce_sum_grads,
    all_reduce_sum_scalar,
    broadcast_int_flags,
    is_main,
)
from cdlm_rl.evaluator import evaluate_model
from cdlm_rl.rollout import generate_sequence_group, rollout_from_cache
from cdlm_rl.sigma_adapter import SigmaAdapter
from cdlm_rl.trainer import CDLMTrainer
from test_end_to_end_mock import TinySigmaConfig, TinySigmaModel, TinyTokenizer


def _fake_prompts(n: int) -> list[PromptItem]:
    return [
        PromptItem(prompt_id=f"p{i}", question=f"Compute {i}+{i}.", ground_truth=str(2 * i))
        for i in range(n)
    ]


def _build_tiny_adapter(with_lora: bool = True) -> SigmaAdapter:
    cfg = TinySigmaConfig()
    model = TinySigmaModel(cfg)
    tok = TinyTokenizer()
    if with_lora:
        from cdlm_rl.lora import inject_stream_gated_lora

        ctrl = inject_stream_gated_lora(model, LoRAConfig(r=4, alpha=8.0, stream_gated=True))
    else:
        ctrl = None
    return SigmaAdapter(model, tok, controller=ctrl)


def test_multi_temp_and_top_p_rollout_deterministic_and_eval_greedy() -> None:
    adapter = _build_tiny_adapter()
    item = PromptItem(prompt_id="p0", question="What is 2+2?", ground_truth="4")
    p_ids = encode_prompt_ids(item, adapter)
    rollout_cfg = RolloutConfig(
        max_new_tokens=16,
        block_length=8,
        steps=4,
        score_temp=0.5,
        group_score_temps=[0.35, 0.75],
        last_step_sampling="top_p",
        last_step_temp=0.8,
        last_step_top_p=0.9,
        eval_last_step_sampling="argmax",
        eval_score_temp=0.3,
    )

    from cdlm_rl.config import BranchingConfig

    branch_cfg = BranchingConfig(enabled=False, group_size=4, skip_zero_variance=False)
    samples1, trajs1, _ = generate_sequence_group(
        adapter=adapter,
        prompt_ids=p_ids,
        ground_truth="4",
        verifier_fn=lambda text, gt: (1.0 if "4" in text else 0.0, None, "4" in text, True),
        rollout_cfg=rollout_cfg,
        branch_cfg=branch_cfg,
        base_seed=12345,
    )
    samples2, trajs2, _ = generate_sequence_group(
        adapter=adapter,
        prompt_ids=p_ids,
        ground_truth="4",
        verifier_fn=lambda text, gt: (1.0 if "4" in text else 0.0, None, "4" in text, True),
        rollout_cfg=rollout_cfg,
        branch_cfg=branch_cfg,
        base_seed=12345,
    )
    assert len(trajs1) == 4 and len(samples1) > 0
    for t1, t2 in zip(trajs1, trajs2):
        assert torch.equal(t1.gen_ids, t2.gen_ids)

    # Confirm for_eval=True stays greedy argmax (identical regardless of group_score_temps / top_p).
    from cdlm_rl.rollout import _encode_single_prefix

    cache, kv, plen = _encode_single_prefix(adapter, p_ids)
    ev1, _, _ = rollout_from_cache(
        adapter=adapter,
        prompt_ids_list=[p_ids],
        initial_cache=cache,
        initial_key_valid=kv,
        prompt_lengths=plen,
        rollout_cfg=rollout_cfg,
        row_seeds=[999],
        for_eval=True,
        row_score_temps=[0.9],
    )
    plain_cfg = RolloutConfig(
        max_new_tokens=16,
        block_length=8,
        steps=4,
        eval_last_step_sampling="argmax",
        eval_score_temp=0.3,
    )
    ev2, _, _ = rollout_from_cache(
        adapter=adapter,
        prompt_ids_list=[p_ids],
        initial_cache=cache,
        initial_key_valid=kv,
        prompt_lengths=plen,
        rollout_cfg=plain_cfg,
        row_seeds=[999],
        for_eval=True,
    )
    assert torch.equal(ev1[0].gen_ids, ev2[0].gen_ids)


def test_extract_hf_math_row_schemas() -> None:
    # Standard MATH schema
    q1, a1 = _extract_hf_math_row({"problem": "Compute 1+1.", "answer": "2"})
    assert q1 == "Compute 1+1." and a1 == "2"

    # DAPO-Math-17k chat-list prompt + reward_model schema
    dapo_ex = {
        "prompt": [
            {
                "role": "user",
                "content": (
                    "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n"
                    "Find x if x^2 = 9 and x > 0.\n\n"
                    'Remember to put your answer on its own line after "Answer:".'
                ),
            }
        ],
        "reward_model": {"ground_truth": "3"},
    }
    q2, a2 = _extract_hf_math_row(dapo_ex)
    assert q2 == "Find x if x^2 = 9 and x > 0."
    assert a2 == "3"


def test_evaluate_model_multi_rollout_avg_maj_pass_at_k(tmp_path: Path) -> None:
    adapter = _build_tiny_adapter()
    eval_items = _fake_prompts(3)
    rollout_cfg = RolloutConfig(max_new_tokens=16, block_length=8, steps=3, eval_score_temp=0.3)
    eval_cfg = EvalConfig(full_eval_num_samples=3, eval_batch_size=2, num_rollouts=4, eval_seed=77)

    # Alternate verifier answers per rollout call so maj@K and pass@K are exercised cleanly.
    call_idx = {"i": 0}

    def fake_verifier(item: PromptItem, format_reward: float = 0.0):
        def _fn(text: str, gt: str):
            k = call_idx["i"] % 4
            call_idx["i"] += 1
            if item.prompt_id == "p0":
                # 3 wrong ("99") vs 1 correct (gt) -> pass@4=1, maj@4=0
                ok = k == 0
                return (1.0 if ok else 0.0, gt if ok else "99", ok, True)
            if item.prompt_id == "p1":
                # 3 correct (gt) vs 1 wrong -> pass@4=1, maj@4=1
                ok = k < 3
                return (1.0 if ok else 0.0, gt if ok else "99", ok, True)
            # p2: all wrong -> pass@4=0, maj@4=0
            return (0.0, "99", False, True)

        return _fn

    with patch("cdlm_rl.evaluator.make_verifier_fn", side_effect=fake_verifier):
        metrics = evaluate_model(
            adapter=adapter,
            eval_items=eval_items,
            rollout_cfg=rollout_cfg,
            eval_cfg=eval_cfg,
            num_samples=3,
            mode="standalone",
            output_dir=tmp_path,
            num_rollouts=4,
        )

    assert metrics["num_rollouts"] == 4
    # Total rollouts = 12; correct = 1 (p0) + 3 (p1) + 0 (p2) = 4 -> 4/12
    assert abs(metrics["avg_at_k"] - (4.0 / 12.0)) < 1e-5
    # pass@4: p0 and p1 solved -> 2/3
    assert abs(metrics["pass_at_k"] - (2.0 / 3.0)) < 1e-5
    # maj@4: only p1 has majority correct -> 1/3
    assert abs(metrics["maj_at_k"] - (1.0 / 3.0)) < 1e-5
    assert (tmp_path / "eval_metrics.jsonl").exists()


def test_dapo_dynamic_sampling_and_mock_v8_runs(tmp_path: Path) -> None:
    # 1. Test DAPO resampling skips zero-variance prompts up to max_resample_rounds
    adapter = _build_tiny_adapter()
    cfg = load_config(ROOT / "configs" / "v8_hero_instruct.yaml")
    cfg.rollout.max_new_tokens = 16
    cfg.rollout.block_length = 8
    cfg.rollout.steps = 3
    cfg.branching.group_size = 4
    cfg.branching.dynamic_sampling = True
    cfg.branching.max_resample_rounds = 3
    cfg.train.prompts_per_step = 1
    cfg.train.total_steps = 2
    cfg.eval.run_initial_eval = True
    cfg.eval.initial_eval_mode = "fast"
    cfg.eval.fast_eval_num_samples = 2
    cfg.eval.full_eval_num_samples = 2
    cfg.eval.eval_batch_size = 2
    cfg.storage.output_dir = str(tmp_path / "v8_inst")
    cfg.storage.runs_root_dir = str(tmp_path)

    train_items = [
        PromptItem(prompt_id=f"tr_{i}", question=f"Q{i}", ground_truth="4") for i in range(6)
    ]
    eval_items = _fake_prompts(2)

    trainer = CDLMTrainer(cfg=cfg, adapter=adapter, train_items=train_items, eval_items=eval_items)
    # Mark first 2 prompts as all-0, third as mixed 50/50 -> DAPO should attempt 3 and keep 1!
    seen_prompts: list[str] = []

    def fake_gen_seq(**kwargs):
        from cdlm_rl.rollout import RolloutBatchStats, TrainingBlockSample, Trajectory

        idx = len(seen_prompts)
        seen_prompts.append(str(kwargs["base_seed"]))
        p_ids = kwargs["prompt_ids"]
        is_mixed = idx >= 2
        trajs = []
        samples = []
        for g_i in range(4):
            r = 1.0 if (is_mixed and g_i < 2) else 0.0
            blk_toks = torch.ones(8, dtype=torch.long)
            vm = torch.ones(8, dtype=torch.float32)
            trajs.append(Trajectory(prompt_ids=p_ids, gen_ids=blk_toks, blocks=[], reward=r, is_correct=(r > 0.5)))
            if is_mixed:
                adv = 1.0 if r > 0.5 else -1.0
                samples.append(
                    TrainingBlockSample(
                        traj_id=kwargs["traj_id_start"] + g_i,
                        prompt_ids=p_ids,
                        prefix_gen_ids=torch.empty(0, dtype=torch.long),
                        block_token_ids=blk_toks,
                        valid_mask=vm,
                        block_idx=0,
                        advantage=adv,
                        sample_weight=1.0,
                        reward=r,
                        step_records=[],
                    )
                )
        st = RolloutBatchStats(
            rollout_tokens=32,
            rollout_blocks=4,
            rollout_nfe=16,
            num_roots=4,
            active_groups=1 if is_mixed else 0,
            total_groups=1,
        )
        return samples, trajs, st

    with patch("cdlm_rl.trainer.generate_sequence_group", side_effect=fake_gen_seq):
        samples, stats, _, _ = trainer._collect_step_samples(step=0)
    assert trainer._last_dapo_attempts == 3
    assert trainer._last_dapo_kept == 1
    assert len(samples) == 4
    assert stats.active_groups == 1

    # 2. End-to-end real tiny run with v8_hero_base config (dual_dpo_rft + multi-temp + top_p + DAPO)
    adapter_base = _build_tiny_adapter()
    cfg_base = load_config(ROOT / "configs" / "v8_hero_base.yaml")
    cfg_base.rollout.max_new_tokens = 16
    cfg_base.rollout.block_length = 8
    cfg_base.rollout.steps = 3
    cfg_base.branching.group_size = 4
    cfg_base.branching.skip_zero_variance = False  # guarantee update on tiny random weights
    cfg_base.branching.dynamic_sampling = False
    cfg_base.train.prompts_per_step = 1
    cfg_base.train.total_steps = 1
    cfg_base.eval.run_initial_eval = True
    cfg_base.eval.initial_eval_mode = "full"
    cfg_base.eval.full_eval_num_samples = 2
    cfg_base.eval.eval_batch_size = 2
    cfg_base.storage.output_dir = str(tmp_path / "v8_base")
    cfg_base.storage.runs_root_dir = str(tmp_path)

    trainer_base = CDLMTrainer(
        cfg=cfg_base, adapter=adapter_base, train_items=train_items, eval_items=eval_items
    )
    summary = trainer_base.train()
    assert summary["final_step"] == 1
    assert (Path(cfg_base.storage.output_dir) / "final_adapter.pt").exists()
    assert (Path(cfg_base.storage.output_dir) / "train_metrics.jsonl").exists()


def test_dist_utils_all_reduce_sum_grads_handles_none_and_dtype() -> None:
    p1 = nn.Parameter(torch.ones(2, 2, dtype=torch.float32))
    p2 = nn.Parameter(torch.ones(3, dtype=torch.float32))
    p1.grad = torch.full((2, 2), 1.5, dtype=torch.float32)
    p2.grad = None  # simulates a rank with no local samples or unused param

    ctx_single = DistContext(rank=0, world_size=1, local_rank=0, enabled=False)
    assert is_main(ctx_single)
    assert all_reduce_sum_scalar(3.5, torch.device("cpu"), ctx_single) == 3.5
    assert broadcast_int_flags([1, 2], torch.device("cpu"), ctx_single) == [1, 2]
    all_reduce_sum_grads([p1, p2], torch.device("cpu"), ctx_single)
    assert torch.allclose(p1.grad, torch.full((2, 2), 1.5))
    assert p2.grad is None

    # Simulate enabled world_size=2 by mocking dist.is_initialized & dist.all_reduce (doubles flat buffer)
    ctx_ddp = DistContext(rank=1, world_size=2, local_rank=1, enabled=True)
    assert not is_main(ctx_ddp)
    with (
        patch("cdlm_rl.dist_utils.dist.is_initialized", return_value=True),
        patch("cdlm_rl.dist_utils.dist.all_reduce", side_effect=lambda t, op=None: t.mul_(2.0)),
    ):
        all_reduce_sum_grads([p1, p2], torch.device("cpu"), ctx_ddp)
    assert torch.allclose(p1.grad, torch.full((2, 2), 3.0))
    assert p2.grad is not None and torch.allclose(p2.grad, torch.zeros(3))


def test_launch_v8_ddp_hero_sh_has_lf_line_endings() -> None:
    sh_path = ROOT / "scripts" / "launch_v8_ddp_hero.sh"
    assert sh_path.exists()
    raw = sh_path.read_bytes()
    assert b"\r" not in raw, "launch_v8_ddp_hero.sh must use LF (\\n) line endings only"
    assert b"torch.distributed.run" in raw
    assert b"delete_hf_model_cache" in raw
