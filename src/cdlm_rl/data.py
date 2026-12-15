"""Lightweight dataset loading, offline EBG JSONL discovery, and Sigma prompt formatting."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from .config import DataConfig
from .sigma_adapter import SigmaAdapter
from .verifiers import verify_code, verify_math

MATH_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class PromptItem:
    prompt_id: str
    question: str
    ground_truth: Any
    task_type: str = "math"
    extra: Dict[str, Any] = field(default_factory=dict)


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _to_prompt_items(rows: List[Dict[str, Any]], max_samples: Optional[int]) -> List[PromptItem]:
    if max_samples is not None and max_samples > 0:
        rows = rows[:max_samples]
    items: List[PromptItem] = []
    for idx, r in enumerate(rows):
        pid = r.get("prompt_id") or r.get("uid") or str(idx)
        gt = r["ground_truth"] if "ground_truth" in r else r["gold"]
        extra = dict(r.get("extra", {}))
        if "level" in r and "level" not in extra:
            extra["level"] = r["level"]
        if "dataset" in r and "dataset" not in extra:
            extra["dataset"] = r["dataset"]
        items.append(
            PromptItem(
                prompt_id=str(pid),
                question=str(r["question"]),
                ground_truth=gt,
                task_type=str(r.get("task_type", "code" if r.get("dataset") == "code" else "math")),
                extra=extra,
            )
        )
    return items


def _candidate_ebg_dirs(cfg: DataConfig) -> List[Path]:
    dirs: List[Path] = [Path(cfg.cache_dir)]
    if cfg.ebg_data_dir:
        dirs.append(Path(cfg.ebg_data_dir))
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        dirs.append(Path(env_dir))
    dirs.extend(
        [
            _REPO_ROOT / "data",
            _REPO_ROOT.parent / "EBG" / "data",
            _REPO_ROOT.parent.parent / "EBG" / "data",
        ]
    )
    seen: set[str] = set()
    unique: List[Path] = []
    for d in dirs:
        s = str(d)
        if s not in seen:
            seen.add(s)
            unique.append(d)
    return unique


def _try_load_ebg_local(
    name: str,
    cfg: DataConfig,
) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """Auto-discover compact offline EBG-format JSONL files if present."""
    for d in _candidate_ebg_dirs(cfg):
        if name == "gsm8k":
            tr_p, ev_p = d / "gsm8k_train.jsonl", d / "gsm8k_test.jsonl"
            if tr_p.is_file() and ev_p.is_file():
                return _read_jsonl(tr_p), _read_jsonl(ev_p)
        elif name in ("math", "math_l35", "math_l45"):
            tr_p, ev_p = d / "math_train12k.jsonl", d / "math500.jsonl"
            dev_p = d / "dev_ids.json"
            if tr_p.is_file() and ev_p.is_file():
                train_all = _read_jsonl(tr_p)
                eval_all = _read_jsonl(ev_p)
                dev_uids: set[str] = set()
                if dev_p.is_file():
                    with dev_p.open("r", encoding="utf-8") as f:
                        dev_uids = set(json.load(f).get("ids", []))
                if name in ("math_l35", "math_l45"):
                    allowed = (4, 5) if name == "math_l45" else (3, 4, 5)
                    train_rows = [
                        r
                        for r in train_all
                        if str(r.get("uid", "")).startswith("train/")
                        and r.get("uid") not in dev_uids
                        and r.get("level") in allowed
                    ]
                    if not train_rows:
                        train_rows = [
                            r
                            for r in train_all
                            if r.get("uid") not in dev_uids and r.get("level") in allowed
                        ]
                else:
                    train_rows = [r for r in train_all if r.get("uid") not in dev_uids]
                return train_rows, eval_all
        elif name == "mbpp":
            tr_p, ev_p = d / "mbpp_train.jsonl", d / "mbpp_test.jsonl"
            if tr_p.is_file() and ev_p.is_file():
                return _read_jsonl(tr_p), _read_jsonl(ev_p)
    return None


def _extract_hf_math_row(ex: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Defensively extract (question, ground_truth) from flat or chat-list HF math schemas."""
    q_raw = ex.get("problem")
    if q_raw is None:
        q_raw = ex.get("question")
    if q_raw is None and isinstance(ex.get("prompt"), list):
        # Handle BytedTsinghua-SIA/DAPO-Math-17k chat-list prompt schema.
        for msg in ex["prompt"]:
            if isinstance(msg, dict) and msg.get("role") == "user":
                q_raw = str(msg.get("content", ""))
                break
        if q_raw is None and ex["prompt"]:
            first = ex["prompt"][0]
            q_raw = str(first.get("content", "")) if isinstance(first, dict) else str(first)
    elif q_raw is None and ex.get("prompt") is not None:
        q_raw = str(ex["prompt"])

    if not q_raw:
        return None, None
    q_str = str(q_raw).strip()
    # Strip DAPO-Math-17k wrapper boilerplate if present so our Sigma chat template stays clean.
    dapo_prefix = "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem."
    if q_str.startswith(dapo_prefix):
        q_str = q_str[len(dapo_prefix) :].strip()
    dapo_suffix = 'Remember to put your answer on its own line after "Answer:".'
    if q_str.endswith(dapo_suffix):
        q_str = q_str[: -len(dapo_suffix)].strip()

    ans_raw = ex.get("answer")
    if ans_raw is None:
        ans_raw = ex.get("ground_truth")
    if ans_raw is None and isinstance(ex.get("reward_model"), dict):
        ans_raw = ex["reward_model"].get("ground_truth")
    if ans_raw is None and ex.get("solution"):
        from .verifiers.math_verifier import extract_predicted_answer

        extracted, _ = extract_predicted_answer(str(ex["solution"]))
        ans_raw = extracted or str(ex["solution"])

    if ans_raw is None:
        return None, None
    return q_str, str(ans_raw).strip()


def _normalize_q(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _load_or_cache_hf_dataset(
    name: str,
    cache_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train_cache = cache_dir / name / "train.jsonl"
    eval_cache = cache_dir / name / "eval.jsonl"
    if train_cache.exists() and eval_cache.exists():
        return _read_jsonl(train_cache), _read_jsonl(eval_cache)

    from datasets import load_dataset

    train_rows: List[Dict[str, Any]] = []
    eval_rows: List[Dict[str, Any]] = []

    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main")
        for idx, ex in enumerate(ds["train"]):
            ans = ex["answer"].split("####")[-1].strip()
            train_rows.append(
                {
                    "prompt_id": f"gsm8k_train_{idx}",
                    "question": ex["question"],
                    "ground_truth": ans,
                    "task_type": "math",
                }
            )
        for idx, ex in enumerate(ds["test"]):
            ans = ex["answer"].split("####")[-1].strip()
            eval_rows.append(
                {
                    "prompt_id": f"gsm8k_test_{idx}",
                    "question": ex["question"],
                    "ground_truth": ans,
                    "task_type": "math",
                }
            )
    elif name in ("math", "math_l35", "math_l45"):
        try:
            ds_train = load_dataset("qwedsacf/competition_math", split="train")
        except Exception:
            ds_train = load_dataset("EleutherAI/hendrycks_math", "all", split="train")
        for idx, ex in enumerate(ds_train):
            from .verifiers.math_verifier import extract_predicted_answer

            lvl_raw = str(ex.get("level", ""))
            lvl = int(lvl_raw.split()[-1]) if lvl_raw.split()[-1:] and lvl_raw.split()[-1].isdigit() else None
            if name == "math_l35" and lvl not in (3, 4, 5):
                continue
            if name == "math_l45" and lvl not in (4, 5):
                continue
            ans, _ = extract_predicted_answer(ex["solution"])
            train_rows.append(
                {
                    "prompt_id": f"math_train_{idx}",
                    "question": ex["problem"],
                    "ground_truth": ans or ex["solution"],
                    "task_type": "math",
                    "level": lvl,
                }
            )
        try:
            ds_eval = load_dataset("HuggingFaceH4/MATH-500", split="test")
            for idx, ex in enumerate(ds_eval):
                eval_rows.append(
                    {
                        "prompt_id": f"math500_{idx}",
                        "question": ex["problem"],
                        "ground_truth": ex["answer"],
                        "task_type": "math",
                    }
                )
        except Exception:
            eval_rows = train_rows[-500:]
            train_rows = train_rows[:-500]
    elif name == "mbpp":
        ds = load_dataset("google-research-datasets/mbpp", "sanitized")
        for ex in ds["train"]:
            tlist = list(ex["test_list"])
            train_rows.append(
                {
                    "prompt_id": f"mbpp_train_{ex['task_id']}",
                    "question": ex["prompt"],
                    "ground_truth": tlist,
                    "task_type": "code",
                    "extra": {
                        "test_imports": ex.get("test_imports", []),
                        "example_test": tlist[0] if tlist else "",
                    },
                }
            )
        for ex in ds["test"]:
            tlist = list(ex["test_list"])
            eval_rows.append(
                {
                    "prompt_id": f"mbpp_test_{ex['task_id']}",
                    "question": ex["prompt"],
                    "ground_truth": tlist,
                    "task_type": "code",
                    "extra": {
                        "test_imports": ex.get("test_imports", []),
                        "example_test": tlist[0] if tlist else "",
                    },
                }
            )
    elif name == "mbpp_full":
        ds = load_dataset("google-research-datasets/mbpp", "full")
        for ex in list(ds["train"]) + list(ds["validation"]):
            tlist = list(ex["test_list"])
            setup_code = ex.get("test_setup_code") or ""
            train_rows.append(
                {
                    "prompt_id": f"mbpp_full_train_{ex['task_id']}",
                    "question": ex["text"],
                    "ground_truth": tlist,
                    "task_type": "code",
                    "extra": {
                        "test_imports": [setup_code] if setup_code else [],
                        "example_test": tlist[0] if tlist else "",
                    },
                }
            )
        for ex in ds["test"]:
            tlist = list(ex["test_list"])
            setup_code = ex.get("test_setup_code") or ""
            eval_rows.append(
                {
                    "prompt_id": f"mbpp_full_test_{ex['task_id']}",
                    "question": ex["text"],
                    "ground_truth": tlist,
                    "task_type": "code",
                    "extra": {
                        "test_imports": [setup_code] if setup_code else [],
                        "example_test": tlist[0] if tlist else "",
                    },
                }
            )
    elif name == "humaneval":
        ds = load_dataset("openai/openai_humaneval", split="test")
        for ex in ds:
            eval_rows.append(
                {
                    "prompt_id": ex["task_id"],
                    "question": ex["prompt"],
                    "ground_truth": [ex["test"], f"check({ex['entry_point']})"],
                    "task_type": "code",
                    "extra": {
                        "humaneval_prompt": ex["prompt"],
                        "entry_point": ex["entry_point"],
                    },
                }
            )
    elif name == "aime24":
        ds = None
        for repo_id, split in (("HuggingFaceH4/aime_2024", "train"), ("math-ai/aime24", "test")):
            try:
                ds = load_dataset(repo_id, split=split)
                break
            except Exception:
                continue
        if ds is None:
            raise RuntimeError("Could not load AIME 2024 from HuggingFaceH4/aime_2024 or math-ai/aime24")
        for idx, ex in enumerate(ds):
            q, a = _extract_hf_math_row(ex)
            if q and a is not None:
                eval_rows.append(
                    {
                        "prompt_id": f"aime24_{idx}",
                        "question": q,
                        "ground_truth": a,
                        "task_type": "math",
                    }
                )
    elif name == "aime25":
        ds_list: List[Any] = []
        try:
            ds_list = [load_dataset("math-ai/aime25", split="test")]
        except Exception:
            try:
                ds_list = [
                    load_dataset("opencompass/AIME2025", "AIME2025-I", split="test"),
                    load_dataset("opencompass/AIME2025", "AIME2025-II", split="test"),
                ]
            except Exception:
                try:
                    ds_list = [load_dataset("yentinglin/aime_2025", split="train")]
                except Exception as exc:
                    raise RuntimeError("Could not load AIME 2025 from known HF repos") from exc
        idx = 0
        for sub_ds in ds_list:
            for ex in sub_ds:
                q, a = _extract_hf_math_row(ex)
                if q and a is not None:
                    eval_rows.append(
                        {
                            "prompt_id": f"aime25_{idx}",
                            "question": q,
                            "ground_truth": a,
                            "task_type": "math",
                        }
                    )
                    idx += 1
    elif name == "amc23":
        ds = None
        for repo_id, split in (("math-ai/amc23", "test"), ("zwhe99/amc23", "test")):
            try:
                ds = load_dataset(repo_id, split=split)
                break
            except Exception:
                continue
        if ds is None:
            raise RuntimeError("Could not load AMC 23 from math-ai/amc23 or zwhe99/amc23")
        for idx, ex in enumerate(ds):
            q, a = _extract_hf_math_row(ex)
            if q and a is not None:
                eval_rows.append(
                    {
                        "prompt_id": f"amc23_{idx}",
                        "question": q,
                        "ground_truth": a,
                        "task_type": "math",
                    }
                )
    elif name == "math_dapo_mix":
        ds_eval = load_dataset("HuggingFaceH4/MATH-500", split="test")
        eval_norm: set[str] = set()
        for idx, ex in enumerate(ds_eval):
            q_str = str(ex["problem"])
            eval_norm.add(_normalize_q(q_str))
            eval_rows.append(
                {
                    "prompt_id": f"math500_{idx}",
                    "question": q_str,
                    "ground_truth": str(ex["answer"]),
                    "task_type": "math",
                }
            )

        seen_q: set[str] = set(eval_norm)
        try:
            ds_math = load_dataset("qwedsacf/competition_math", split="train")
        except Exception:
            ds_math = load_dataset("EleutherAI/hendrycks_math", "all", split="train")
        for idx, ex in enumerate(ds_math):
            lvl_raw = str(ex.get("level", ""))
            lvl = int(lvl_raw.split()[-1]) if lvl_raw.split()[-1:] and lvl_raw.split()[-1].isdigit() else None
            if lvl not in (3, 4, 5):
                continue
            q, a = _extract_hf_math_row(ex)
            if not q or a is None:
                continue
            nq = _normalize_q(q)
            if nq in seen_q:
                continue
            seen_q.add(nq)
            train_rows.append(
                {
                    "prompt_id": f"math_l35_{idx}",
                    "question": q,
                    "ground_truth": a,
                    "task_type": "math",
                    "level": lvl,
                }
            )

        try:
            ds_dapo = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
            dapo_added = 0
            for idx, ex in enumerate(ds_dapo):
                if dapo_added >= 8000:
                    break
                q, a = _extract_hf_math_row(ex)
                if not q or a is None:
                    continue
                nq = _normalize_q(q)
                if nq in seen_q:
                    continue
                seen_q.add(nq)
                train_rows.append(
                    {
                        "prompt_id": f"dapo_{idx}",
                        "question": q,
                        "ground_truth": a,
                        "task_type": "math",
                    }
                )
                dapo_added += 1
        except Exception as exc:
            print(f"[data] Warning: DAPO-Math-17k unavailable ({exc}); using MATH L3-L5 only.")
    else:
        raise ValueError(f"Unsupported dataset '{name}'")

    _write_jsonl(train_cache, train_rows)
    _write_jsonl(eval_cache, eval_rows)
    return train_rows, eval_rows


def load_datasets(cfg: DataConfig) -> Tuple[List[PromptItem], List[PromptItem]]:
    """Load train and eval splits (preferring offline JSONLs, with HF fallback)."""
    if cfg.dataset == "jsonl":
        if not cfg.train_path or not cfg.eval_path:
            raise ValueError("dataset='jsonl' requires train_path and eval_path")
        train_rows = _read_jsonl(Path(cfg.train_path))
        eval_rows = _read_jsonl(Path(cfg.eval_path))
    else:
        ebg_local = _try_load_ebg_local(cfg.dataset, cfg)
        if ebg_local is not None:
            train_rows, eval_rows = ebg_local
        else:
            train_rows, eval_rows = _load_or_cache_hf_dataset(cfg.dataset, Path(cfg.cache_dir))

    rng = random.Random(cfg.seed)
    rng.shuffle(train_rows)
    return (
        _to_prompt_items(train_rows, cfg.max_train_samples),
        _to_prompt_items(eval_rows, cfg.max_eval_samples),
    )


def format_prompt_text(
    item: PromptItem,
    adapter: Any,
    enable_thinking: bool = False,
) -> str:
    """Format a prompt for Sigma-3B or FLUNG-8B."""
    is_flung = getattr(adapter, "model_family", "sigma") == "flung"

    if item.task_type == "code":
        if item.extra.get("entry_point"):
            user_msg = (
                "Complete the following Python function. "
                "Provide the complete Python function inside ```python ... ```.\n\n"
                f"```python\n{item.question}\n```"
            )
        else:
            example_test = item.extra.get("example_test") or (
                item.ground_truth[0]
                if isinstance(item.ground_truth, list) and item.ground_truth
                else ""
            )
            if example_test:
                user_msg = (
                    "Write a Python function to solve the following problem. "
                    f"Your code should pass this test:\n{example_test}\n\n"
                    f"Problem: {item.question}\n"
                    "Provide clean Python code inside ```python ... ```."
                )
            else:
                user_msg = (
                    "Write a Python function to solve the following problem. "
                    "Provide clean Python code inside ```python ... ```.\n\n"
                    f"{item.question}"
                )
        if adapter.has_chat_template:
            if is_flung:
                text = adapter.tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return text.replace("<think>\n\n</think>\n\n", "")
            history = [
                {"role": "system", "content": ""},
                {"role": "user", "content": user_msg},
            ]
            try:
                return adapter.tokenizer.apply_chat_template(
                    history,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                return adapter.tokenizer.apply_chat_template(
                    history,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return f'"""{item.question}"""\n'

    user_msg = f"{item.question}\n{MATH_SUFFIX}"
    if adapter.has_chat_template:
        if is_flung:
            text = adapter.tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return text.replace("<think>\n\n</think>\n\n", "")
        history = [
            {"role": "system", "content": ""},
            {"role": "user", "content": user_msg},
        ]
        try:
            return adapter.tokenizer.apply_chat_template(
                history,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return adapter.tokenizer.apply_chat_template(
                history,
                tokenize=False,
                add_generation_prompt=True,
            )
    return f"Question: {user_msg}\nSolution:\n"


def encode_prompt_ids(
    item: PromptItem,
    adapter: SigmaAdapter,
    enable_thinking: bool = False,
    add_bos: bool = False,
) -> torch.Tensor:
    """Tokenize prompt cleanly with `add_special_tokens=False` and optional explicit BOS."""
    text = format_prompt_text(item, adapter, enable_thinking=enable_thinking)
    encoded = adapter.tokenizer(text, add_special_tokens=False).input_ids
    if isinstance(encoded, torch.Tensor):
        ids_list = encoded[0].tolist() if encoded.ndim > 1 else encoded.tolist()
    else:
        ids_list = list(encoded)
    bos_id = getattr(adapter.tokenizer, "bos_token_id", None)
    if add_bos and bos_id is not None and (not ids_list or ids_list[0] != int(bos_id)):
        ids_list = [int(bos_id)] + ids_list
    return torch.tensor(ids_list, dtype=torch.long)


def make_verifier_fn(
    item: PromptItem,
    format_reward: float = 0.05,
) -> Callable[[str, Any], Tuple[float, Optional[str], bool, bool]]:
    if item.task_type == "code":
        imports = "\n".join(item.extra.get("test_imports", []))
        entry_point = item.extra.get("entry_point")
        humaneval_prompt = item.extra.get("humaneval_prompt")
        return lambda text, gt: verify_code(
            text,
            test_cases=gt,
            prompt_prefix=imports,
            format_reward=format_reward,
            entry_point=entry_point,
            humaneval_prompt=humaneval_prompt,
        )
    return lambda text, gt: verify_math(text, gt, format_reward=format_reward)
