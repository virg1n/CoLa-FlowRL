#!/usr/bin/env python3
"""Compare parallel RL runs by Full@128, Fast@32, active steps, active KL drift, tokens, and disk."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 ** 2)


def summarize_runs(runs_dir: Path) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    if not runs_dir.exists():
        return summaries

    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir() or run_dir.name == "logs":
            continue
        train_rows = _read_jsonl(run_dir / "train_metrics.jsonl")
        eval_rows = _read_jsonl(run_dir / "eval_metrics.jsonl")
        if not train_rows and not eval_rows:
            continue

        last_train = train_rows[-1] if train_rows else {}
        last_eval = eval_rows[-1] if eval_rows else {}
        full_rows = [r for r in eval_rows if r.get("mode") == "full"]
        fast_rows = [r for r in eval_rows if r.get("mode") == "fast"]

        full0 = next((r for r in full_rows if r.get("step") == 0), {})
        fast0 = next((r for r in fast_rows if r.get("step") == 0), {})
        last_full = full_rows[-1] if full_rows else {}
        best_full = max(full_rows, key=lambda r: r.get("pass_at_1", -1.0)) if full_rows else {}
        last_fast = fast_rows[-1] if fast_rows else {}

        active_rows = [r for r in train_rows if r.get("num_train_blocks", 0) > 0]
        recent_active = active_rows[-10:]
        act_kl = (
            sum(float(r.get("loss_cat_kl", 0.0)) for r in recent_active) / len(recent_active)
            if recent_active
            else 0.0
        )
        act_steps = last_train.get("active_steps")
        if act_steps is None:
            act_steps = len(active_rows)

        summaries.append(
            {
                "run": run_dir.name,
                "step": last_train.get("step", last_eval.get("step", 0)),
                "act_steps": act_steps,
                "hours": last_train.get("wall_time_hours", last_eval.get("wall_time_hours", 0.0)),
                "full0": full0.get("pass_at_1"),
                "last_full": last_full.get("pass_at_1"),
                "best_full": best_full.get("pass_at_1"),
                "d_full0": last_full.get("delta_vs_step0"),
                "fast0": fast0.get("pass_at_1"),
                "last_fast": last_fast.get("pass_at_1"),
                "act_kl": act_kl,
                "cum_toks": last_train.get("cum_rollout_tokens", 0),
                "cum_nfe": last_train.get("cum_rollout_nfe", 0),
                "disk_mb": _dir_size_mb(run_dir),
            }
        )
    return summaries


def format_table(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return "No experiment runs found."

    header = (
        f"{'Run':<24} | {'Step':>5} | {'ActSt':>5} | {'Hrs':>5} | "
        f"{'Full0':>6} | {'Full@1':>6} | {'BestF':>6} | {'dFull0':>7} | {'Fast@1':>6} | "
        f"{'ActKL':>7} | {'Tokens':>9} | {'DiskMB':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]

    def _fmt(val: Optional[float], spec: str = ".4f") -> str:
        return f"{val:{spec}}" if val is not None else "   n/a"

    total_disk = 0.0
    for r in rows:
        total_disk += r["disk_mb"]
        lines.append(
            f"{r['run']:<24} | {r['step']:>5} | {r['act_steps']:>5} | {r['hours']:>5.2f} | "
            f"{_fmt(r['full0']):>6} | {_fmt(r['last_full']):>6} | {_fmt(r['best_full']):>6} | "
            f"{_fmt(r.get('d_full0'), '+.4f'):>7} | {_fmt(r['last_fast']):>6} | "
            f"{_fmt(r['act_kl']):>7} | {r['cum_toks']:>9,} | {r['disk_mb']:>7.1f}"
        )
    lines.append(sep)
    lines.append(f"Total disk used by runs: {total_disk:.1f} MB ({total_disk / 1024:.2f} GB)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare CDLM RL experiment runs")
    parser.add_argument("--runs_dir", type=str, default="runs", help="Root runs directory")
    args = parser.parse_args()

    rows = summarize_runs(Path(args.runs_dir))
    print(format_table(rows))


if __name__ == "__main__":
    main()
