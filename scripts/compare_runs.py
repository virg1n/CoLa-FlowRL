#!/usr/bin/env python3
"""Compare parallel RL runs by Pass@1, wall-clock hours, cumulative rollout tokens, KL drift, and disk."""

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
        best_eval = max(eval_rows, key=lambda r: r.get("pass_at_1", -1.0)) if eval_rows else {}
        step0_eval = next((r for r in eval_rows if r.get("step") == 0), {})

        summaries.append(
            {
                "run": run_dir.name,
                "step": last_train.get("step", last_eval.get("step", 0)),
                "hours": last_train.get("wall_time_hours", last_eval.get("wall_time_hours", 0.0)),
                "pass0": step0_eval.get("pass_at_1"),
                "last_pass": last_eval.get("pass_at_1"),
                "best_pass": best_eval.get("pass_at_1"),
                "best_step": best_eval.get("step"),
                "delta0": last_eval.get("delta_vs_step0"),
                "rollout_pass": last_train.get("rollout_pass_rate"),
                "cat_kl": last_train.get("loss_cat_kl"),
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
        f"{'Run':<24} | {'Step':>5} | {'Hrs':>5} | {'Step0':>6} | {'Last@1':>6} | "
        f"{'Best@1':>6} | {'dStep0':>7} | {'CatKL':>7} | {'Tokens':>9} | {'NFE':>8} | {'DiskMB':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]

    def _fmt(val: Optional[float], spec: str = ".4f") -> str:
        return f"{val:{spec}}" if val is not None else "   n/a"

    total_disk = 0.0
    for r in rows:
        total_disk += r["disk_mb"]
        lines.append(
            f"{r['run']:<24} | {r['step']:>5} | {r['hours']:>5.2f} | "
            f"{_fmt(r['pass0']):>6} | {_fmt(r['last_pass']):>6} | "
            f"{_fmt(r['best_pass']):>6} | {_fmt(r.get('delta0'), '+.4f'):>7} | {_fmt(r['cat_kl']):>7} | "
            f"{r['cum_toks']:>9,} | {r['cum_nfe']:>8,} | {r['disk_mb']:>7.1f}"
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
