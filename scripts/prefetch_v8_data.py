#!/usr/bin/env python3
"""Prefetch and cache v8 math training/evaluation datasets cleanly on disk."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cdlm_rl.config import DataConfig
from cdlm_rl.data import load_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Prefetch v8 math datasets into JSONL cache")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["math_dapo_mix", "amc23", "aime24", "aime25"],
        help="Dataset names to load and cache",
    )
    parser.add_argument("--cache_dir", type=str, default="data")
    args = parser.parse_args()

    for name in args.datasets:
        cfg = DataConfig(dataset=name, cache_dir=args.cache_dir, seed=42)
        try:
            tr, ev = load_datasets(cfg)
            print(f"[prefetch] {name}: train={len(tr)}, eval={len(ev)}")
        except Exception as exc:
            print(f"[prefetch] WARN: failed to cache '{name}': {exc}")

    cache_path = Path(args.cache_dir)
    if cache_path.exists():
        total_mb = sum(p.stat().st_size for p in cache_path.rglob("*") if p.is_file()) / (1024 ** 2)
        print(f"[prefetch] Total data cache size: {total_mb:.2f} MB")


if __name__ == "__main__":
    main()
