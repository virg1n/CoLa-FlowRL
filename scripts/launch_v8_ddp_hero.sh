#!/usr/bin/env bash
set -euo pipefail

# Sequential 2-Stage 4-GPU DDP Hero RL Suite:
#   Stage 1 (~10h): nvidia/Nemotron-Labs-Sigma-3B-instruct (AWR + Multi-Temp + Top-p + DAPO + 2048 tok)
#                   -> 4-GPU DDP Evals (MATH-500, AMC23, AIME24, AIME25)
#                   -> Delete Instruct HF weights from cache to free disk space
#   Stage 2 (~10h): nvidia/Nemotron-Labs-Sigma-3B Base (Dual-Space DPO+RFT + Multi-Temp + Top-p + DAPO + 2048 tok)
#                   -> 4-GPU DDP Evals (MATH-500, AMC23, AIME24, AIME25)
#
# Usage:
#   bash scripts/launch_v8_ddp_hero.sh --status
#   bash scripts/launch_v8_ddp_hero.sh --bg
#   bash scripts/launch_v8_ddp_hero.sh --bg --hours 10
#   bash scripts/launch_v8_ddp_hero.sh --stage1-only --bg
#   bash scripts/launch_v8_ddp_hero.sh --stage2-only --bg
#   bash scripts/launch_v8_ddp_hero.sh --smoke
#   touch runs/STOP

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export RUNS_DIR="${RUNS_DIR:-$PWD/runs}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
mkdir -p "${RUNS_DIR}/logs" "${RUNS_DIR}/v8_eval"

BG_MODE=""
SMOKE_MODE=""
STAGE_HOURS="10.0"
RUN_STAGE1=1
RUN_STAGE2=1
KEEP_INSTRUCT=0
FORWARD_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --status|status|report)
      python3 scripts/compare_runs.py --runs_dir "${RUNS_DIR}"
      echo ""
      echo "=== v8 Benchmark Evals (runs/v8_eval) ==="
      python3 - "${RUNS_DIR}/v8_eval" <<'PYEOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
if not root.exists():
    print("No v8_eval directory yet.")
    sys.exit(0)
found = False
for d in sorted(root.iterdir()):
    f = d / "eval_metrics.jsonl"
    if d.is_dir() and f.exists():
        lines = [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue
        found = True
        m = json.loads(lines[-1])
        extra = ""
        if "avg_at_k" in m:
            extra = f" | avg@K={m['avg_at_k']:.4f} | maj@K={m['maj_at_k']:.4f} | pass@K={m['pass_at_k']:.4f}"
        print(
            f"{d.name:<28} | step={m.get('step', 0):>3} | n={m.get('num_samples', 0):>3} | "
            f"pass@1={m.get('pass_at_1', 0.0):.4f} | fmt={m.get('format_rate', 0.0):.3f} | "
            f"tok={m.get('avg_gen_tokens', 0.0):>6.1f} | nfe={m.get('avg_nfe', 0.0):>6.1f}{extra}"
        )
if not found:
    print("No completed v8_eval metrics yet.")
PYEOF
      exit 0
      ;;
    --bg)
      BG_MODE=1
      shift
      ;;
    --hours)
      STAGE_HOURS="$2"
      FORWARD_ARGS+=("--hours" "$2")
      shift 2
      ;;
    --stage1-only)
      RUN_STAGE2=0
      FORWARD_ARGS+=("--stage1-only")
      shift
      ;;
    --stage2-only)
      RUN_STAGE1=0
      FORWARD_ARGS+=("--stage2-only")
      shift
      ;;
    --keep-instruct)
      KEEP_INSTRUCT=1
      FORWARD_ARGS+=("--keep-instruct")
      shift
      ;;
    --smoke)
      SMOKE_MODE=1
      shift
      ;;
    *)
      echo "[launch_v8_ddp_hero] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -n "${BG_MODE}" ]]; then
  LOG_FILE="${RUNS_DIR}/logs/v8_ddp_hero.log"
  nohup bash "${SCRIPT_DIR}/launch_v8_ddp_hero.sh" "${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}" > "${LOG_FILE}" 2>&1 < /dev/null &
  BG_PID=$!
  echo "[launch_v8_ddp_hero] Launched in background: PID=${BG_PID}"
  echo "[launch_v8_ddp_hero] Live log:   tail -f ${LOG_FILE}"
  echo "[launch_v8_ddp_hero] Status:     bash scripts/launch_v8_ddp_hero.sh --status"
  echo "[launch_v8_ddp_hero] Grace stop: touch ${RUNS_DIR}/STOP"
  exit 0
fi

if [[ -n "${PYTHON:-}" ]]; then
  candidates=("$PYTHON")
else
  candidates=(
    "../dlm24/.venv/bin/python"
    "../../dlm24/.venv/bin/python"
    ".venv/bin/python"
    "python3"
    "python"
  )
  if [[ -n "${VIRTUAL_ENV:-}" ]]; then candidates+=("$VIRTUAL_ENV/bin/python"); fi
  if [[ -n "${CONDA_PREFIX:-}" ]]; then candidates+=("$CONDA_PREFIX/bin/python"); fi
  if command -v conda >/dev/null 2>&1; then
    conda_base=$(conda info --base 2>/dev/null || true)
    if [[ -n "$conda_base" ]]; then candidates+=("$conda_base"/envs/*/bin/python); fi
  fi
fi

SELECTED_PY=""
declare -A checked=()
for candidate in "${candidates[@]}"; do
  py=$(command -v -- "$candidate" 2>/dev/null || true)
  if [[ -z "$py" || ! -x "$py" || -n "${checked[$py]:-}" ]]; then continue; fi
  checked[$py]=1
  if "$py" -c 'import sys, torch, transformers, safetensors
assert torch.cuda.is_available(), "CUDA unavailable"' 2>/dev/null; then
    SELECTED_PY="$py"
    break
  fi
done

if [[ -z "${SELECTED_PY}" ]]; then
  echo "[launch_v8_ddp_hero] ERROR: No Python interpreter with CUDA + transformers + safetensors found." >&2
  exit 1
fi
echo "[launch_v8_ddp_hero] python: ${SELECTED_PY}"
echo "[launch_v8_ddp_hero] HF_HOME: ${HF_HOME}"

download_hf_model() {
  local repo_id="$1"
  echo "[v8] Ensuring HF model cached: ${repo_id}"
  HF_HUB_OFFLINE=0 "${SELECTED_PY}" - "${repo_id}" <<'PYEOF'
import sys
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer
repo = sys.argv[1]
AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
AutoConfig.from_pretrained(repo, trust_remote_code=True)
try:
    AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16)
except TypeError:
    AutoModel.from_pretrained(repo, trust_remote_code=True, torch_dtype=torch.bfloat16)
print(f"[v8] Cached model OK: {repo}")
PYEOF
}

delete_hf_model_cache() {
  local cache_key="$1"
  local roots=("${HF_HOME}/hub" "${HOME}/.cache/huggingface/hub")
  for hub_dir in "${roots[@]}"; do
    local target="${hub_dir}/models--${cache_key}"
    if [[ -e "${target}" ]]; then
      echo "[v8] Removing cached HF weights: ${target}"
      rm -rf "${target}"
    fi
  done
  df -h "${REPO_ROOT}" | tail -n 1 || true
}

run_ddp_eval() {
  local port="$1"
  local cfg="$2"
  local model_repo="$3"
  local ckpt="$4"
  local dataset="$5"
  local num_samples="$6"
  local num_rollouts="$7"
  local out_name="$8"
  local extra_override="${9:-}"

  local out_dir="${RUNS_DIR}/v8_eval/${out_name}"
  if [[ -f "${out_dir}/eval_metrics.jsonl" ]]; then
    echo "[v8-eval] Skipping ${out_name} (already exists at ${out_dir}/eval_metrics.jsonl)"
    return 0
  fi
  if [[ "${dataset}" == "amc23" || "${dataset}" == "aime24" || "${dataset}" == "aime25" ]]; then
    if [[ ! -f "data/${dataset}/eval.jsonl" ]]; then
      echo "[v8-eval] WARN: Skipping ${out_name} (data/${dataset}/eval.jsonl not cached)"
      return 0
    fi
  fi

  local cmd=(
    "${SELECTED_PY}" -m torch.distributed.run
    --standalone --nproc_per_node=4 --master_port "${port}"
    scripts/eval_checkpoint.py
    --config "${cfg}"
    --model_path "${model_repo}"
    --dataset "${dataset}"
    --num_samples "${num_samples}"
    --num_rollouts "${num_rollouts}"
    --output_dir "${out_dir}"
  )
  if [[ -n "${ckpt}" ]]; then
    cmd+=(--checkpoint "${ckpt}")
  fi
  if [[ -n "${extra_override}" ]]; then
    cmd+=(--override "${extra_override}")
  fi

  echo "[v8-eval] Running 4-GPU DDP eval -> ${out_name} (dataset=${dataset}, n=${num_samples}, K=${num_rollouts})"
  HF_HUB_OFFLINE=1 "${cmd[@]}"
}

run_eval_suite() {
  local port="$1"
  local prefix="$2"
  local cfg="$3"
  local model_repo="$4"
  local ckpt="$5"
  local run_ddim32="$6"

  run_ddp_eval "${port}" "${cfg}" "${model_repo}" "${ckpt}" "math_dapo_mix" 500 1 "${prefix}_math500_ddim16"
  if [[ "${run_ddim32}" -eq 1 ]]; then
    run_ddp_eval "${port}" "${cfg}" "${model_repo}" "${ckpt}" "math_dapo_mix" 500 1 "${prefix}_math500_ddim32" "rollout.steps=32"
  fi
  run_ddp_eval "${port}" "${cfg}" "${model_repo}" "${ckpt}" "amc23" 40 8 "${prefix}_amc23_k8"
  run_ddp_eval "${port}" "${cfg}" "${model_repo}" "${ckpt}" "aime24" 30 8 "${prefix}_aime24_k8"
  run_ddp_eval "${port}" "${cfg}" "${model_repo}" "${ckpt}" "aime25" 30 8 "${prefix}_aime25_k8"
}

exec 9>"${RUNS_DIR}/cola_flowrl_v8.lock"
flock -n 9 || { echo "[launch_v8_ddp_hero] Active v8 run already holds ${RUNS_DIR}/cola_flowrl_v8.lock"; exit 1; }
rm -f "${RUNS_DIR}/STOP"

echo "[v8] Prefetching v8 datasets (math_dapo_mix, amc23, aime24, aime25)..."
HF_HUB_OFFLINE=0 "${SELECTED_PY}" -u scripts/prefetch_v8_data.py \
  --datasets math_dapo_mix amc23 aime24 aime25 --cache_dir data

if [[ -n "${SMOKE_MODE}" ]]; then
  INSTRUCT_REPO="nvidia/Nemotron-Labs-Sigma-3B-instruct"
  download_hf_model "${INSTRUCT_REPO}"
  echo "[v8-smoke] Running 4-GPU DDP 2-step smoke check..."
  HF_HUB_OFFLINE=1 "${SELECTED_PY}" -m torch.distributed.run \
    --standalone --nproc_per_node=4 --master_port 29809 \
    scripts/train.py \
    --config configs/v8_hero_instruct.yaml \
    --model_path "${INSTRUCT_REPO}" \
    --output_dir "${RUNS_DIR}/v8_smoke" \
    --override train.total_steps=2 \
    --override rollout.max_new_tokens=128 \
    --override eval.full_eval_num_samples=8 \
    --override eval.eval_batch_size=2 \
    --override storage.save_every_steps=0
  rm -rf "${RUNS_DIR}/v8_smoke"
  echo "[v8-smoke] PASSED!"
  exit 0
fi

# ------------------------------------------------------------------ Stage 1: Instruct (4-GPU DDP)
if [[ "${RUN_STAGE1}" -eq 1 ]]; then
  INSTRUCT_REPO="nvidia/Nemotron-Labs-Sigma-3B-instruct"
  echo "================================================================="
  echo "[Stage 1] ${INSTRUCT_REPO} | ${STAGE_HOURS}h on 4 GPUs (DDP)"
  echo "================================================================="
  download_hf_model "${INSTRUCT_REPO}"

  run_eval_suite 29801 "instruct_base" "configs/v8_hero_instruct.yaml" "${INSTRUCT_REPO}" "" 0

  if [[ ! -f "${RUNS_DIR}/STOP" ]]; then
    if [[ -f "${RUNS_DIR}/v8_hero_instruct/final_adapter.pt" ]]; then
      echo "[Stage 1] final_adapter.pt already exists; skipping training."
    else
      RESUME_ARGS=()
      LATEST_CKPT=$(ls -1 "${RUNS_DIR}/v8_hero_instruct"/ckpt_step_*.pt 2>/dev/null | sort | tail -n 1 || true)
      if [[ -n "${LATEST_CKPT}" ]]; then
        echo "[Stage 1] Resuming from ${LATEST_CKPT}"
        RESUME_ARGS=(--resume "${LATEST_CKPT}")
      fi

      HF_HUB_OFFLINE=1 "${SELECTED_PY}" -m torch.distributed.run \
        --standalone --nproc_per_node=4 --master_port 29801 \
        scripts/train.py \
        --config configs/v8_hero_instruct.yaml \
        --model_path "${INSTRUCT_REPO}" \
        --override "train.max_wall_time_hours=${STAGE_HOURS}" \
        "${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"}"
    fi

    BEST_CKPT="${RUNS_DIR}/v8_hero_instruct/best_adapter.pt"
    if [[ ! -f "${BEST_CKPT}" ]]; then
      BEST_CKPT="${RUNS_DIR}/v8_hero_instruct/final_adapter.pt"
    fi
    if [[ -f "${BEST_CKPT}" && ! -f "${RUNS_DIR}/STOP" ]]; then
      run_eval_suite 29801 "instruct_v8" "configs/v8_hero_instruct.yaml" "${INSTRUCT_REPO}" "${BEST_CKPT}" 1
    fi
  fi
fi

# Check graceful STOP before cleanup or Stage 2
if [[ -f "${RUNS_DIR}/STOP" ]]; then
  echo "[launch_v8_ddp_hero] STOP file detected after Stage 1; exiting cleanly."
  bash scripts/launch_v8_ddp_hero.sh --status
  exit 0
fi

# ------------------------------------------------------------------ Inter-stage cleanup
if [[ "${RUN_STAGE1}" -eq 1 && "${RUN_STAGE2}" -eq 1 && "${KEEP_INSTRUCT}" -eq 0 ]]; then
  delete_hf_model_cache "nvidia--Nemotron-Labs-Sigma-3B-instruct"
fi

# ------------------------------------------------------------------ Stage 2: Base (4-GPU DDP)
if [[ "${RUN_STAGE2}" -eq 1 ]]; then
  BASE_REPO="nvidia/Nemotron-Labs-Sigma-3B"
  echo "================================================================="
  echo "[Stage 2] ${BASE_REPO} | ${STAGE_HOURS}h on 4 GPUs (DDP)"
  echo "================================================================="
  download_hf_model "${BASE_REPO}"

  run_eval_suite 29802 "base_frozen" "configs/v8_hero_base.yaml" "${BASE_REPO}" "" 0

  if [[ ! -f "${RUNS_DIR}/STOP" ]]; then
    if [[ -f "${RUNS_DIR}/v8_hero_base/final_adapter.pt" ]]; then
      echo "[Stage 2] final_adapter.pt already exists; skipping training."
    else
      RESUME_ARGS=()
      LATEST_CKPT=$(ls -1 "${RUNS_DIR}/v8_hero_base"/ckpt_step_*.pt 2>/dev/null | sort | tail -n 1 || true)
      if [[ -n "${LATEST_CKPT}" ]]; then
        echo "[Stage 2] Resuming from ${LATEST_CKPT}"
        RESUME_ARGS=(--resume "${LATEST_CKPT}")
      fi

      HF_HUB_OFFLINE=1 "${SELECTED_PY}" -m torch.distributed.run \
        --standalone --nproc_per_node=4 --master_port 29802 \
        scripts/train.py \
        --config configs/v8_hero_base.yaml \
        --model_path "${BASE_REPO}" \
        --override "train.max_wall_time_hours=${STAGE_HOURS}" \
        "${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"}"
    fi

    BEST_CKPT="${RUNS_DIR}/v8_hero_base/best_adapter.pt"
    if [[ ! -f "${BEST_CKPT}" ]]; then
      BEST_CKPT="${RUNS_DIR}/v8_hero_base/final_adapter.pt"
    fi
    if [[ -f "${BEST_CKPT}" && ! -f "${RUNS_DIR}/STOP" ]]; then
      run_eval_suite 29802 "base_v8" "configs/v8_hero_base.yaml" "${BASE_REPO}" "${BEST_CKPT}" 1
    fi
  fi
fi

echo "================================================================="
echo "[launch_v8_ddp_hero] All stages complete!"
echo "================================================================="
bash scripts/launch_v8_ddp_hero.sh --status
