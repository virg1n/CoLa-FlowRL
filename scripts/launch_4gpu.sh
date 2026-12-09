#!/usr/bin/env bash
set -euo pipefail

# Launch 4 parallel ablations on 4x RTX 6000 Ada (48GB VRAM each, 100GB RAM, <10GB disk).
# Matches EBG server environment discovery (../dlm24/.venv, ../dlm24/models/...).
#
# Usage:
#   bash scripts/launch_4gpu.sh --smoke
#   bash scripts/launch_4gpu.sh --status
#   bash scripts/launch_4gpu.sh [--bg] [/path/to/Nemotron-Labs-Sigma-3B-instruct]
#   touch runs/STOP

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export RUNS_DIR="${RUNS_DIR:-$PWD/runs}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "${RUNS_DIR}/logs"

BG_MODE=""
ARG_MODEL=""
SMOKE_MODE=""

for arg in "$@"; do
  case "$arg" in
    --status|status|report)
      python3 scripts/compare_runs.py --runs_dir "${RUNS_DIR}"
      exit 0
      ;;
    --smoke)
      SMOKE_MODE=1
      ;;
    --bg)
      BG_MODE=1
      ;;
    *)
      ARG_MODEL="$arg"
      ;;
  esac
done

# 1. Discover working CUDA Python interpreter (preferring ../dlm24/.venv like EBG)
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

if [[ -z "$SELECTED_PY" ]]; then
  echo "[launch_4gpu] ERROR: No Python interpreter with CUDA + transformers + safetensors found." >&2
  exit 1
fi
echo "[launch_4gpu] python: ${SELECTED_PY}"

# 2. Discover MODEL_PATH
MODEL_PATH="${ARG_MODEL:-${MODEL_PATH:-}}"
if [[ -z "${MODEL_PATH}" ]]; then
  for mp in \
    "../dlm24/models/nvidia--Nemotron-Labs-Sigma-3B-instruct" \
    "../../dlm24/models/nvidia--Nemotron-Labs-Sigma-3B-instruct" \
    "nvidia/Nemotron-Labs-Sigma-3B-instruct"
  do
    if [[ -d "$mp" ]]; then
      MODEL_PATH="$mp"
      break
    fi
  done
  MODEL_PATH="${MODEL_PATH:-nvidia/Nemotron-Labs-Sigma-3B-instruct}"
fi
echo "[launch_4gpu] model:  ${MODEL_PATH}"

if [[ -n "${SMOKE_MODE}" ]]; then
  echo "[launch_4gpu] Running preflight smoke test..."
  "${SELECTED_PY}" -u scripts/smoke_test.py --model_path "${MODEL_PATH}"
  exit 0
fi

# Warn early if offline mode is active and math_train12k.jsonl is not found locally.
if [[ "${HF_HUB_OFFLINE}" == "1" ]]; then
  found_data=""
  for dd in "${DATA_DIR:-}" "data" "../EBG/data" "../../EBG/data"; do
    if [[ -n "$dd" && -f "$dd/math_train12k.jsonl" && -f "$dd/math500.jsonl" ]]; then
      found_data="$dd"
      break
    fi
  done
  if [[ -n "$found_data" ]]; then
    echo "[launch_4gpu] data:   ${found_data}"
  else
    echo "[launch_4gpu] WARN: HF_HUB_OFFLINE=1 and math_train12k.jsonl not found in data/ or ../EBG/data/." >&2
    echo "[launch_4gpu]       Set DATA_DIR=/path/to/EBG/data or run with HF_HUB_OFFLINE=0 on first run." >&2
  fi
fi

# 3. Single-instance lock
exec 9>"${RUNS_DIR}/cola_flowrl.lock"
flock -n 9 || { echo "[launch_4gpu] Active run already holds ${RUNS_DIR}/cola_flowrl.lock"; exit 1; }
rm -f "${RUNS_DIR}/STOP"

CONFIGS=(
  "configs/exp0_seq_nft_kl.yaml"
  "configs/exp1_block_nft_kl.yaml"
  "configs/exp2_block_awr_kl.yaml"
  "configs/exp3_block_nft_nokl.yaml"
)

PIDS=()
cleanup() {
  echo "Stopping launched experiments..."
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
}

if [[ -z "${BG_MODE}" ]]; then
  trap cleanup INT TERM
fi

for gpu_id in 0 1 2 3; do
  cfg="${CONFIGS[$gpu_id]}"
  exp_name="$(basename "${cfg}" .yaml)"
  log_file="${RUNS_DIR}/logs/${exp_name}_gpu${gpu_id}.log"

  echo "[GPU ${gpu_id}] Starting ${exp_name} -> ${log_file}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" nohup "${SELECTED_PY}" -u scripts/train.py \
    --config "${cfg}" \
    --model_path "${MODEL_PATH}" \
    > "${log_file}" 2>&1 &

  pid=$!
  PIDS+=("${pid}")
  echo "${pid}" > "${RUNS_DIR}/logs/${exp_name}.pid"

  # Stagger startup by 15s to avoid simultaneous CPU RAM spikes across 4 processes (100GB RAM limit).
  if [[ "${gpu_id}" -lt 3 ]]; then
    sleep 15
  fi
done

echo "All 4 experiments launched: PIDs=${PIDS[*]}"
echo "Monitor progress with: bash scripts/launch_4gpu.sh --status"
echo "Graceful stop:         touch runs/STOP"

if [[ -n "${BG_MODE}" ]]; then
  exit 0
fi

wait
