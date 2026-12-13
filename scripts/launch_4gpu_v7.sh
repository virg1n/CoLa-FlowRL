#!/usr/bin/env bash
set -euo pipefail

# Launch the v7 10-hour 4-GPU CDLM-Native Adaptive Block Compute suite (MATH L4-L5):
#   GPU 0: AdaStep-RL (prefix KV-routed per-block S_b in {8, 16, 32}) + AWR + AdaKL + EMA
#   GPU 1: Draft-Verify-Escalate-RL (draft S=8 -> RL gate -> accept or re-denoise S=32) + AWR
#   GPU 2: Uniform DDIM-8 + AWR + AdaKL + EMA (fast uniform Pareto baseline)
#   GPU 3: Uniform DDIM-32 + AWR + AdaKL + EMA (deep uniform Pareto baseline)
#
# Usage:
#   bash scripts/launch_4gpu_v7.sh --smoke
#   bash scripts/launch_4gpu_v7.sh --status
#   bash scripts/launch_4gpu_v7.sh [--bg] [--resume] [/path/to/Nemotron-Labs-Sigma-3B-instruct]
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
RESUME_MODE=""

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
    --resume)
      RESUME_MODE=1
      ;;
    *)
      ARG_MODEL="$arg"
      ;;
  esac
done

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
  echo "[launch_4gpu_v7] ERROR: No Python interpreter with CUDA + transformers + safetensors found." >&2
  exit 1
fi
echo "[launch_4gpu_v7] python: ${SELECTED_PY}"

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
echo "[launch_4gpu_v7] model:  ${MODEL_PATH}"

if [[ -n "${SMOKE_MODE}" ]]; then
  "${SELECTED_PY}" -u scripts/smoke_test.py --model_path "${MODEL_PATH}"
  exit 0
fi

exec 9>"${RUNS_DIR}/cola_flowrl_v7.lock"
flock -n 9 || { echo "[launch_4gpu_v7] Active v7 run already holds ${RUNS_DIR}/cola_flowrl_v7.lock"; exit 1; }
rm -f "${RUNS_DIR}/STOP"

CONFIGS=(
  "configs/v7_exp0_adastep_rl.yaml"
  "configs/v7_exp1_draft_escalate_rl.yaml"
  "configs/v7_exp2_uniform_ddim8_awr.yaml"
  "configs/v7_exp3_uniform_ddim32_awr.yaml"
)

PIDS=()
cleanup() {
  echo "Stopping launched v7 experiments..."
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

  extra_args=()
  if [[ -n "${RESUME_MODE}" ]]; then
    run_dir="${RUNS_DIR}/${exp_name}"
    ckpt="$(ls -1 "${run_dir}"/ckpt_step_*.pt 2>/dev/null | sort | tail -n 1 || true)"
    if [[ -z "${ckpt}" && -f "${run_dir}/best_adapter.pt" ]]; then
      ckpt="${run_dir}/best_adapter.pt"
    fi
    if [[ -n "${ckpt}" ]]; then
      echo "[GPU ${gpu_id}] Resuming ${exp_name} from ${ckpt}"
      extra_args+=(--resume "${ckpt}")
    else
      echo "[GPU ${gpu_id}] No checkpoint found for ${exp_name}; starting from scratch"
    fi
  fi

  echo "[GPU ${gpu_id}] Starting ${exp_name} -> ${log_file}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" nohup "${SELECTED_PY}" -u scripts/train.py \
    --config "${cfg}" \
    --model_path "${MODEL_PATH}" \
    ${extra_args[@]+"${extra_args[@]}"} \
    > "${log_file}" 2>&1 &

  pid=$!
  PIDS+=("${pid}")
  echo "${pid}" > "${RUNS_DIR}/logs/${exp_name}.pid"

  if [[ "${gpu_id}" -lt 3 ]]; then
    sleep 15
  fi
done

echo "All 4 v7 experiments launched: PIDs=${PIDS[*]}"
echo "Monitor progress with: bash scripts/launch_4gpu_v7.sh --status"
echo "Graceful stop:         touch runs/STOP"

if [[ -n "${BG_MODE}" ]]; then
  exit 0
fi

wait
