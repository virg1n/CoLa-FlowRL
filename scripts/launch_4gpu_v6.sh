#!/usr/bin/env bash
set -euo pipefail

# Launch the v6 10-hour 4-GPU unified ICML suite (MATH L4-L5):
#   GPU 0: Seq Dual-Space DPO+RFT + Stream-Gated LoRA + AdaKL + EMA (Sigma-3B-instruct)
#   GPU 1: Shared-Prefix Block Dual-Space DPO+RFT + Stream-Gated LoRA + AdaKL + EMA (Sigma-3B-instruct)
#   GPU 2: Seq Token-CE DPO+RFT + Stream-Gated LoRA + AdaKL + EMA (Sigma-3B-instruct)
#   GPU 3: Seq Dual-Space DPO+RFT + Stream-Gated LoRA + AdaKL + EMA (Sigma-distill-3B-nfe8)
#
# Usage:
#   bash scripts/launch_4gpu_v6.sh --smoke
#   bash scripts/launch_4gpu_v6.sh --status
#   bash scripts/launch_4gpu_v6.sh [--bg] [--resume] [/path/to/Nemotron-Labs-Sigma-3B-instruct] [/path/to/Sigma-distill-3B-nfe8]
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
ARG_DISTILL=""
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
      if [[ -z "${ARG_MODEL}" ]]; then
        ARG_MODEL="$arg"
      else
        ARG_DISTILL="$arg"
      fi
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
  echo "[launch_4gpu_v6] ERROR: No Python interpreter with CUDA + transformers + safetensors found." >&2
  exit 1
fi
echo "[launch_4gpu_v6] python: ${SELECTED_PY}"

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

DISTILL_MODEL_PATH="${ARG_DISTILL:-${DISTILL_MODEL_PATH:-}}"
if [[ -z "${DISTILL_MODEL_PATH}" ]]; then
  for dp in \
    "../dlm24/models/nvidia--Nemotron-Labs-Sigma-distill-3B-nfe8" \
    "../../dlm24/models/nvidia--Nemotron-Labs-Sigma-distill-3B-nfe8" \
    "nvidia/Nemotron-Labs-Sigma-distill-3B-nfe8"
  do
    if [[ -d "$dp" ]]; then
      DISTILL_MODEL_PATH="$dp"
      break
    fi
  done
  DISTILL_MODEL_PATH="${DISTILL_MODEL_PATH:-nvidia/Nemotron-Labs-Sigma-distill-3B-nfe8}"
fi

echo "[launch_4gpu_v6] model (GPUs 0-2): ${MODEL_PATH}"
echo "[launch_4gpu_v6] model (GPU 3):    ${DISTILL_MODEL_PATH}"

if [[ -n "${SMOKE_MODE}" ]]; then
  "${SELECTED_PY}" -u scripts/smoke_test.py --model_path "${MODEL_PATH}"
  exit 0
fi

exec 9>"${RUNS_DIR}/cola_flowrl_v6.lock"
flock -n 9 || { echo "[launch_4gpu_v6] Active v6 run already holds ${RUNS_DIR}/cola_flowrl_v6.lock"; exit 1; }
rm -f "${RUNS_DIR}/STOP"

CONFIGS=(
  "configs/v6_exp0_seq_dual_dpo_adakl_ema.yaml"
  "configs/v6_exp1_block_dual_dpo_adakl_ema.yaml"
  "configs/v6_exp2_seq_ce_dpo_adakl_ema.yaml"
  "configs/v6_exp3_nfe8_dual_dpo_adakl_ema.yaml"
)

PIDS=()
cleanup() {
  echo "Stopping launched v6 experiments..."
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

  gpu_model="${MODEL_PATH}"
  if [[ "${gpu_id}" -eq 3 ]]; then
    gpu_model="${DISTILL_MODEL_PATH}"
  fi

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

  echo "[GPU ${gpu_id}] Starting ${exp_name} (${gpu_model}) -> ${log_file}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" nohup "${SELECTED_PY}" -u scripts/train.py \
    --config "${cfg}" \
    --model_path "${gpu_model}" \
    ${extra_args[@]+"${extra_args[@]}"} \
    > "${log_file}" 2>&1 &

  pid=$!
  PIDS+=("${pid}")
  echo "${pid}" > "${RUNS_DIR}/logs/${exp_name}.pid"

  if [[ "${gpu_id}" -lt 3 ]]; then
    sleep 15
  fi
done

echo "All 4 v6 experiments launched: PIDs=${PIDS[*]}"
echo "Monitor progress with: bash scripts/launch_4gpu_v6.sh --status"
echo "Graceful stop:         touch runs/STOP"

if [[ -n "${BG_MODE}" ]]; then
  exit 0
fi

wait
