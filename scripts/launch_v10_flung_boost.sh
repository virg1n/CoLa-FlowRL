#!/usr/bin/env bash
set -euo pipefail

# Single-Command Sequential Queue for v10 FLUNG 8B Boost (4-GPU DDP):
#   Stage 1 (4-GPU DDP, 6.0h): v10_flung_traj_ce_awr   (On-Trajectory Variational CE-AWR + Real Hint + AdaKL=0.035 + EMA) + Evals
#   Stage 2 (4-GPU DDP, 6.0h): v10_flung_active_ce_dpo (Active-Window Variational CE-DPO+RFT + 75% Self-Cond + AdaKL=0.035 + EMA) + Evals
#
# Usage:
#   bash scripts/launch_v10_flung_boost.sh --bg
#   bash scripts/launch_v10_flung_boost.sh --status
#   bash scripts/launch_v10_flung_boost.sh --smoke
#   bash scripts/launch_v10_flung_boost.sh --hours 6 --bg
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
mkdir -p "${RUNS_DIR}/logs" "${RUNS_DIR}/v9_flung_eval"

BG_MODE=""
SMOKE_MODE=""
STAGE_HOURS="6.0"
FORWARD_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --status|status|report)
      python3 scripts/compare_runs.py --runs_dir "${RUNS_DIR}"
      echo ""
      echo "=== FLUNG-8B Benchmark Evals (runs/v9_flung_eval) ==="
      python3 - "${RUNS_DIR}/v9_flung_eval" <<'PYEOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
if not root.exists():
    print("No v9_flung_eval directory yet.")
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
    print("No completed FLUNG eval metrics yet.")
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
    --smoke)
      SMOKE_MODE=1
      shift
      ;;
    *)
      echo "[launch_v10_flung_boost] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -n "${BG_MODE}" ]]; then
  LOG_FILE="${RUNS_DIR}/logs/v10_flung_boost.log"
  nohup bash "${SCRIPT_DIR}/launch_v10_flung_boost.sh" "${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}" > "${LOG_FILE}" 2>&1 < /dev/null &
  BG_PID=$!
  echo "[launch_v10_flung_boost] Launched in background: PID=${BG_PID}"
  echo "[launch_v10_flung_boost] Live log:   tail -f ${LOG_FILE}"
  echo "[launch_v10_flung_boost] Status:     bash scripts/launch_v10_flung_boost.sh --status"
  echo "[launch_v10_flung_boost] Grace stop: touch ${RUNS_DIR}/STOP"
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
  echo "[launch_v10_flung_boost] ERROR: No Python interpreter with CUDA + transformers + safetensors found." >&2
  exit 1
fi
echo "[launch_v10_flung_boost] python: ${SELECTED_PY}"
echo "[launch_v10_flung_boost] HF_HOME: ${HF_HOME}"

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

  local out_dir="${RUNS_DIR}/v9_flung_eval/${out_name}"
  if [[ -f "${out_dir}/eval_metrics.jsonl" ]]; then
    echo "[v10-eval] Skipping ${out_name} (already exists at ${out_dir}/eval_metrics.jsonl)"
    return 0
  fi
  if [[ "${dataset}" == "amc23" && ! -f "data/${dataset}/eval.jsonl" ]]; then
    echo "[v10-eval] WARN: Skipping ${out_name} (data/${dataset}/eval.jsonl not cached)"
    return 0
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

  echo "[v10-eval] Running 4-GPU DDP eval -> ${out_name} (dataset=${dataset}, n=${num_samples}, K=${num_rollouts})"
  HF_HUB_OFFLINE=1 "${cmd[@]}"
}

run_flung_eval_suite() {
  local port="$1"
  local prefix="$2"
  local cfg="$3"
  local model_repo="$4"
  local ckpt="$5"

  run_ddp_eval "${port}" "${cfg}" "${model_repo}" "${ckpt}" "math_dapo_mix" 500 1 "${prefix}_math500_s64" "rollout.eval_steps=64"
  run_ddp_eval "${port}" "${cfg}" "${model_repo}" "${ckpt}" "math_dapo_mix" 500 1 "${prefix}_math500_s32" "rollout.eval_steps=32"
  run_ddp_eval "${port}" "${cfg}" "${model_repo}" "${ckpt}" "amc23" 40 8 "${prefix}_amc23_k8" "rollout.eval_steps=64"
  run_ddp_eval "${port}" "${cfg}" "${model_repo}" "${ckpt}" "gsm8k" 500 1 "${prefix}_gsm8k_s64" "rollout.eval_steps=64"
}

run_flung_train_stage() {
  local port="$1"
  local cfg="$2"
  local run_name="$3"
  local eval_prefix="$4"
  local model_repo="black-forest-labs/flung-8b"
  local run_dir="${RUNS_DIR}/${run_name}"

  if [[ -f "${RUNS_DIR}/STOP" ]]; then
    echo "[v10] STOP file detected before ${run_name}; exiting gracefully."
    return 0
  fi

  echo "================================================================="
  echo "[v10] Stage ${run_name} | ${STAGE_HOURS}h on 4 GPUs (DDP)"
  echo "================================================================="

  if [[ -f "${run_dir}/final_adapter.pt" ]]; then
    echo "[v10] ${run_name}/final_adapter.pt already exists; skipping training."
  else
    local resume_args=()
    local latest_ckpt
    latest_ckpt=$(ls -1 "${run_dir}"/ckpt_step_*.pt 2>/dev/null | sort | tail -n 1 || true)
    if [[ -n "${latest_ckpt}" ]]; then
      echo "[v10] Resuming ${run_name} from ${latest_ckpt}"
      resume_args=(--resume "${latest_ckpt}")
    fi

    HF_HUB_OFFLINE=1 "${SELECTED_PY}" -m torch.distributed.run \
      --standalone --nproc_per_node=4 --master_port "${port}" \
      scripts/train.py \
      --config "${cfg}" \
      --model_path "${model_repo}" \
      --override "train.max_wall_time_hours=${STAGE_HOURS}" \
      "${resume_args[@]+"${resume_args[@]}"}"
  fi

  local best_ckpt="${run_dir}/best_adapter.pt"
  if [[ ! -f "${best_ckpt}" ]]; then
    best_ckpt="${run_dir}/final_adapter.pt"
  fi
  if [[ -f "${best_ckpt}" && ! -f "${RUNS_DIR}/STOP" ]]; then
    run_flung_eval_suite "${port}" "${eval_prefix}" "${cfg}" "${model_repo}" "${best_ckpt}"
  fi
}

exec 9>"${RUNS_DIR}/cola_flowrl_v10.lock"
flock -n 9 || { echo "[launch_v10_flung_boost] Active v10 run already holds ${RUNS_DIR}/cola_flowrl_v10.lock"; exit 1; }
rm -f "${RUNS_DIR}/STOP"

FLUNG_REPO="black-forest-labs/flung-8b"

if [[ -n "${SMOKE_MODE}" ]]; then
  echo "[v10-smoke] Running 4-GPU DDP 2-step smoke check on v10_flung_traj_ce_awr..."
  HF_HUB_OFFLINE=1 "${SELECTED_PY}" -m torch.distributed.run \
    --standalone --nproc_per_node=4 --master_port 29919 \
    scripts/train.py \
    --config configs/v10_flung_traj_ce_awr.yaml \
    --model_path "${FLUNG_REPO}" \
    --output_dir "${RUNS_DIR}/v10_flung_smoke" \
    --override train.total_steps=2 \
    --override rollout.max_new_tokens=256 \
    --override rollout.steps=8 \
    --override rollout.eval_steps=8 \
    --override eval.full_eval_num_samples=4 \
    --override eval.eval_batch_size=1 \
    --override branching.group_size=4 \
    --override branching.dynamic_sampling=false \
    --override branching.skip_zero_variance=false \
    --override storage.save_every_steps=0
  rm -rf "${RUNS_DIR}/v10_flung_smoke"
  echo "[v10-smoke] PASSED!"
  exit 0
fi

# ------------------------------------------------------------------ Stage 1: On-Trajectory Variational CE-AWR (Real Hint + AdaKL=0.035 + EMA)
run_flung_train_stage 29911 "configs/v10_flung_traj_ce_awr.yaml" "v10_flung_traj_ce_awr" "v10_ce_awr"

# ------------------------------------------------------------------ Stage 2: Active-Window Variational CE-DPO+RFT (t >= 0.40 + 75% Self-Cond + AdaKL=0.035 + EMA)
run_flung_train_stage 29912 "configs/v10_flung_active_ce_dpo.yaml" "v10_flung_active_ce_dpo" "v10_active_dpo"

echo "================================================================="
echo "[launch_v10_flung_boost] All v10 FLUNG stages complete!"
echo "================================================================="
bash scripts/launch_v10_flung_boost.sh --status
