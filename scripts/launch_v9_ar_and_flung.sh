#!/usr/bin/env bash
set -euo pipefail

# Single-Command Sequential Queue (Stage 0 AR Preservation -> Cleanup Sigma -> FLUNG 8B 4-GPU DDP Suite):
#   Stage 0 (1 GPU, ~5m):  eval_ar_preservation.py (Base vs v8 Stream-Gated vs v4 Stream-Gated vs v4 Full LoRA)
#   Cleanup:               Delete ALL cached Sigma HF weights to free space (runs/ checkpoints preserved)
#   Prefetch:              Cache math_dapo_mix, amc23, gsm8k datasets + download black-forest-labs/flung-8b
#   Stage 1 (4-GPU DDP):   Frozen FLUNG 8B baselines (MATH-500 s64 & s32, AMC23 k=8, GSM8K s64)
#   Stage 2 (4-GPU DDP):   v9_flung_ce_grpo (Ours: Variational CE-GRPO + Stream-Gated LoRA + AdaKL + EMA + SDE self-cond + DAPO) + Evals
#   Stage 3 (4-GPU DDP):   v9_flung_ce_dpo_adakl (Ours: Variational CE-DPO+RFT + Stream-Gated LoRA + AdaKL + EMA + SDE self-cond + DAPO) + Evals
#   Stage 4 (4-GPU DDP):   v9_flung_bfl_ce_proxy (BFL Sec 5.4 Baseline: CE Energy-Proxy DPO+RFT) + Evals
#
# Usage:
#   bash scripts/launch_v9_ar_and_flung.sh --bg
#   bash scripts/launch_v9_ar_and_flung.sh --status
#   bash scripts/launch_v9_ar_and_flung.sh --smoke
#   bash scripts/launch_v9_ar_and_flung.sh --hours 8 --bg
#   bash scripts/launch_v9_ar_and_flung.sh --only-ar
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
mkdir -p "${RUNS_DIR}/logs" "${RUNS_DIR}/v9_flung_eval" "${RUNS_DIR}/ar_preservation"

BG_MODE=""
SMOKE_MODE=""
STAGE_HOURS="8.0"
SKIP_AR=0
ONLY_AR=0
KEEP_SIGMA=0
FORWARD_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --status|status|report)
      if [[ -f "${RUNS_DIR}/ar_preservation/report.md" ]]; then
        cat "${RUNS_DIR}/ar_preservation/report.md"
        echo ""
      fi
      python3 scripts/compare_runs.py --runs_dir "${RUNS_DIR}"
      echo ""
      echo "=== v9 FLUNG-8B Benchmark Evals (runs/v9_flung_eval) ==="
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
    print("No completed v9 FLUNG eval metrics yet.")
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
    --skip-ar)
      SKIP_AR=1
      FORWARD_ARGS+=("--skip-ar")
      shift
      ;;
    --only-ar)
      ONLY_AR=1
      FORWARD_ARGS+=("--only-ar")
      shift
      ;;
    --keep-sigma)
      KEEP_SIGMA=1
      FORWARD_ARGS+=("--keep-sigma")
      shift
      ;;
    --smoke)
      SMOKE_MODE=1
      shift
      ;;
    *)
      echo "[launch_v9_ar_and_flung] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -n "${BG_MODE}" ]]; then
  LOG_FILE="${RUNS_DIR}/logs/v9_ar_and_flung.log"
  nohup bash "${SCRIPT_DIR}/launch_v9_ar_and_flung.sh" "${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}" > "${LOG_FILE}" 2>&1 < /dev/null &
  BG_PID=$!
  echo "[launch_v9_ar_and_flung] Launched in background: PID=${BG_PID}"
  echo "[launch_v9_ar_and_flung] Live log:   tail -f ${LOG_FILE}"
  echo "[launch_v9_ar_and_flung] Status:     bash scripts/launch_v9_ar_and_flung.sh --status"
  echo "[launch_v9_ar_and_flung] Grace stop: touch ${RUNS_DIR}/STOP"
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
  echo "[launch_v9_ar_and_flung] ERROR: No Python interpreter with CUDA + transformers + safetensors found." >&2
  exit 1
fi
echo "[launch_v9_ar_and_flung] python: ${SELECTED_PY}"
echo "[launch_v9_ar_and_flung] HF_HOME: ${HF_HOME}"

download_hf_model() {
  local repo_id="$1"
  echo "[v9] Ensuring HF model cached: ${repo_id}"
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
print(f"[v9] Cached model OK: {repo}")
PYEOF
}

delete_hf_model_cache() {
  local cache_key="$1"
  local roots=("${HF_HOME}/hub" "${HOME}/.cache/huggingface/hub")
  for hub_dir in "${roots[@]}"; do
    local target="${hub_dir}/models--${cache_key}"
    if [[ -e "${target}" ]]; then
      echo "[v9] Removing cached HF weights: ${target}"
      rm -rf "${target}"
    fi
  done
}

delete_all_sigma_caches() {
  echo "[v9] Deleting cached Sigma HF weights (keeping all runs/ checkpoints intact)..."
  delete_hf_model_cache "nvidia--Nemotron-Labs-Sigma-3B-instruct"
  delete_hf_model_cache "nvidia--Nemotron-Labs-Sigma-3B"
  delete_hf_model_cache "nvidia--Nemotron-Labs-Sigma-distill-3B-nfe8"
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

  local out_dir="${RUNS_DIR}/v9_flung_eval/${out_name}"
  if [[ -f "${out_dir}/eval_metrics.jsonl" ]]; then
    echo "[v9-eval] Skipping ${out_name} (already exists at ${out_dir}/eval_metrics.jsonl)"
    return 0
  fi
  if [[ "${dataset}" == "amc23" && ! -f "data/${dataset}/eval.jsonl" ]]; then
    echo "[v9-eval] WARN: Skipping ${out_name} (data/${dataset}/eval.jsonl not cached)"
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

  echo "[v9-eval] Running 4-GPU DDP eval -> ${out_name} (dataset=${dataset}, n=${num_samples}, K=${num_rollouts})"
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
    echo "[v9] STOP file detected before ${run_name}; exiting gracefully."
    return 0
  fi

  echo "================================================================="
  echo "[v9] Stage ${run_name} | ${STAGE_HOURS}h on 4 GPUs (DDP)"
  echo "================================================================="

  if [[ -f "${run_dir}/final_adapter.pt" ]]; then
    echo "[v9] ${run_name}/final_adapter.pt already exists; skipping training."
  else
    local resume_args=()
    local latest_ckpt
    latest_ckpt=$(ls -1 "${run_dir}"/ckpt_step_*.pt 2>/dev/null | sort | tail -n 1 || true)
    if [[ -n "${latest_ckpt}" ]]; then
      echo "[v9] Resuming ${run_name} from ${latest_ckpt}"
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

exec 9>"${RUNS_DIR}/cola_flowrl_v9.lock"
flock -n 9 || { echo "[launch_v9_ar_and_flung] Active v9 run already holds ${RUNS_DIR}/cola_flowrl_v9.lock"; exit 1; }
rm -f "${RUNS_DIR}/STOP"

echo "[v9] Prefetching math_dapo_mix, amc23, gsm8k datasets..."
HF_HUB_OFFLINE=0 "${SELECTED_PY}" -u scripts/prefetch_v8_data.py \
  --datasets math_dapo_mix amc23 gsm8k --cache_dir data

# ------------------------------------------------------------------ Stage 0: AR Preservation (1 GPU, ~5 min)
if [[ "${SKIP_AR}" -eq 0 ]]; then
  if [[ -f "${RUNS_DIR}/ar_preservation/results.json" ]]; then
    echo "[Stage 0] Skipping eval_ar_preservation (runs/ar_preservation/results.json already exists)"
  else
    echo "================================================================="
    echo "[Stage 0] Clean-stream & AR-head preservation on Sigma-3B-instruct"
    echo "================================================================="
    download_hf_model "nvidia/Nemotron-Labs-Sigma-3B-instruct"
    CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 "${SELECTED_PY}" -u scripts/eval_ar_preservation.py \
      --model_path "nvidia/Nemotron-Labs-Sigma-3B-instruct" \
      --dataset math_dapo_mix \
      --num_samples 64 \
      --output_dir "${RUNS_DIR}/ar_preservation"
  fi
fi

if [[ "${ONLY_AR}" -eq 1 ]]; then
  echo "[launch_v9_ar_and_flung] --only-ar complete."
  cat "${RUNS_DIR}/ar_preservation/report.md" || true
  exit 0
fi

# ------------------------------------------------------------------ Cleanup Sigma caches before downloading FLUNG 8B (18.1 GB)
if [[ "${KEEP_SIGMA}" -eq 0 ]]; then
  delete_all_sigma_caches
fi

FLUNG_REPO="black-forest-labs/flung-8b"
download_hf_model "${FLUNG_REPO}"

if [[ -n "${SMOKE_MODE}" ]]; then
  echo "[v9-smoke] Running 4-GPU DDP 2-step smoke check on FLUNG 8B..."
  HF_HUB_OFFLINE=1 "${SELECTED_PY}" -m torch.distributed.run \
    --standalone --nproc_per_node=4 --master_port 29909 \
    scripts/train.py \
    --config configs/v9_flung_ce_grpo.yaml \
    --model_path "${FLUNG_REPO}" \
    --output_dir "${RUNS_DIR}/v9_flung_smoke" \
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
  rm -rf "${RUNS_DIR}/v9_flung_smoke"
  echo "[v9-smoke] PASSED!"
  exit 0
fi

# ------------------------------------------------------------------ Stage 1: Frozen FLUNG 8B Baselines
run_flung_eval_suite 29901 "flung_base" "configs/v9_flung_ce_grpo.yaml" "${FLUNG_REPO}" ""

# ------------------------------------------------------------------ Stage 2: FLUNG + Ours (Variational CE-GRPO + AdaKL + EMA + SDE self-cond + DAPO)
run_flung_train_stage 29902 "configs/v9_flung_ce_grpo.yaml" "v9_flung_ce_grpo" "v9_ce_grpo"

# ------------------------------------------------------------------ Stage 3: FLUNG + Ours Contrastive (Variational CE-DPO+RFT + AdaKL + EMA)
run_flung_train_stage 29903 "configs/v9_flung_ce_dpo_adakl.yaml" "v9_flung_ce_dpo_adakl" "v9_ce_dpo"

# ------------------------------------------------------------------ Stage 4: FLUNG + BFL Sec 5.4 Baseline (CE Energy-Proxy DPO+RFT)
run_flung_train_stage 29904 "configs/v9_flung_bfl_ce_proxy.yaml" "v9_flung_bfl_ce_proxy" "v9_bfl_ce"

echo "================================================================="
echo "[launch_v9_ar_and_flung] All v9 stages complete!"
echo "================================================================="
bash scripts/launch_v9_ar_and_flung.sh --status
