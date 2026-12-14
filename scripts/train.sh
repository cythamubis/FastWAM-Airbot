#!/usr/bin/env bash
set -euo pipefail

# Single-GPU launcher for the Cora/AIRBOT open-door delta-joint task. It
# intentionally bypasses DeepSpeed, so a CUDA Toolkit/nvcc installation is not
# required. Device selection supports both the worker-6 MIG instance and a
# regular GPU host such as the H200 server. All defaults can still be
# overridden by environment variables or Hydra arguments.
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

DEFAULT_TASK="cora_airbot_open_door_delta_joint_2cam224_1e-4"
DEFAULT_MODEL_BASE_PATH="/home/cytham/data/fastWAM/checkpoints"
DEFAULT_OUTPUT_ROOT="/home/cytham/data/fastWAM/runs"
DEFAULT_WORKER6_MIG="MIG-d7110ff8-2575-531f-8f9f-a51930bcca38"

TASK_CONFIG="${FASTWAM_TASK:-${DEFAULT_TASK}}"
MODEL_BASE_PATH="${FASTWAM_MODEL_BASE_PATH:-${DEFAULT_MODEL_BASE_PATH}}"
ACTION_DIT_PATH="${FASTWAM_ACTION_DIT_PATH:-${MODEL_BASE_PATH}/action_dit/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt}"
OUTPUT_ROOT="${FASTWAM_OUTPUT_ROOT:-${DEFAULT_OUTPUT_ROOT}}"
WANDB_PROJECT="${FASTWAM_WANDB_PROJECT:-fastwam-open-door}"
WANDB_ENABLED="${FASTWAM_WANDB_ENABLED:-true}"
BATCH_SIZE="${FASTWAM_BATCH_SIZE:-1}"
GRAD_ACCUM_STEPS="${FASTWAM_GRAD_ACCUM_STEPS:-16}"
GRADIENT_CHECKPOINTING="${FASTWAM_GRADIENT_CHECKPOINTING:-true}"

# Prefer an explicit selection. Otherwise use the known worker-6 MIG when it
# exists, preserve an inherited scheduler assignment, or fall back to GPU 0.
if [[ -n "${FASTWAM_CUDA_DEVICE:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${FASTWAM_CUDA_DEVICE}"
elif command -v nvidia-smi >/dev/null 2>&1 \
  && nvidia-smi -L 2>/dev/null | grep -Fq -- "${DEFAULT_WORKER6_MIG}"; then
  export CUDA_VISIBLE_DEVICES="${DEFAULT_WORKER6_MIG}"
elif [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="0"
fi
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${MODEL_BASE_PATH}}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ -n "${FASTWAM_PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="${FASTWAM_PYTHON_BIN}"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
else
  PYTHON_BIN="$(command -v python || true)"
fi

if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
  echo "Error: no Python interpreter found. Activate the environment or set FASTWAM_PYTHON_BIN." >&2
  exit 1
fi

EXTRA_ARGS=("$@")
TASK_BASENAME="${TASK_CONFIG%.yaml}"
for arg in "${EXTRA_ARGS[@]}"; do
  case "${arg}" in
    task=*)
      TASK_CONFIG="${arg#task=}"
      TASK_CONFIG="${TASK_CONFIG%.yaml}"
      TASK_BASENAME="${TASK_CONFIG}"
      ;;
  esac
done

RUN_ID="${RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)}"
OUTPUT_DIR="${FASTWAM_OUTPUT_DIR:-${OUTPUT_ROOT}/${TASK_BASENAME}/${RUN_ID}}"
WANDB_NAME="${FASTWAM_WANDB_NAME:-delta-joint-${RUN_ID}}"

echo "[config] device=${CUDA_VISIBLE_DEVICES}"
echo "[config] model_base_path=${DIFFSYNTH_MODEL_BASE_PATH}"
echo "[config] action_dit_path=${ACTION_DIT_PATH}"
echo "[config] output_dir=${OUTPUT_DIR}"

if [[ ! -s "${ACTION_DIT_PATH}" ]]; then
  echo "[prepare] ActionDiT backbone is missing; generating it now."
  mkdir -p "$(dirname -- "${ACTION_DIT_PATH}")"
  "${PYTHON_BIN}" scripts/preprocess_action_dit_backbone.py \
    --model-config configs/model/fastwam.yaml \
    --output "${ACTION_DIT_PATH}" \
    --device cuda \
    --dtype bfloat16
else
  echo "[prepare] Reusing existing ActionDiT backbone."
fi

echo "[launch] mode=single_gpu task=${TASK_BASENAME} run_id=${RUN_ID}"

exec env ACCELERATE_USE_DEEPSPEED=false \
  "${PYTHON_BIN}" scripts/train.py \
  "task=${TASK_CONFIG}" \
  "model.action_dit_pretrained_path=${ACTION_DIT_PATH}" \
  "output_dir=${OUTPUT_DIR}" \
  "batch_size=${BATCH_SIZE}" \
  "gradient_accumulation_steps=${GRAD_ACCUM_STEPS}" \
  "model.mot_checkpoint_mixed_attn=${GRADIENT_CHECKPOINTING}" \
  "wandb.enabled=${WANDB_ENABLED}" \
  "wandb.project=${WANDB_PROJECT}" \
  "wandb.name=${WANDB_NAME}" \
  "${EXTRA_ARGS[@]}"
