#!/usr/bin/env bash
set -euo pipefail

if (($# > 0)) && [[ "${1}" =~ ^[0-9]+$ ]]; then
  NPROC_PER_NODE="${1}"
  shift
else
  NPROC_PER_NODE="${FASTWAM_NPROC_PER_NODE:-8}"
fi

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

DEFAULT_MODEL_BASE_PATH="/home/cytham/data/fastWAM/checkpoints"
DEFAULT_OUTPUT_ROOT="/home/cytham/data/fastWAM/runs"
DEFAULT_TASK="cora_airbot_open_door_delta_joint_2cam224_1e-4"

MODEL_BASE_PATH="${FASTWAM_MODEL_BASE_PATH:-${DEFAULT_MODEL_BASE_PATH}}"
ACTION_DIT_PATH="${FASTWAM_ACTION_DIT_PATH:-${MODEL_BASE_PATH}/action_dit/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt}"
OUTPUT_ROOT="${FASTWAM_OUTPUT_ROOT:-${DEFAULT_OUTPUT_ROOT}}"
TASK_CONFIG="${FASTWAM_TASK:-${DEFAULT_TASK}}"
WANDB_ENABLED="${FASTWAM_WANDB_ENABLED:-true}"
BATCH_SIZE="${FASTWAM_BATCH_SIZE:-1}"
GRAD_ACCUM_STEPS="${FASTWAM_GRAD_ACCUM_STEPS:-2}"
GRADIENT_CHECKPOINTING="${FASTWAM_GRADIENT_CHECKPOINTING:-true}"

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${MODEL_BASE_PATH}}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Match the CUDA Toolkit to torch==2.7.1+cu128 instead of using a host's newer
# /usr/local/cuda symlink. An explicit CUDA_HOME always takes precedence.
if [[ -z "${CUDA_HOME:-}" && -x /usr/local/cuda-12.8/bin/nvcc ]]; then
  export CUDA_HOME="/usr/local/cuda-12.8"
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

EXTRA_ARGS=("$@")
NUM_MACHINES="${NNODES:-1}"
MACHINE_RANK="${NODE_RANK:-0}"
MAIN_PROCESS_IP="${MASTER_ADDR:-127.0.0.1}"
MAIN_PROCESS_PORT="${MASTER_PORT:-29500}"

is_integer() {
  [[ "${1}" =~ ^[0-9]+$ ]]
}

if ! is_integer "${NUM_MACHINES}" || ! is_integer "${MACHINE_RANK}"; then
  echo "Error: NUM_MACHINES (${NUM_MACHINES}) and MACHINE_RANK (${MACHINE_RANK}) must be integers." >&2
  exit 1
fi

if ! is_integer "${NPROC_PER_NODE}" || ((NPROC_PER_NODE < 1)); then
  echo "Error: nproc_per_node (${NPROC_PER_NODE}) must be a positive integer." >&2
  exit 1
fi

if ! is_integer "${BATCH_SIZE}" || ((BATCH_SIZE < 1)); then
  echo "Error: batch_size (${BATCH_SIZE}) must be a positive integer." >&2
  exit 1
fi

if ! is_integer "${GRAD_ACCUM_STEPS}" || ((GRAD_ACCUM_STEPS < 1)); then
  echo "Error: gradient_accumulation_steps (${GRAD_ACCUM_STEPS}) must be a positive integer." >&2
  exit 1
fi

extract_task_basename() {
  local cfg="$1"
  if [[ "${cfg}" == task/* ]]; then
    local name="${cfg#task/}"
    name="${name%.yaml}"
    echo "${name}"
    return 0
  fi
  return 1
}

TASK_BASENAME="${TASK_CONFIG%.yaml}"
for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do
  arg="${EXTRA_ARGS[$i]}"
  case "${arg}" in
    --config-name)
      if ((i + 1 < ${#EXTRA_ARGS[@]})); then
        next="${EXTRA_ARGS[$((i + 1))]}"
        if parsed="$(extract_task_basename "${next}")"; then
          TASK_BASENAME="${parsed}"
        fi
      fi
      ;;
    --config-name=*)
      cfg="${arg#--config-name=}"
      if parsed="$(extract_task_basename "${cfg}")"; then
        TASK_BASENAME="${parsed}"
      fi
      ;;
    task=*)
      cfg="${arg#task=}"
      cfg="${cfg%.yaml}"
      TASK_BASENAME="${cfg}"
      ;;
  esac
done

if [[ -z "${RUN_ID:-}" ]]; then
  if (( NUM_MACHINES <= 1 )); then
    RUN_ID="$(date +%Y-%m-%d_%H-%M-%S)"
  else
    RUN_ID_SYNC_TIMEOUT="${RUN_ID_SYNC_TIMEOUT:-180}"
    RUN_ID_SYNC_PORT="${RUN_ID_SYNC_PORT:-$((MAIN_PROCESS_PORT + 11))}"

    export RUN_ID_SYNC_HOST="${MAIN_PROCESS_IP}"
    export RUN_ID_SYNC_PORT
    export RUN_ID_SYNC_TIMEOUT
    export RUN_ID_SYNC_MACHINE_RANK="${MACHINE_RANK}"
    export RUN_ID_SYNC_NUM_MACHINES="${NUM_MACHINES}"
    export RUN_ID_SYNC_TASK_BASENAME="${TASK_BASENAME}"

    RUN_ID="$(
      python - <<'PY'
import datetime
import os
from datetime import timedelta

import torch.distributed as dist

host = os.environ["RUN_ID_SYNC_HOST"]
port = int(os.environ["RUN_ID_SYNC_PORT"])
timeout_s = int(os.environ["RUN_ID_SYNC_TIMEOUT"])
machine_rank = int(os.environ["RUN_ID_SYNC_MACHINE_RANK"])
num_machines = int(os.environ["RUN_ID_SYNC_NUM_MACHINES"])
task_basename = os.environ.get("RUN_ID_SYNC_TASK_BASENAME", "train")

store = dist.TCPStore(
    host_name=host,
    port=port,
    world_size=num_machines,
    is_master=(machine_rank == 0),
    timeout=timedelta(seconds=timeout_s),
)
key = f"run_id::{task_basename}"
if machine_rank == 0:
    run_id = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    store.set(key, run_id)
run_id = store.get(key).decode("utf-8")
print(run_id)
PY
    )"

    echo "[run_id_sync] mode=tcpstore host=${RUN_ID_SYNC_HOST} port=${RUN_ID_SYNC_PORT} timeout_s=${RUN_ID_SYNC_TIMEOUT} run_id=${RUN_ID}"
  fi
fi

OUTPUT_DIR="${FASTWAM_OUTPUT_DIR:-${OUTPUT_ROOT}/${TASK_BASENAME}/${RUN_ID}}"

if [[ ! -s "${ACTION_DIT_PATH}" ]]; then
  echo "Error: ActionDiT backbone not found: ${ACTION_DIT_PATH}" >&2
  exit 1
fi

if [[ -n "${FASTWAM_ACCELERATE_BIN:-}" ]]; then
  ACCELERATE_BIN="${FASTWAM_ACCELERATE_BIN}"
elif [[ -x "${REPO_ROOT}/.venv/bin/accelerate" ]]; then
  ACCELERATE_BIN="${REPO_ROOT}/.venv/bin/accelerate"
else
  ACCELERATE_BIN="$(command -v accelerate || true)"
fi

if [[ -z "${ACCELERATE_BIN}" || ! -x "${ACCELERATE_BIN}" ]]; then
  echo "Error: accelerate not found. Run 'uv sync --frozen --index-strategy unsafe-best-match' first." >&2
  exit 1
fi

echo "[config] cuda_home=${CUDA_HOME:-unset}"
echo "[config] model_base_path=${DIFFSYNTH_MODEL_BASE_PATH}"
echo "[config] action_dit_path=${ACTION_DIT_PATH}"
echo "[config] output_dir=${OUTPUT_DIR}"
echo "[config] batch_size=${BATCH_SIZE} gradient_accumulation_steps=${GRAD_ACCUM_STEPS} effective_global_batch=$((BATCH_SIZE * GRAD_ACCUM_STEPS * NPROC_PER_NODE * NUM_MACHINES))"
echo "[launch] nproc_per_node=${NPROC_PER_NODE} num_machines=${NUM_MACHINES} machine_rank=${MACHINE_RANK} run_id=${RUN_ID}"

exec "${ACCELERATE_BIN}" launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes "${NPROC_PER_NODE}" \
  --num_machines "${NUM_MACHINES}" \
  --machine_rank "${MACHINE_RANK}" \
  --main_process_ip "${MAIN_PROCESS_IP}" \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  scripts/train.py \
  "task=${TASK_CONFIG}" \
  "model.action_dit_pretrained_path=${ACTION_DIT_PATH}" \
  "output_dir=${OUTPUT_DIR}" \
  "batch_size=${BATCH_SIZE}" \
  "gradient_accumulation_steps=${GRAD_ACCUM_STEPS}" \
  "model.mot_checkpoint_mixed_attn=${GRADIENT_CHECKPOINTING}" \
  "wandb.enabled=${WANDB_ENABLED}" \
  "wandb.name=${TASK_BASENAME}" \
  "${EXTRA_ARGS[@]}"
