#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

NNODES="${NNODES:-2}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

TRAIN_DATA="${TRAIN_DATA:-${ROOT_DIR}/sft/train.parquet}"
VAL_DATA="${VAL_DATA:-${TRAIN_DATA}}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the base-model directory}"
SAVE_PATH="${SAVE_PATH:-${ROOT_DIR}/sft/checkpoints}"

MAX_LENGTH="${MAX_LENGTH:-131072}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
MICRO_BATCH_SIZE_PER_GPU="${MICRO_BATCH_SIZE_PER_GPU:-1}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
SAVE_FREQ="${SAVE_FREQ:-100}"
LR="${LR:-5e-5}"
ULYSSES_SEQUENCE_PARALLEL_SIZE="${ULYSSES_SEQUENCE_PARALLEL_SIZE:-4}"

WORLD_SIZE=$((NNODES * GPUS_PER_NODE))
if (( WORLD_SIZE % ULYSSES_SEQUENCE_PARALLEL_SIZE != 0 )); then
  echo "WORLD_SIZE must be divisible by ULYSSES_SEQUENCE_PARALLEL_SIZE" >&2
  exit 1
fi

mkdir -p "${SAVE_PATH}"

python -m torch.distributed.run \
  --nnodes="${NNODES}" \
  --node_rank="${NODE_RANK}" \
  --nproc_per_node="${GPUS_PER_NODE}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  "${ROOT_DIR}/sft/train.py" \
  data.rllm.tokenize_and_mask_method=cumulative \
  data.train_files="${TRAIN_DATA}" \
  data.val_files="${VAL_DATA}" \
  data.max_length="${MAX_LENGTH}" \
  data.truncation=left \
  data.train_batch_size="${TRAIN_BATCH_SIZE}" \
  data.micro_batch_size_per_gpu="${MICRO_BATCH_SIZE_PER_GPU}" \
  data.multiturn.enable=true \
  data.multiturn.messages_key=messages \
  data.multiturn.tools_key=tools \
  data.multiturn.enable_thinking_key=enable_thinking \
  optim.lr="${LR}" \
  model.partial_pretrain="${MODEL_PATH}" \
  model.strategy=fsdp \
  model.fsdp_config.model_dtype=bf16 \
  trainer.default_local_dir="${SAVE_PATH}" \
  trainer.project_name="${PROJECT_NAME:-sspo-sft}" \
  trainer.experiment_name="${EXPERIMENT_NAME:-qwen3-8b-cold-start}" \
  trainer.total_epochs="${TOTAL_EPOCHS}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.test_freq=-1 \
  trainer.logger='["console","tensorboard"]' \
  trainer.n_gpus_per_node="${GPUS_PER_NODE}" \
  trainer.nnodes="${NNODES}" \
  trainer.device=cuda \
  ulysses_sequence_parallel_size="${ULYSSES_SEQUENCE_PARALLEL_SIZE}" \
  use_remove_padding=true \
  "$@"

