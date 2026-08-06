#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/sspo:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export VERL_ENTROPY_CHUNK_SIZE="${VERL_ENTROPY_CHUNK_SIZE:-512}"

NNODES="${NNODES:-2}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
TRAIN_DATA="${TRAIN_DATA:-${ROOT_DIR}/sspo/train.parquet}"
VAL_DATA="${VAL_DATA:-${TRAIN_DATA}}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the cold-start SFT checkpoint}"
SAVE_PATH="${SAVE_PATH:-${ROOT_DIR}/sspo/checkpoints}"

python "${ROOT_DIR}/sspo/opsd.py" \
  algorithm.adv_estimator=grpo \
  algorithm.kl_ctrl.kl_coef=0.0 \
  data.train_files="${TRAIN_DATA}" \
  data.val_files="${VAL_DATA}" \
  data.train_batch_size="${TRAIN_BATCH_SIZE:-64}" \
  data.val_batch_size="${VAL_BATCH_SIZE:-32}" \
  data.max_prompt_length="${MAX_PROMPT_LENGTH:-4096}" \
  data.max_response_length="${MAX_RESPONSE_LENGTH:-126976}" \
  data.filter_overlong_prompts=true \
  data.filter_overlong_prompts_workers=32 \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.use_remove_padding=true \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.model.use_liger=true \
  actor_rollout_ref.hybrid_engine=true \
  actor_rollout_ref.actor.optim.lr="${LR:-1e-6}" \
  actor_rollout_ref.actor.ppo_mini_batch_size="${TRAIN_BATCH_SIZE:-64}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}" \
  actor_rollout_ref.actor.ppo_epochs="${PPO_EPOCHS:-1}" \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU:-32768}" \
  actor_rollout_ref.actor.use_dynamic_bsz=true \
  actor_rollout_ref.actor.use_kl_loss=false \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.use_torch_compile=false \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size="${ULYSSES_SEQUENCE_PARALLEL_SIZE:-4}" \
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n="${ROLLOUT_N:-8}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP_SIZE:-2}" \
  actor_rollout_ref.rollout.max_model_len="${ROLLOUT_MAX_MODEL_LEN:-131072}" \
  actor_rollout_ref.rollout.dtype=bfloat16 \
  actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}" \
  actor_rollout_ref.rollout.calculate_log_probs=true \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.enforce_eager=true \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.val_kwargs.n="${VAL_N:-4}" \
  trainer.default_local_dir="${SAVE_PATH}" \
  trainer.project_name="${PROJECT_NAME:-sspo}" \
  trainer.experiment_name="${EXPERIMENT_NAME:-sspo}" \
  trainer.total_epochs="${TOTAL_EPOCHS:-3}" \
  trainer.save_freq="${SAVE_FREQ:-5}" \
  trainer.val_before_train=false \
  trainer.test_freq="${TEST_FREQ:-25}" \
  trainer.logger='["console","tensorboard"]' \
  trainer.n_gpus_per_node="${GPUS_PER_NODE}" \
  trainer.nnodes="${NNODES}" \
  trainer.device=cuda \
  trainer.resume_mode="${RESUME_MODE:-auto}" \
  rllm.mask_truncated_samples=false \
  rllm.agent.max_steps="${AGENT_MAX_STEPS:-100}" \
  rllm.agent.overlong_filter=true \
  rllm.agent.trajectory_timeout=7200 \
  +rllm.agent.engine_args.n_parallel_agents=64 \
  +opsd.enable=true \
  +opsd.teacher_reinit_interval="${OPSD_TEACHER_REINIT_INTERVAL:-50}" \
  +opsd.step_beta="${OPSD_STEP_BETA:-1.0}" \
  +opsd.step_clip_lower="${OPSD_STEP_CLIP_LOWER:-0.0}" \
  +opsd.step_clip_upper="${OPSD_STEP_CLIP_UPPER:-1.2}" \
  +opsd.correct_reward_threshold="${OPSD_CORRECT_REWARD_THRESHOLD:-1.0}" \
  +opsd.zero_var_filter.enable="${OPSD_ZERO_VAR_FILTER_ENABLE:-true}" \
  +opsd.zero_var_filter.eps="${OPSD_ZERO_VAR_FILTER_EPS:-1e-5}" \
  "$@"

