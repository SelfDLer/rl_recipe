#!/usr/bin/env bash
set -eo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the reviewed HF model directory}"
: "${DATA_PATH:?Set DATA_PATH to the Geo3K directory}"
: "${ASCEND_ENV:?Set ASCEND_ENV to the CANN set_env.sh file}"
workspace=${WORKSPACE_DIR:-"$PWD/workspace/Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base"}
export HF_MODEL_PATH="$(realpath -e "$MODEL_PATH")"
export train_path="$(realpath -e "$DATA_PATH/train.parquet")"
export test_path="$(realpath -e "$DATA_PATH/test.parquet")"
export LOG_DIR="$(realpath -m "${LOG_DIR:-$PWD/logs}")"
source "$ASCEND_ENV"
cd "$workspace/verl"
export HCCL_CONNECT_TIMEOUT=1500 HCCL_OP_EXPANSION_MODE=AIV
export VLLM_ASCEND_TASK_QUEUE_ENABLE=1 TASK_QUEUE_ENABLE=2
export NNODES=1 NDEVICES_PER_NODE=8 FSDP=8 EP=8 VP=8 GEN_TP=4 GEN_PP=1
export MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=2048
export TRAIN_BATCH_SIZE=16 PPO_MINI_BATCH_SIZE=16 ROLLOUT_N=5
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-300}"
export VAL_BEFORE_TRAIN=True TEST_FREQ=10 SAVE_FREQ=-1

exec numactl --interleave=all bash examples/ascend_extras/grpo_trainer/run_qwen4_35b_fsdp_turbo.sh \
    trainer.resume_mode=disable \
    actor_rollout_ref.actor.fsdp_config.offload_policy=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.optim.optimizer_impl=fsdp_turbo.memory.swap_optimizer.swap_optimizer \
    actor_rollout_ref.actor.optim.optimizer=AdamWSwap \
    ++actor_rollout_ref.actor.optim.override_optimizer_config.mem_fraction_static=0.55 \
    ++actor_rollout_ref.actor.optim.override_optimizer_config.param_prefetch=False
