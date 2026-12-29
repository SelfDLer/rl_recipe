#!/usr/bin/env bash
set -euo pipefail

# 按脚本自身位置自动推导仓库根目录，无论从仓库根还是方案目录执行都不会错位。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"

: "${MODEL_PATH:?请设置 MODEL_PATH}"
: "${DATA_PATH:?请设置 DATA_PATH}"
: "${ASCEND_ENV:?请设置 ASCEND_ENV（指向 CANN set_env.sh）}"
: "${WORKSPACE_DIR:=${REPO_ROOT}/workspace/Qwen/Qwen4-35B-A3B/verl-fsdpturbo-vllm-base}"
export LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs}"
mkdir -p "${LOG_DIR}"

MODEL_PATH="$(realpath -e "$MODEL_PATH")"
DATA_PATH="$(realpath -e "$DATA_PATH")"
LOG_DIR="$(realpath -e "$LOG_DIR")"
WORKSPACE_DIR="$(realpath -e "$WORKSPACE_DIR")"
export HF_MODEL_PATH="$MODEL_PATH"
export train_path="$DATA_PATH/train.parquet"
export test_path="$DATA_PATH/test.parquet"
for input in "$train_path" "$test_path" "$HF_MODEL_PATH/config.json" "$HF_MODEL_PATH/model.safetensors.index.json"; do
    [[ -r "$input" ]] || { echo "Missing input: $input" >&2; exit 1; }
done
set +u
source "$ASCEND_ENV"
set -u
cd "$WORKSPACE_DIR/verl"
export CPU_AFFINITY_CONF=1 MULTI_STREAM_MEMORY_REUSE=1
export TORCH_NPU_DEVICE_CAPABILITY=8.0 USE_HUB_KERNELS=0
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
