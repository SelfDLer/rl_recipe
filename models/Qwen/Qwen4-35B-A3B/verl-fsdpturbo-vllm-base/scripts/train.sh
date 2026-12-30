#!/usr/bin/env bash
set -euo pipefail

# 运行前准备（geo3k-grpo，20261229-r01）
# - 单机 8 卡，容器内须可访问 NPU、驱动、numactl 和 CANN。ASCEND_ENV 指向 set_env.sh。
#   使用独立的本地 Ray 实例，避免连接其他任务的集群。本脚本不负责多机调度。
# - 以 manifest.yaml 中的镜像和四仓提交为准。WORKSPACE_DIR 下放置恢复后的源码，
#   确认四个可编辑安装指向对应检出。使用镜像中匹配的 C++ / Ascend C 扩展，
#   本脚本不会编译扩展。更换镜像时须先核对 ABI、算子加载及 CPU 回退情况。
# - MODEL_PATH 使用可信的 HF 模型目录，含处理器、分词器、权重索引和分片。
#   DATA_PATH 使用预处理好的 Geo3K 图文 parquet，含提示词、图片及评分信息。
#   不在此转换数据或权重。以从归档仓根目录调用为例，外部路径均由环境变量传入。
# - 默认参数复现实测启动配置。原任务计划 300 步，完成 129 步后人工停止。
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
