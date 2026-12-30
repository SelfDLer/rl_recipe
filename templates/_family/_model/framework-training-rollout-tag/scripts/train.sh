#!/usr/bin/env bash
set -euo pipefail

# 脱敏启动脚本模板：所有外部路径和集群地址均通过环境变量传入，严禁硬编码宿主机路径或凭据。
# 按脚本自身位置自动推导仓库根目录，无论从仓库根还是方案目录执行都不会错位。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"

: "${MODEL_PATH:?请设置 MODEL_PATH}"
: "${DATA_PATH:?请设置 DATA_PATH}"
: "${ASCEND_ENV:?请设置 ASCEND_ENV（指向 CANN set_env.sh）}"
: "${WORKSPACE_DIR:=${REPO_ROOT}/workspace/<RECIPE>}"
export LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs}"
mkdir -p "${LOG_DIR}"

# 部分 CANN set_env.sh 存在未定义变量或内部非零返回，加载时临时关闭 -eu
set +eu
# shellcheck disable=SC1090
source "${ASCEND_ENV}"
set -eu

# Ascend NPU 常用环境变量（按实测值调整并保留）
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"

# 在此集中写明实际生效的批量大小、序列长度、采样数、并行策略、优化器和评测频率。
# 保留启动命令及其参数覆盖项，确保读者可从本脚本复现实验。
echo "请补充 <RECIPE> 的实际训练启动命令（WORKSPACE_DIR=${WORKSPACE_DIR}）。" >&2
exit 1
