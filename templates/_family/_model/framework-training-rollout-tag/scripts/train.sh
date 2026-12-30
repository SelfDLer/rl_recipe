#!/usr/bin/env bash
set -euo pipefail

# 脱敏启动脚本模板（本方案的实验脚本、超参、环境变量与运行前置条件唯一事实源）：
# - 所有外部路径、集群地址和凭据均通过环境变量传入，严禁硬编码宿主机路径或内网 IP。
# - 按脚本自身位置自动推导仓库根目录，无论从仓库根还是方案目录执行都不会错位。
#
# 前置条件（请按实际方案补齐，避免读者误以为单跑本脚本即可自动编译/转数据）：
# - 源码与依赖：环境及多仓 commit/补丁以同目录 manifest.yaml（及可选 patches/）为准；若含需预编译的 C++/Ascend C 扩展请在此注明安装或挂载方式。
# - 数据与权重：注明 MODEL_PATH / DATA_PATH 所需的目录结构、parquet/权重格式转换前提。
# - 集群形态：注明单机直接执行，或多机需先启动 Ray / 调度平台的约定。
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
# 保留启动命令及其参数覆盖项，确保读者可从本脚本还原实验配置。
echo "请补充 <RECIPE> 的实际训练启动命令（WORKSPACE_DIR=${WORKSPACE_DIR}）。" >&2
exit 1
