#!/usr/bin/env bash
set -euo pipefail

# 脱敏启动脚本模板：所有外部路径和集群地址均通过环境变量传入，严禁硬编码宿主机路径或凭据。
: "${MODEL_PATH:?请设置 MODEL_PATH}"
: "${DATA_PATH:?请设置 DATA_PATH}"
: "${WORKSPACE_DIR:=${PWD}/workspace/<RECIPE>}"

# Ascend NPU 常用环境变量（按实测值调整并保留）
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"

echo "请补充 <RECIPE> 的实际训练启动命令（WORKSPACE_DIR=${WORKSPACE_DIR}）。" >&2
exit 1
