# MiniMax-M4 | verl + FSDPTurbo + SGLang
# 构建草稿。归档时将 BASE_IMAGE 固定为实测镜像摘要，并补齐依赖安装。
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
WORKDIR /opt/rl

# 使用已应用补丁的多仓源码作为上下文，按需复制并安装以下组件。
# 训练端：fsdpturbo、fsdptraining。推理端：sglang、sgl-kernel-npu。
# 最后安装 verl 并添加最小导入检查。当前文件仅初始化工作目录。
