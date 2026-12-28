# <Model-Name> | <framework> + <training> + <rollout> (<tag>)
# 构建草稿。归档时将 BASE_IMAGE 固定为实测镜像摘要，并补齐依赖安装。
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
WORKDIR /opt/rl

# 使用已应用补丁的多仓源码作为上下文，按需复制并安装各组件。
# 安装顺序建议先装训练/推理后端及算子，再装 RL 框架并添加最小导入检查。
