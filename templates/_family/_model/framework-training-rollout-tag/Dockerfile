# Ascend NPU 方案镜像构建文件。
# status 变为 verified 前，必须将基础镜像固定为带 @sha256 摘要的实测镜像。
FROM <BASE_IMAGE@sha256:0000000000000000000000000000000000000000000000000000000000000000>

WORKDIR /opt/rl

# 构建上下文为 `python -m tools.recipe restore <RECIPE> --out workspace/<RECIPE>` 生成的多仓目录。
# 按实际组件取消注释并补充依赖安装与最小导入自检：
# COPY <FRAMEWORK>/ <FRAMEWORK>/
# COPY <TRAINING>/ <TRAINING>/
# COPY <ROLLOUT>/ <ROLLOUT>/
# RUN pip install --no-build-isolation --no-deps -e /opt/rl/<FRAMEWORK>
