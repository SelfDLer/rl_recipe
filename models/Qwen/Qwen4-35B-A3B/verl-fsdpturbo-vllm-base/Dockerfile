# Supply an Ascend environment with the measured native extensions and Python dependencies.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
WORKDIR /opt/rl
COPY verl/ verl/
COPY fsdpturbo/ fsdpturbo/
COPY vllm/ vllm/
COPY vllm-ascend/ vllm-ascend/
# Keep prebuilt NPU extensions from the compatible base. Make restored Python sources take precedence.
ENV PYTHONPATH=/opt/rl/verl:/opt/rl/fsdpturbo:/opt/rl/vllm:/opt/rl/vllm-ascend
ENV WORKSPACE_DIR=/opt/rl
RUN command -v numactl && python3 -c "import importlib.util as u; assert all(u.find_spec(n) for n in ('torch_npu','verl','fsdp_turbo','vllm','vllm_ascend'))"
WORKDIR /opt/rl/verl
