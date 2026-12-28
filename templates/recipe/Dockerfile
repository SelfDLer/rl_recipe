# Replace the placeholder with a tested image digest before archiving.
FROM registry.example.invalid/org/rl@sha256:REPLACE_WITH_DIGEST
WORKDIR /opt/rl

# Build with the restored workspace as the context.
# Add the installation steps required by your stack, including native extensions.
COPY verl/ /opt/rl/verl/
COPY vllm/ /opt/rl/vllm/
COPY veomni/ /opt/rl/veomni/
