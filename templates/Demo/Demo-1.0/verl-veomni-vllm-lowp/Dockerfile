FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

# The CPU demo uses only the Python standard library.
WORKDIR /opt/rl
COPY verl/ verl/
COPY vllm/ vllm/
COPY veomni/ veomni/

WORKDIR /opt/rl/verl
RUN sh examples/rl_recipe/train.sh --steps 1
ENTRYPOINT ["sh", "examples/rl_recipe/train.sh"]
CMD ["--steps", "32"]
