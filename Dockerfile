# Training image for Pollock. The NVIDIA driver comes from the host
# (run with `docker run --gpus all`); the CUDA 13 runtime ships inside the
# pinned PyTorch wheel installed by tools/bootstrap_runpod_env.sh.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tmux ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/pretraining

# Dependencies first so source edits do not invalidate the large install layer.
COPY requirements-runpod.txt ./
COPY tools/bootstrap_runpod_env.sh tools/
RUN tools/bootstrap_runpod_env.sh

COPY . .

ENV PATH="/workspace/pretraining/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    TRAIN_STORAGE_ROOT=/workspace

CMD ["bash"]
