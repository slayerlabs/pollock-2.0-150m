# Running in Docker

The `Dockerfile` builds a training image on `python:3.12-slim`. It installs the
pinned `torch==2.14.0+cu130` wheel (which carries the CUDA 13 runtime) and the
rest of `requirements-runpod.txt` through `tools/bootstrap_runpod_env.sh`. The
host needs an NVIDIA driver that supports CUDA 13 and the NVIDIA Container
Toolkit.

```sh
docker build -t pollock-train .
```

`.dockerignore` keeps the corpus binaries, checkpoints, credentials, and
`tools/data_prep/` out of the image. The corpus and the output directory are
mounted as volumes.

## Prepare the data on the host

Build the bundle outside the container, then mount it (the corpus builder is not
part of the image):

```sh
python tools/data_prep/build_screening_bundle.py
```

## Preflight

```sh
docker run --rm --gpus all \
  -v "$PWD/data/screening_500m_gollem_v5:/workspace/pretraining/data/screening_500m_gollem_v5" \
  pollock-train python tools/validate_screening_bundle.py
```

## Train

Run `torchrun` as the container's foreground process so `docker logs` shows
training output and the container exits when training ends:

```sh
docker run --rm --gpus all \
  -v "$PWD/data/screening_500m_gollem_v5:/workspace/pretraining/data/screening_500m_gollem_v5" \
  -v "$PWD/out-500m-screen:/workspace/pretraining/out-500m-screen" \
  pollock-train \
  torchrun --standalone --nproc_per_node=1 train.py config/train_pollock.py \
    --experiment=experiments/pretrain-500m-screen.json
```

The output volume holds checkpoints, so a stopped run can resume with
`--init_from=resume` and the same mounts. `tools/launch_training.sh` starts
training in a detached `tmux` session and returns immediately, which would end
a container whose main process is that script; use it only from an interactive
shell (`docker run -it ... bash`).

## Tracking

Tracking is off by default. To use Fabryka Track, pass the key as an environment
variable and append the adapter config, without writing it into the image:

```sh
docker run --rm --gpus all -e FABRYKA_API_KEY ... pollock-train \
  torchrun --standalone --nproc_per_node=1 train.py config/train_pollock.py \
    config/tracking_fabryka.py --experiment=experiments/pretrain-500m-screen.json
```
