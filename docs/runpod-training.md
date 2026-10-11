# Training on a Runpod GPU pod

This guide walks through staging the frozen screening corpus onto a rented
GPU pod and launching the pretraining recipe described in the top-level
[README](../README.md). It assumes one on-demand pod running Linux with an
NVIDIA H100 and enough local disk to hold the corpus, checkpoints, and the
Python environment (50 GB is a reasonable starting volume size for the
500M-token screening run).

## 1. Get the code onto the pod

Clone or copy this repository onto the pod first. The data bundle is staged
separately in the next step, so the initial transfer only needs to carry the
source tree (the large `.bin` corpus files are gitignored).

## 2. Stage the corpus bundle

Run the staging script from your local machine once the pod is reachable over
SSH. It validates the local bundle, refuses to overwrite an existing remote
bundle, copies `data/screening_500m_gollem_v5/` with the system OpenSSH
clients, and re-runs the same validator on the remote host:

```sh
tools/stage_screening_bundle.sh root@HOST SSH_PORT /workspace/pretraining
```

Override `TRAIN_SSH_KEY` if your key is not at `~/.ssh/runpod`.

## 3. Bootstrap the Python environment

On the pod, install the pinned CUDA 13 PyTorch build and the rest of the
runtime dependencies into a local virtualenv:

```sh
cd /workspace/pretraining
tools/bootstrap_runpod_env.sh
```

This creates `.venv/`, installs `torch==2.14.0+cu130` from the official index
plus `requirements-runpod.txt`, and asserts that the installed build reports
CUDA 13.0, exposes `torch.optim.Muon`, and that every visible GPU supports
native (non-emulated) bfloat16.

## 4. Preflight checks

Run these before launching anything:

```sh
.venv/bin/python tools/validate_screening_bundle.py
.venv/bin/python -m unittest discover -s tests -v
```

`validate_screening_bundle.py` re-checks every corpus/tokenizer hash; any
mismatch is fatal. For the plan's arm (`experiments/pretrain-500m-screen.json`)
it also checks the resolved experiment against `screening_corpus_plan.json`.

### Optional: experiment tracking

Training runs with no tracking backend by default. To stream metrics to
[Fabryka Track](https://track.fabryka.ai), launch with `TRAIN_TRACKING=fabryka`
and see [docs/tracking-fabryka.md](tracking-fabryka.md) for generating a
credential and verifying the connection without printing the key:

```sh
tools/with_fabryka_env.sh .venv/bin/python tools/test_fabryka.py
```

## 5. Launch

```sh
tools/launch_training.sh scratch experiments/pretrain-500m-screen.json
```

The launcher re-validates the corpus bundle, resolves `out_dir` and
`checkpoint_keep` from the experiment JSON, runs a storage preflight against
`$TRAIN_STORAGE_ROOT` (`/workspace` by default) via `tools/audit_storage.py`,
confirms the visible GPU count matches the experiment's expected world size
and that every GPU name contains `$TRAIN_REQUIRED_GPU_SUBSTRING` (`H100` by
default), refuses to start a `scratch` run over an existing checkpoint (and a
`resume` run without one), and starts `torchrun` inside a dedicated `tmux`
session so the run survives an SSH disconnect.

Monitor and resume:

```sh
tmux -L pretraining attach -t screen-500m
```

To resume an interrupted run instead of starting from scratch:

```sh
tools/launch_training.sh resume experiments/pretrain-500m-screen.json
```

## Environment variables

All `TRAIN_*` variables are optional and default to the values used above:

| Variable | Default | Purpose |
|---|---|---|
| `TRAIN_ROOT` | repository root | Project root on the pod |
| `TRAIN_PYTHON_ENV` | `$TRAIN_ROOT/.venv` | Virtualenv used for `torchrun` |
| `TRAIN_SSH_KEY` | `~/.ssh/runpod` | Key used by `stage_screening_bundle.sh` |
| `TRAIN_OUT_DIR` | experiment's `out_dir` | Checkpoint/log directory |
| `TRAIN_DATA_DIR` | `data/screening_500m_gollem_v5` | Corpus bundle location (validator and `train.py`) |
| `TRAIN_RESUME_FROM` | `$OUT_DIR/ckpt-latest.pt` | Checkpoint file used by `launch_training.sh resume` |
| `TRAIN_TRACKING` | `none` | `none` or `fabryka`; `fabryka` requires `FABRYKA_API_KEY` |
| `TRAIN_STORAGE_ROOT` | `/workspace` | Root scanned by the storage preflight |
| `TRAIN_VOLUME_CAPACITY_GB` | `50` | Capacity assumed by the storage preflight |
| `TRAIN_STORAGE_RESERVE_GB` | `8` | Free space to always keep in reserve |
| `TRAIN_PLANNED_ACTIVE_SEEDS` | `1` | Concurrent runs the preflight budgets for |
| `TRAIN_REQUIRED_GPU_SUBSTRING` | `H100` | Required substring in every visible GPU name |
| `TRAIN_TMUX_SOCKET` / `TRAIN_TMUX_SESSION` | `pretraining` / `screen-500m` | tmux socket/session for the run |
