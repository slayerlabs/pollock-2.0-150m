#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    printf 'usage: %s <scratch|resume> <experiment.json>\n' "$0" >&2
    exit 2
fi

ROOT=${TRAIN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PYTHON_ENV=${TRAIN_PYTHON_ENV:-"$ROOT/.venv"}
TMUX_SOCKET=${TRAIN_TMUX_SOCKET:-pretraining}
TMUX_SESSION=${TRAIN_TMUX_SESSION:-screen-500m}
MODE=$1
EXPERIMENT=$2
INIT_MODE=$MODE

if [[ "$MODE" != scratch && "$MODE" != resume ]]; then
    printf 'usage: %s <scratch|resume> <experiment.json>\n' "$0" >&2
    exit 2
fi
if [[ ! -f "$ROOT/$EXPERIMENT" ]]; then
    printf 'experiment does not exist: %s\n' "$EXPERIMENT" >&2
    exit 1
fi
if [[ ! -x "$PYTHON_ENV/bin/torchrun" ]]; then
    printf 'training environment does not exist: %s\n' "$PYTHON_ENV" >&2
    exit 1
fi

DEFAULT_OUT_NAME=$(
    "$PYTHON_ENV/bin/python" "$ROOT/tools/resolve_experiment.py" \
        "$ROOT/$EXPERIMENT" --field out_dir
)
OUT_DIR=${TRAIN_OUT_DIR:-"$ROOT/$DEFAULT_OUT_NAME"}
STORAGE_ROOT=${TRAIN_STORAGE_ROOT:-/workspace}
VOLUME_CAPACITY_GB=${TRAIN_VOLUME_CAPACITY_GB:-50}
STORAGE_RESERVE_GB=${TRAIN_STORAGE_RESERVE_GB:-8}
PLANNED_ACTIVE_SEEDS=${TRAIN_PLANNED_ACTIVE_SEEDS:-1}
REQUIRED_GPU_SUBSTRING=${TRAIN_REQUIRED_GPU_SUBSTRING:-H100}
DATA_DIR=${TRAIN_DATA_DIR:-}
validate_data_args=()
train_data_args=()
if [[ -n "$DATA_DIR" ]]; then
    validate_data_args=(--data-dir "$DATA_DIR")
    train_data_args=(--data_dir="$DATA_DIR")
fi
RESUME_FROM=${TRAIN_RESUME_FROM:-}
resume_args=()
if [[ -n "$RESUME_FROM" ]]; then
    resume_args=(--resume_from="$RESUME_FROM")
fi

TRACKING=${TRAIN_TRACKING:-none}
tracking_config=()
tracking_wrapper=()
case "$TRACKING" in
    none) ;;
    fabryka)
        source "$ROOT/tools/fabryka_env.sh"
        load_fabryka_env "$ROOT"
        if [[ -z "${FABRYKA_API_KEY:-}" ]]; then
            printf 'refusing launch: TRAIN_TRACKING=fabryka but FABRYKA_API_KEY is not set\n' >&2
            exit 1
        fi
        export FABRYKA_API_KEY
        export FABRYKA_API_URL="${FABRYKA_API_URL:-https://track.fabryka.ai}"
        tracking_config=(config/tracking_fabryka.py)
        tracking_wrapper=("$ROOT/tools/with_fabryka_env.sh")
        ;;
    *)
        printf 'unknown TRAIN_TRACKING %q; choose none or fabryka\n' "$TRACKING" >&2
        exit 2
        ;;
esac

mkdir -p "$OUT_DIR"
"$PYTHON_ENV/bin/python" "$ROOT/tools/validate_screening_bundle.py" \
    --root "$ROOT" \
    --experiment "$EXPERIMENT" \
    ${validate_data_args[@]+"${validate_data_args[@]}"} \
    --output "$OUT_DIR/screening-bundle-verification.json"

checkpoint_keep=$(
    "$PYTHON_ENV/bin/python" "$ROOT/tools/resolve_experiment.py" \
        "$ROOT/$EXPERIMENT" --field checkpoint_keep
)
"$PYTHON_ENV/bin/python" "$ROOT/tools/audit_storage.py" \
    "$STORAGE_ROOT" \
    --capacity-gb "$VOLUME_CAPACITY_GB" \
    --reserve-gb "$STORAGE_RESERVE_GB" \
    --checkpoint-keep "$checkpoint_keep" \
    --active-seeds "$PLANNED_ACTIVE_SEEDS" \
    --output "$OUT_DIR/storage-preflight.json"

if [[ -f "$OUT_DIR/train.pid" ]]; then
    existing_pid=
    IFS= read -r existing_pid < "$OUT_DIR/train.pid" || true
    if [[ "$existing_pid" =~ ^[0-9]+$ ]] && kill -0 "$existing_pid" 2>/dev/null; then
        printf 'training is already running with PID %s\n' "$existing_pid" >&2
        exit 1
    fi
fi

if [[ "$INIT_MODE" == scratch && -e "$OUT_DIR/ckpt-latest.pt" ]]; then
    printf 'refusing scratch launch: %s already contains ckpt-latest.pt\n' "$OUT_DIR" >&2
    exit 1
fi
RESUME_SOURCE=${RESUME_FROM:-"$OUT_DIR/ckpt-latest.pt"}
if [[ "$INIT_MODE" == resume && ! -e "$RESUME_SOURCE" ]]; then
    printf 'cannot resume: %s does not exist\n' "$RESUME_SOURCE" >&2
    exit 1
fi

if tmux -L "$TMUX_SOCKET" has-session -t "$TMUX_SESSION" 2>/dev/null; then
    printf 'training tmux session already exists: %s\n' "$TMUX_SESSION" >&2
    exit 1
fi

gpu_devices=${CUDA_VISIBLE_DEVICES:-}
if [[ -z "$gpu_devices" ]]; then
    mapfile -t detected_gpus < <(
        nvidia-smi --query-gpu=index --format=csv,noheader,nounits
    )
    if (( ${#detected_gpus[@]} == 0 )); then
        printf 'refusing launch: no NVIDIA GPUs detected\n' >&2
        exit 1
    fi
    gpu_devices=$(IFS=,; printf '%s' "${detected_gpus[*]}")
fi
IFS=, read -r -a selected_gpus <<< "$gpu_devices"
gpu_count=${#selected_gpus[@]}
expected_world_size=$(
    "$PYTHON_ENV/bin/python" "$ROOT/tools/resolve_experiment.py" \
        "$ROOT/$EXPERIMENT" --field expected_world_size
)
if (( gpu_count != expected_world_size )); then
    printf 'refusing launch: experiment requires %s GPU(s), selected %s\n' \
        "$expected_world_size" "$gpu_count" >&2
    exit 1
fi

env CUDA_VISIBLE_DEVICES="$gpu_devices" "$PYTHON_ENV/bin/python" - "$gpu_count" "$REQUIRED_GPU_SUBSTRING" <<'PY'
import sys
import torch

public_version = torch.__version__.split("+", 1)[0]
required_gpu_substring = sys.argv[2]
assert public_version == "2.14.0", f"PyTorch public version {torch.__version__!r} != 2.14.0"
assert torch.version.cuda == "13.0", f"PyTorch CUDA runtime {torch.version.cuda!r} != 13.0"
assert hasattr(torch.optim, "Muon"), "torch.optim.Muon is missing"
device_count = torch.cuda.device_count()
assert device_count == int(sys.argv[1]), "visible GPU count differs from selected GPU count"
names = set()
for idx in range(device_count):
    with torch.cuda.device(idx):
        assert torch.cuda.is_bf16_supported(including_emulation=False), (
            f"GPU {idx} supports no native bfloat16; emulation alone is not permitted"
        )
    name = torch.cuda.get_device_name(idx)
    assert required_gpu_substring.casefold() in name.casefold(), (
        f"GPU {idx} is {name!r}; required name fragment is {required_gpu_substring!r}"
    )
    names.add(name)
assert len(names) == 1, f"heterogeneous GPUs selected: {sorted(names)}"
print(f"runtime verified torch={torch.__version__} cuda={torch.version.cuda} muon=True gpus={device_count} ({names.pop()})")
PY

if [[ "$INIT_MODE" == scratch ]]; then
    : > "$OUT_DIR/train.log"
fi

printf -v training_command '%q ' \
    env CUDA_VISIBLE_DEVICES="$gpu_devices" \
    ${tracking_wrapper[@]+"${tracking_wrapper[@]}"} \
    "$PYTHON_ENV/bin/torchrun" \
    --standalone \
    --nproc_per_node="$gpu_count" \
    train.py \
    config/train_pollock.py \
    ${tracking_config[@]+"${tracking_config[@]}"} \
    --experiment="$EXPERIMENT" \
    --out_dir="$OUT_DIR" \
    --init_from="$INIT_MODE" \
    ${train_data_args[@]+"${train_data_args[@]}"} \
    ${resume_args[@]+"${resume_args[@]}"}
training_command="cd $(printf '%q' "$ROOT") && $training_command"
training_command+=">>$(printf '%q' "$OUT_DIR/train.log") 2>&1 </dev/null"
training_command+="; status=\$?; printf 'training process exited with status %s\\n' \"\$status\""
training_command+=" >>$(printf '%q' "$OUT_DIR/train.log"); exit \"\$status\""

tmux -L "$TMUX_SOCKET" new-session -d -s "$TMUX_SESSION" "$training_command"
sleep 1
if ! tmux -L "$TMUX_SOCKET" has-session -t "$TMUX_SESSION" 2>/dev/null; then
    printf 'training tmux session exited during startup; inspect %s/train.log\n' \
        "$OUT_DIR" >&2
    exit 1
fi

training_pid=$(tmux -L "$TMUX_SOCKET" display-message \
    -p -t "$TMUX_SESSION:0.0" '#{pane_pid}')
printf '%s\n' "$training_pid" > "$OUT_DIR/train.pid"
printf 'started %s run on %s GPU(s) in tmux session %s with PID %s; log: %s/train.log\n' \
    "$MODE" "$gpu_count" "$TMUX_SESSION" "$training_pid" "$OUT_DIR"
printf 'monitor: tmux -L %s attach -t %s\n' "$TMUX_SOCKET" "$TMUX_SESSION"
