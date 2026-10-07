#!/usr/bin/env bash
set -euo pipefail

ROOT=${TRAIN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PYTHON_ENV=${TRAIN_PYTHON_ENV:-"$ROOT/.venv"}
PYTHON_BIN=${TRAIN_BOOTSTRAP_PYTHON:-python}

if [[ ! -f "$ROOT/requirements-runpod.txt" ]]; then
    printf 'requirements file does not exist: %s\n' "$ROOT/requirements-runpod.txt" >&2
    exit 1
fi

if [[ ! -x "$PYTHON_ENV/bin/python" ]]; then
    "$PYTHON_BIN" -m venv "$PYTHON_ENV"
fi

"$PYTHON_ENV/bin/python" -m pip install --disable-pip-version-check \
    --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.14.0+cu130
"$PYTHON_ENV/bin/python" -m pip install --disable-pip-version-check \
    -r "$ROOT/requirements-runpod.txt"

"$PYTHON_ENV/bin/python" - <<'PY'
import torch

public_version = torch.__version__.split("+", 1)[0]
assert public_version == "2.14.0", f"PyTorch public version {torch.__version__!r} != 2.14.0"
assert torch.version.cuda == "13.0", f"PyTorch CUDA runtime {torch.version.cuda!r} != 13.0"
assert hasattr(torch.optim, "Muon"), "torch.optim.Muon is missing"
bf16_devices = 0
if torch.cuda.is_available():
    for idx in range(torch.cuda.device_count()):
        with torch.cuda.device(idx):
            assert torch.cuda.is_bf16_supported(including_emulation=False), (
                f"GPU {idx} supports no native bfloat16; emulation alone is not permitted"
            )
        bf16_devices += 1
print(f"verified torch={torch.__version__} cuda={torch.version.cuda} muon=True bf16_devices={bf16_devices}")
PY