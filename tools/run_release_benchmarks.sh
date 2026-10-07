#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${1:-/workspace/release-benchmarks}"
INPUTS="$ROOT/inputs"
OUTPUTS="$ROOT/artifacts"
VENV="$ROOT/venv"
ARITHMARK_REVISION="6f6e59dd9b7e2c63455f7af7f838f9ecc3d0a746"

mkdir -p "$INPUTS" "$OUTPUTS/logs"
rm -f "$OUTPUTS/FAILED.exit-code" "$OUTPUTS/COMPLETED.txt"
exec > >(tee "$OUTPUTS/logs/run.log") 2>&1

on_error() {
  status=$?
  printf '%s\n' "$status" > "$OUTPUTS/FAILED.exit-code"
  printf 'Evaluation failed with exit code %s at %s\n' "$status" "$(date -u +%FT%TZ)"
  exit "$status"
}
trap on_error ERR

printf 'Started: %s\n' "$(date -u +%FT%TZ)"
sha256sum "$INPUTS/ckpt-best.pt" "$INPUTS/tokenizer.json" > "$OUTPUTS/input-checksums.sha256"

python3 -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
python -m pip install --disable-pip-version-check --upgrade pip
python -m pip install --disable-pip-version-check --no-cache-dir \
  "lm_eval==0.4.12" \
  "transformers==5.15.1" \
  "accelerate==1.10.1" \
  "safetensors"

python "$ROOT/project/tools/convert_pollock_checkpoint.py" \
  "$INPUTS/ckpt-best.pt" \
  "$INPUTS/tokenizer.json" \
  "$INPUTS/model"

python - <<PY
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="AxiomicLabs/Arithmark-3.0",
    repo_type="dataset",
    revision="$ARITHMARK_REVISION",
    local_dir="$INPUTS/arithmark-3",
    allow_patterns=["README.md", "arithmark-3.jsonl", "bencharithmark-3.py"],
)
PY

sha256sum \
  "$INPUTS/model/model.safetensors" \
  "$INPUTS/model/tokenizer.json" \
  "$INPUTS/arithmark-3/arithmark-3.jsonl" \
  "$INPUTS/arithmark-3/bencharithmark-3.py" \
  >> "$OUTPUTS/input-checksums.sha256"

nvidia-smi > "$OUTPUTS/nvidia-smi.txt"
python -m pip freeze > "$OUTPUTS/pip-freeze.txt"
python - <<'PY' > "$OUTPUTS/environment.json"
import json
import platform
import sys

import lm_eval
import torch
import transformers

print(json.dumps({
    "python": sys.version,
    "platform": platform.platform(),
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "transformers": transformers.__version__,
    "lm_eval": getattr(lm_eval, "__version__", "0.4.12"),
}, indent=2))
PY

MODEL_ARGS="pretrained=$INPUTS/model,trust_remote_code=True"
SEEDS="0,1234,1234,1234"

cat > "$OUTPUTS/commands.txt" <<EOF
python -m lm_eval --model hf --model_args $MODEL_ARGS,dtype=bfloat16,max_length=1024 --tasks blimp,lambada_openai,hellaswag,piqa,sciq,arc_easy,arc_challenge --num_fewshot 0 --batch_size 8 --device cuda:0 --seed $SEEDS --output_path $OUTPUTS/standard --log_samples
python -m lm_eval --model hf --model_args $MODEL_ARGS,dtype=bfloat16,max_length=2048 --tasks wikitext --num_fewshot 0 --batch_size 8 --device cuda:0 --seed $SEEDS --output_path $OUTPUTS/tiny-ml-wikitext
python -m lm_eval --model hf --model_args $MODEL_ARGS,dtype=float32,max_length=2048 --tasks hellaswag,arc_easy,arc_challenge,piqa --num_fewshot 0 --batch_size 8 --device cuda:0 --seed $SEEDS --output_path $OUTPUTS/open-slm/lm-eval/fp32 --log_samples
python -m lm_eval --model hf --model_args $MODEL_ARGS,dtype=bfloat16,max_length=2048 --tasks hellaswag,arc_easy,arc_challenge,piqa --num_fewshot 0 --batch_size 8 --device cuda:0 --seed $SEEDS --output_path $OUTPUTS/open-slm/lm-eval/bfloat16 --log_samples
python $INPUTS/arithmark-3/bencharithmark-3.py --model $INPUTS/model --data-path $INPUTS/arithmark-3/arithmark-3.jsonl --device cuda --dtype float32 --batch-size 32 --max-context 1024 --primary-metric acc_norm --save-predictions --results-dir $OUTPUTS/open-slm/arithmark-3/fp32
python $INPUTS/arithmark-3/bencharithmark-3.py --model $INPUTS/model --data-path $INPUTS/arithmark-3/arithmark-3.jsonl --device cuda --dtype bfloat16 --batch-size 32 --max-context 1024 --primary-metric acc_norm --save-predictions --results-dir $OUTPUTS/open-slm/arithmark-3/bfloat16
EOF

python -m lm_eval \
  --model hf \
  --model_args "$MODEL_ARGS,dtype=bfloat16,max_length=1024" \
  --tasks blimp,lambada_openai,hellaswag,piqa,sciq,arc_easy,arc_challenge \
  --num_fewshot 0 --batch_size 8 --device cuda:0 --seed "$SEEDS" \
  --output_path "$OUTPUTS/standard" --log_samples

python -m lm_eval \
  --model hf \
  --model_args "$MODEL_ARGS,dtype=bfloat16,max_length=2048" \
  --tasks wikitext \
  --num_fewshot 0 --batch_size 8 --device cuda:0 --seed "$SEEDS" \
  --output_path "$OUTPUTS/tiny-ml-wikitext"

for precision in fp32 bfloat16; do
  dtype=float32
  [[ "$precision" == bfloat16 ]] && dtype=bfloat16
  python -m lm_eval \
    --model hf \
    --model_args "$MODEL_ARGS,dtype=$dtype,max_length=2048" \
    --tasks hellaswag,arc_easy,arc_challenge,piqa \
    --num_fewshot 0 --batch_size 8 --device cuda:0 --seed "$SEEDS" \
    --output_path "$OUTPUTS/open-slm/lm-eval/$precision" --log_samples

  mkdir -p "$OUTPUTS/open-slm/arithmark-3/$precision"
  python "$INPUTS/arithmark-3/bencharithmark-3.py" \
    --model "$INPUTS/model" \
    --data-path "$INPUTS/arithmark-3/arithmark-3.jsonl" \
    --device cuda --dtype "$dtype" --batch-size 32 --max-context 1024 \
    --primary-metric acc_norm --save-predictions \
    --results-dir "$OUTPUTS/open-slm/arithmark-3/$precision"
done

printf 'Completed: %s\n' "$(date -u +%FT%TZ)" | tee "$OUTPUTS/COMPLETED.txt"
find "$OUTPUTS" -type f \
  ! -name checksums.sha256 \
  ! -path "$OUTPUTS/logs/run.log" \
  -print0 | sort -z | xargs -0 sha256sum > "$OUTPUTS/checksums.sha256"
trap - ERR
