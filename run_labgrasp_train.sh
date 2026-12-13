
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

NPROC="${NPROC_PER_NODE:-2}"
MASTER_PORT="${MASTER_PORT:-29517}"

exec torchrun \
    --nproc_per_node="$NPROC" \
    --master_port="$MASTER_PORT" \
    train.py \
    --config config_full.yaml

