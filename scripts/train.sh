#!/usr/bin/env bash

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(dirname "$script_dir")"

cd "$project_root" || {
	echo "Failed to change to project directory: $project_root" >&2
	exit 1
}

if [[ -f .env ]]; then
	set -a
	if ! source .env; then
		echo "Failed to load $project_root/.env" >&2
		exit 1
	fi
	set +a
fi

export HF_HOME="${HF_HOME:-/home/nakamura/.cache/huggingface}"
BATCH_SIZE="${BATCH_SIZE:-32}"

mkdir -p logs/train || {
	echo "Failed to create logs/train" >&2
	exit 1
}
if ! bash "$script_dir/prune_logs.sh" logs/train; then
	echo "Failed to prune logs/train" >&2
	exit 1
fi
log_file="logs/train/$(date +'%Y-%m-%d %H:%M:%S').log"

PYTHONUNBUFFERED=1 \
uv run src/train.py \
    --local_rank 0 \
    --max_seq_length 512 \
    --model_name Qwen/Qwen3-Embedding-8B \
	--quantization 4bit \
	--loss_fn cosine_sim \
    --batch_size 16 \
    --optim adamw \
    --lr 1e-3 \
    --epoch 5 \
	--output_dir snap/qwen_csine_sim \
    > "$log_file" 2>&1