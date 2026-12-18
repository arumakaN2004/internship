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

mkdir -p logs/eval || {
	echo "Failed to create logs/eval" >&2
	exit 1
}
if ! bash "$script_dir/prune_logs.sh" logs/eval; then
	echo "Failed to prune logs/eval" >&2
	exit 1
fi
log_file="logs/eval/$(date +'%Y-%m-%d %H:%M:%S').log"

PYTHONUNBUFFERED=1 \
uv run src/eval.py \
	--llm-model "Qwen/Qwen3-0.6B" \
	--embedding-model "sentence-transformers/all-MiniLM-L6-v2" \
	"$@" \
	> "$log_file" 2>&1