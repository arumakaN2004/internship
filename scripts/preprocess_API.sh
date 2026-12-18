#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

if [[ -f .env ]]; then
	set -a
	if ! source .env; then
		echo "Failed to load $PROJECT_ROOT/.env" >&2
		exit 1
	fi
	set +a
fi

export PYTHONUNBUFFERED="1"
export HF_DATASETS_DISABLE_PROGRESS_BARS="1"
export HF_HOME="${HF_HOME:-/home/nakamura/.cache/huggingface}"

mkdir -p logs/preprocess || {
	echo "Failed to create logs/preprocess" >&2
	exit 1
}
if ! bash "$SCRIPT_DIR/prune_logs.sh" logs/preprocess; then
	echo "Failed to prune logs/preprocess" >&2
	exit 1
fi
log_file="logs/preprocess/$(date +'%Y-%m-%d %H:%M:%S').log"

{
	uv run -m src.dataloader.data_preprocessing \
		--grobid-url "http://grobid:8070" \
		"$@"

	uv run src/QA_generator_API.py \
		--provider "openrouter" \
		--model-name "google/gemma-4-26b-a4b-it" \
		--max-retries 10 \
		--max-new-tokens 512 \
		--batch-size 1 \
		--output "data/QA.jsonl" 
} > "$log_file" 2>&1
