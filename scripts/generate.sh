#!/usr/bin/env bash

case "${1:-}" in
	previous)
		python_module="src/generate_previous"
		;;
	full_text)
		python_module="src/generate_full_text"
		;;
	snippets)
		python_module="src/generate_snippets"
		;;
	*)
		echo "Usage: ${BASH_SOURCE[0]} {previous|full_text|snippets} [--gpu GPU_ID] [--quantization none|8bit|4bit] [python arguments...]" >&2
		exit 2
esac

target="$1"
shift
gpu_id=""
python_args=()
while (($#)); do
	case "$1" in
		--gpu)
			if (($# < 2)) || [[ ! "$2" =~ ^[0-9]+$ ]]; then
				echo "--gpu requires a non-negative GPU number." >&2
				exit 2
			fi
			gpu_id="$2"
			python_args+=("$1" "$2")
			shift 2
			;;
		--gpu=*)
			gpu_id="${1#--gpu=}"
			if [[ ! "$gpu_id" =~ ^[0-9]+$ ]]; then
				echo "--gpu requires a non-negative GPU number." >&2
				exit 2
			fi
			python_args+=("$1")
			shift
			;;
		*)
			python_args+=("$1")
			shift
			;;
	esac
done

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(dirname "$script_dir")"

cd "$project_root" || {
	echo "Failed to change directory to $project_root" >&2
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

if [[ -n "$gpu_id" ]]; then
	export CUDA_VISIBLE_DEVICES="$gpu_id"
fi

export HF_HOME="${HF_HOME:-/home/nakamura/.cache/huggingface}"
mkdir -p logs/generate || {
	echo "Failed to create logs/generate" >&2
	exit 1
}
if ! bash "$script_dir/prune_logs.sh" logs/generate; then
	echo "Failed to prune logs/generate" >&2
	exit 1
fi
log_file="logs/generate/$(date +'%Y-%m-%d %H:%M:%S').log"

PYTHONUNBUFFERED=1 uv run "${python_module}.py" \
	--model-name "Qwen/Qwen3-4B-AWQ" \
	--max-num-seqs 8 \
	--max-model-len 20000 \
	--gpu-memory-utilization 0.7 \
	--grobid-batch-size 8 \
	--grobid-retries 10 \
	--grobid-timeout 300 \
	--ranking-top-k 100 \
	--generation-top-k 10 \
	--arxiv-max-results 500 \
	--batch-size 10 \
	--generation-output "results/${target}_generated_answers.jsonl" \
	--checkpoint "snap/qwen_cosine_sim/epoch_1" \
	--quantization 4bit \
	--gpu 0 \
	--skip-query-transform \
	--start-question 11 \
	--overwrite-output \
	--verbose \
	"${python_args[@]}" \
	> "$log_file" 2>&1