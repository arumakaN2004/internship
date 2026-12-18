#!/usr/bin/env bash

if (( $# != 1 )); then
	echo "Usage: ${BASH_SOURCE[0]} <log-directory>" >&2
	exit 2
fi

log_dir="$1"
if [[ ! -d "$log_dir" ]]; then
	echo "Log directory does not exist: $log_dir" >&2
	exit 1
fi

mapfile -t log_files < <(
	find "$log_dir" -maxdepth 1 -type f -name '*.log' -printf '%T@ %f\n' |
		LC_ALL=C sort -n
)

remove_count=$((${#log_files[@]} - 9))
for ((i = 0; i < remove_count; i++)); do
	log_file="${log_files[i]#* }"
	if ! rm -- "$log_dir/$log_file"; then
		echo "Failed to remove old log: $log_dir/$log_file" >&2
		exit 1
	fi
done
