from __future__ import annotations

import os


def configure_gpu_argument(arguments: list[str]) -> list[str]:
	remaining_arguments: list[str] = []
	gpu_id: str | None = None
	index = 0
	while index < len(arguments):
		argument = arguments[index]
		if argument == "--gpu":
			if index + 1 >= len(arguments):
				raise ValueError("--gpu requires a non-negative GPU number.")
			gpu_id = arguments[index + 1]
			index += 2
		elif argument.startswith("--gpu="):
			gpu_id = argument.partition("=")[2]
			index += 1
		else:
			remaining_arguments.append(argument)
			index += 1

	if gpu_id is not None:
		if not gpu_id.isascii() or not gpu_id.isdecimal():
			raise ValueError("--gpu must be a non-negative GPU number.")
		os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))

	return remaining_arguments
