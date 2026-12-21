from __future__ import annotations

import gc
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


def describe_device() -> str:
	import torch

	selector = os.getenv("CUDA_VISIBLE_DEVICES")
	if not torch.cuda.is_available():
		return f"CPU (CUDA unavailable; CUDA_VISIBLE_DEVICES={selector or 'all'})"

	device_index = torch.cuda.current_device()
	description = f"cuda:{device_index} ({torch.cuda.get_device_name(device_index)})"
	if selector:
		description += f" [CUDA_VISIBLE_DEVICES={selector}]"
	return description


def clear_cuda_cache() -> None:
	import torch

	gc.collect()
	if torch.cuda.is_available():
		torch.cuda.empty_cache()
