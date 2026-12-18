from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from vllm import LLM


DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"


@lru_cache(maxsize=1)
def load_vllm_model(
	model_name: str,
	max_model_len: int | None = None,
	max_num_seqs: int | None = None,
	gpu_memory_utilization: float | None = None,
) -> tuple[LLM, type]:
	try:
		from vllm import LLM, SamplingParams
	except ImportError as exc:
		raise RuntimeError(
			"vLLM is required for local generation. Install the project dependencies."
		) from exc

	llm_kwargs: dict[str, str | int | float] = {"model": model_name}
	if max_model_len is not None:
		llm_kwargs["max_model_len"] = max_model_len
	if max_num_seqs is not None:
		llm_kwargs["max_num_seqs"] = max_num_seqs
	if gpu_memory_utilization is not None:
		llm_kwargs["gpu_memory_utilization"] = gpu_memory_utilization
	return LLM(**llm_kwargs), SamplingParams
