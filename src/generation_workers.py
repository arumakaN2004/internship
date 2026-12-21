from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any


def _run_worker(stage: str, request: dict[str, Any]) -> Any:
	with tempfile.TemporaryDirectory(prefix="myrag-generation-") as directory:
		request_path = Path(directory) / "request.json"
		response_path = Path(directory) / "response.json"
		request_path.write_text(
			json.dumps(request, ensure_ascii=False),
			encoding="utf-8",
		)
		subprocess.run(
			[
				sys.executable,
				"-m",
				"src.generation_workers",
				"--stage",
				stage,
				"--request",
				str(request_path),
				"--response",
				str(response_path),
			],
			cwd=Path(__file__).resolve().parents[1],
			check=True,
		)
		return json.loads(response_path.read_text(encoding="utf-8"))


def transform_queries_in_subprocess(
	queries: list[str],
	*,
	model_name: str,
	max_new_tokens: int,
	temperature: float,
	max_model_len: int | None,
	max_num_seqs: int | None,
	gpu_memory_utilization: float | None,
) -> list[str]:
	if not queries:
		return []
	return _run_worker(
		"transform",
		{
			"queries": queries,
			"model_name": model_name,
			"max_new_tokens": max_new_tokens,
			"temperature": temperature,
			"max_model_len": max_model_len,
			"max_num_seqs": max_num_seqs,
			"gpu_memory_utilization": gpu_memory_utilization,
		},
	)


def generate_answers_in_subprocess(
	jobs: list[dict[str, Any]],
	*,
	model_name: str,
	temperature: float,
	max_new_tokens: int,
	max_input_tokens: int | None,
	max_model_len: int | None,
	max_num_seqs: int | None,
	gpu_memory_utilization: float | None,
	output_path: Path,
) -> None:
	if not jobs:
		return
	if __package__:
		from .RAG_generator import RAGConfig
	else:
		from RAG_generator import RAGConfig

	config = RAGConfig(
		model_name=model_name,
		temperature=temperature,
		max_new_tokens=max_new_tokens,
		max_input_tokens=max_input_tokens,
		max_model_len=max_model_len,
		max_num_seqs=max_num_seqs,
		gpu_memory_utilization=gpu_memory_utilization,
	)
	_run_worker(
		"generate",
		{
			"jobs": jobs,
			"config": asdict(config),
			"output_path": str(output_path.resolve()),
		},
	)


def _run_transform_stage(request: dict[str, Any]) -> list[str]:
	if __package__:
		from .dataloader.search_papers import transform_queries_with_llm
	else:
		from dataloader.search_papers import transform_queries_with_llm

	return [
		transform_queries_with_llm(
			query,
			model_name=request["model_name"],
			max_new_tokens=request["max_new_tokens"],
			temperature=request["temperature"],
			max_model_len=request["max_model_len"],
			max_num_seqs=request["max_num_seqs"],
			gpu_memory_utilization=request["gpu_memory_utilization"],
		)
		for query in request["queries"]
	]


def _run_generate_stage(request: dict[str, Any]) -> dict[str, bool]:
	if __package__:
		from .RAG_generator import RAGConfig, RAGGenerator
		from .RAG_generator_API import save_response
	else:
		from RAG_generator import RAGConfig, RAGGenerator
		from RAG_generator_API import save_response

	generator = RAGGenerator(RAGConfig(**request["config"]))
	output_path = Path(request["output_path"])
	for job in request["jobs"]:
		response = generator.generate(job["question"], job["chunks"])
		save_response(job["question"], response, output_path)
		print(f"answer: {response.answer}")
		print(job["completion_message"])
	return {"completed": True}


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--stage", choices=("transform", "generate"), required=True)
	parser.add_argument("--request", type=Path, required=True)
	parser.add_argument("--response", type=Path, required=True)
	args = parser.parse_args()
	request = json.loads(args.request.read_text(encoding="utf-8"))
	if args.stage == "transform":
		response = _run_transform_stage(request)
	else:
		response = _run_generate_stage(request)
	args.response.write_text(
		json.dumps(response, ensure_ascii=False),
		encoding="utf-8",
	)


if __name__ == "__main__":
	main()
