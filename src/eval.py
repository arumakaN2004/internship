from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .metric import (
	calculate_answer_relevance,
	calculate_context_relevance,
	calculate_faithfulness,
)


def _record_contexts(record: Mapping[str, Any], location: str) -> list[str]:
	for field in ("retrieved_contexts", "contexts", "context", "chunks"):
		if field not in record or record[field] is None:
			continue

		value = record[field]
		items: Sequence[Any] = value if isinstance(value, list) else [value]
		contexts: list[str] = []
		for index, item in enumerate(items):
			if isinstance(item, Mapping):
				item = item.get("text", item.get("full_text"))
			if not isinstance(item, str):
				raise ValueError(
					f"{location}: {field}[{index}] must be a string or contain text/full_text."
				)
			if item.strip():
				contexts.append(item.strip())
		if contexts:
			return contexts
	return []


def _load_record(line: str, location: str) -> dict[str, Any]:
	try:
		record = json.loads(line)
	except json.JSONDecodeError as exc:
		raise ValueError(f"{location}: invalid JSON: {exc.msg}") from exc
	if not isinstance(record, dict):
		raise ValueError(f"{location}: each JSONL record must be an object.")
	for field in ("question", "answer"):
		if not isinstance(record.get(field), str) or not record[field].strip():
			raise ValueError(f"{location}: {field} must be a non-empty string.")
	return record


async def evaluate_result_directory(
	input_dir: Path,
	output_path: Path,
	*,
	llm: Any,
	embeddings: Any,
) -> dict[str, dict[str, float | int | None]]:
	if not input_dir.is_dir():
		raise NotADirectoryError(f"Result directory does not exist: {input_dir}")

	output_resolved = output_path.resolve()
	all_jsonl_files = sorted(input_dir.glob("*.jsonl"))
	output_is_input = any(path.resolve() == output_resolved for path in all_jsonl_files)
	if output_is_input:
		with output_path.open(encoding="utf-8") as existing_output:
			first_record = next(
				(line for line in existing_output if line.strip()),
				"",
			)
		try:
			existing_record = json.loads(first_record) if first_record else {}
		except json.JSONDecodeError:
			existing_record = {}
		if not (
			isinstance(existing_record, dict)
			and "metrics" in existing_record
			and "source_file" in existing_record
		):
			raise ValueError(
				f"Output path must not overwrite an input QA file: {output_path}"
			)
	input_files = [
		path for path in all_jsonl_files if path.resolve() != output_resolved
	]
	if not input_files:
		raise FileNotFoundError(f"No input JSONL files found in {input_dir}")

	score_values: dict[str, list[float]] = {
		"faithfulness": [],
		"answer_relevance": [],
		"context_relevance": [],
	}
	output_path.parent.mkdir(parents=True, exist_ok=True)
	with output_path.open("w", encoding="utf-8") as output_file:
		for input_path in input_files:
			with input_path.open(encoding="utf-8") as input_file:
				for line_number, line in enumerate(input_file, start=1):
					if not line.strip():
						continue
					location = f"{input_path}:{line_number}"
					record = _load_record(line, location)
					question = record["question"]
					answer = record["answer"]
					contexts = _record_contexts(record, location)

					answer_relevance = await calculate_answer_relevance(
						question,
						answer,
						llm=llm,
						embeddings=embeddings,
					)
					metrics: dict[str, float | None] = {
						"faithfulness": None,
						"answer_relevance": answer_relevance,
						"context_relevance": None,
					}
					score_values["answer_relevance"].append(answer_relevance)

					if contexts:
						faithfulness = await calculate_faithfulness(
							question,
							answer,
							contexts,
							llm=llm,
						)
						context_relevance = await calculate_context_relevance(
							question,
							contexts,
							llm=llm,
						)
						metrics["faithfulness"] = faithfulness
						metrics["context_relevance"] = context_relevance
						score_values["faithfulness"].append(faithfulness)
						score_values["context_relevance"].append(context_relevance)

					output_file.write(
						json.dumps(
							{
								**record,
								"metrics": metrics,
								"source_file": input_path.name,
								"source_line": line_number,
							},
							ensure_ascii=False,
						)
						+ "\n"
					)

	return {
		name: {
			"count": len(values),
			"mean": sum(values) / len(values) if values else None,
		}
		for name, values in score_values.items()
	}


def _create_ragas_clients(
	api_key: str | None,
	base_url: str | None,
	llm_model: str,
	embedding_model: str,
) -> tuple[Any, Any]:
	if not api_key:
		raise ValueError("Set OPENAI_API_KEY or pass --api-key to run evaluation.")

	from openai import AsyncOpenAI
	from ragas.embeddings.base import embedding_factory
	from ragas.llms import llm_factory

	client_args: dict[str, str] = {"api_key": api_key}
	if base_url:
		client_args["base_url"] = base_url
	client = AsyncOpenAI(**client_args)
	return (
		llm_factory(llm_model, client=client),
		embedding_factory("openai", model=embedding_model, client=client),
	)


def parse_args() -> argparse.Namespace:
	project_root = Path(__file__).resolve().parents[1]
	parser = argparse.ArgumentParser(
		description="Calculate Ragas metrics for QA JSONL files in a generate_result directory."
	)
	parser.add_argument("--input-dir", type=Path, default=project_root / "generate_result")
	parser.add_argument(
		"--output",
		type=Path,
		default=project_root / "generate_result" / "metrics.jsonl",
		help="JSONL file for per-record metric scores.",
	)
	parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
	parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
	parser.add_argument("--llm-model", default="gpt-4o-mini")
	parser.add_argument("--embedding-model", default="text-embedding-3-small")
	return parser.parse_args()


async def _run(args: argparse.Namespace) -> None:
	llm, embeddings = _create_ragas_clients(
		args.api_key,
		args.base_url,
		args.llm_model,
		args.embedding_model,
	)
	summary = await evaluate_result_directory(
		args.input_dir,
		args.output,
		llm=llm,
		embeddings=embeddings,
	)
	print(f"Per-record scores: {args.output}")
	for name, values in summary.items():
		mean = values["mean"]
		if mean is None:
			print(f"{name}: not evaluated (no records with contexts)")
		else:
			print(f"{name}: mean={mean:.4f}, n={values['count']}")


def main() -> None:
	asyncio.run(_run(parse_args()))


if __name__ == "__main__":
	main()