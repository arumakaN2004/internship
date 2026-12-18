from __future__ import annotations

import argparse
import json
from pathlib import Path

from .search_papers import (
	DEFAULT_QUERY_MODEL,
	load_queries_from_jsonl,
	transform_queries_with_llm,
)


def main(argv: list[str] | None = None) -> None:
	project_root = Path(__file__).resolve().parents[2]
	parser = argparse.ArgumentParser(
		description="Transform questions into concise arXiv search queries."
	)
	parser.add_argument(
		"--questions",
		type=Path,
		default=project_root / "data" / "questions.jsonl",
		help="Input JSONL containing question, query, or text fields.",
	)
	parser.add_argument(
		"--output",
		type=Path,
		default=project_root / "data" / "transformed_queries.jsonl",
		help="Output JSONL containing question, question_index, and transformed_query fields.",
	)
	parser.add_argument(
		"--model-name",
		default=DEFAULT_QUERY_MODEL,
		help="Hugging Face model name or local vLLM model path.",
	)
	parser.add_argument("--max-new-tokens", type=int, default=32)
	parser.add_argument("--temperature", type=float, default=0.0)
	parser.add_argument("--max-model-len", type=int)
	parser.add_argument("--max-num-seqs", type=int)
	args = parser.parse_args(argv)

	if args.max_new_tokens < 1:
		parser.error("--max-new-tokens must be at least 1.")
	if args.temperature < 0:
		parser.error("--temperature must be non-negative.")
	if args.max_model_len is not None and args.max_model_len < 1:
		parser.error("--max-model-len must be at least 1.")
	if args.max_num_seqs is not None and args.max_num_seqs < 1:
		parser.error("--max-num-seqs must be at least 1.")

	questions = load_queries_from_jsonl(args.questions)
	records = []
	for index, question in enumerate(questions, start=1):
		print(f"Transforming question {index}/{len(questions)}.")
		transformed_query = transform_queries_with_llm(
			question,
			model_name=args.model_name,
			max_new_tokens=args.max_new_tokens,
			temperature=args.temperature,
			max_model_len=args.max_model_len,
			max_num_seqs=args.max_num_seqs,
		)
		records.append(
			{
				"question": question,
				"question_index": index,
				"transformed_query": transformed_query,
			}
		)

	args.output.parent.mkdir(parents=True, exist_ok=True)
	with args.output.open("w", encoding="utf-8") as f:
		for record in records:
			f.write(json.dumps(record, ensure_ascii=False) + "\n")
	print(f"Saved transformed queries to {args.output}.")


if __name__ == "__main__":
	main()
