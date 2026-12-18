from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Iterator, Literal

import torch
from vllm import LLM, SamplingParams


@dataclass(frozen=True)
class QAGenerationConfig:
	model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
	tensor_parallel_size: int = 1
	gpu_memory_utilization: float = 0.90
	quantization: Literal["awq"] | None = None
	num_questions: int = 1
	max_model_len: int | None = 4096
	max_input_length: int = 1024
	max_new_tokens: int = 192
	temperature: float = 0.7
	seed: int = 42
	log_every: int = 100
	gpu_ids: str = "0"
	batch_size: int = 8


class QAGenerator:
	"""Generate context-grounded question-answer pairs with vLLM."""

	def __init__(self, cfg: QAGenerationConfig) -> None:
		self.cfg = cfg
		if cfg.max_input_length < 1:
			raise ValueError("max_input_length must be at least 1")
		if cfg.quantization not in {None, "awq"}:
			raise ValueError("quantization must be None or 'awq'")
		os.environ["CUDA_VISIBLE_DEVICES"] = cfg.gpu_ids
		if torch.cuda.is_available():
			device_count = min(cfg.tensor_parallel_size, torch.cuda.device_count())
			device_names = [
				torch.cuda.get_device_name(index)
				for index in range(device_count)
			]
			print(f"[INFO] Using Device: {', '.join(device_names)}")
		else:
			print("[INFO] Using Device: CPU")

		llm_kwargs = {
			"model": cfg.model_name,
			"tensor_parallel_size": cfg.tensor_parallel_size,
			"gpu_memory_utilization": cfg.gpu_memory_utilization,
			"seed": cfg.seed,
		}
		if cfg.max_model_len is not None:
			llm_kwargs["max_model_len"] = cfg.max_model_len
		if cfg.quantization == "awq":
			llm_kwargs["quantization"] = "awq"

		self.model = LLM(**llm_kwargs)
		self.tokenizer = self.model.get_tokenizer()
		self.sampling_params = SamplingParams(
			temperature=cfg.temperature,
			top_p=0.95,
			max_tokens=cfg.max_new_tokens,
			seed=cfg.seed,
		)
		self.last_prompt = ""
		self.last_response = ""
		self._generation_count = 0

	@staticmethod
	def build_prompt(context: str, num_questions: int) -> str:
		return (
			"You are an annotator creating study data from textbook text. "
			"Using only the passage below as evidence, generate important factual questions and answers that can be directly verified from the passage.\n"
			"Requirements:\n"
			"- Write all questions and answers in English, even if the passage is in another language.\n"
			"- Keep answers concise and faithful to the passage. Quote or paraphrase the passage without adding information.\n"
			"- Do not use external knowledge or speculation.\n"
			f"- Generate exactly {num_questions} question-and-answer object(s). Return only JSON with no explanation.\n"
			'- Use this exact format: {"items": [{"question": "Question", "answer": "Answer"}]}.\n\n'
			f"Passage:\n{context}\n\nOutput JSON:"
		)

	@staticmethod
	def _extract_json_payloads(text: str) -> Iterator[dict]:
		text = text.strip()
		candidates = [text]

		fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
		if fenced:
			candidates.append(fenced.group(1).strip())

		array_match = re.search(r"\[.*\]", text, flags=re.DOTALL)
		if array_match:
			candidates.append('{"items": ' + array_match.group(0).strip() + "}")

		for candidate in candidates:
			try:
				value = json.loads(candidate)
				if isinstance(value, list):
					value = {"items": value}
				if isinstance(value, dict):
					yielded = dict(value)
					if isinstance(yielded.get("question"), str) and isinstance(yielded.get("answer"), str):
						yielded = {"items": [yielded]}
					if isinstance(yielded.get("items"), list):
						yield yielded
			except json.JSONDecodeError:
				continue

	def _chat_completion(self, prompt: str) -> str:
		outputs = self.model.generate(prompt, self.sampling_params, use_tqdm=False)
		if not outputs:
			return ""
		return outputs[0].outputs[0].text

	def _chat_completion_batch(self, prompts: list[str]) -> list[str]:
		if not prompts:
			return []
		outputs = self.model.generate(prompts, self.sampling_params, use_tqdm=False)
		return [output.outputs[0].text if output.outputs else "" for output in outputs]

	def _prompt_token_count(self, prompt: str) -> int:
		return len(self.tokenizer.encode(prompt))

	def generate_for_context(self, context: str) -> list[dict[str, str]]:
		context = re.sub(r"\s+", " ", context).strip()
		if not context:
			return []

		prompt = self.build_prompt(context, self.cfg.num_questions)
		token_count = self._prompt_token_count(prompt)
		if token_count > self.cfg.max_input_length:
			print(
				f"[WARN] Skipping context: prompt has {token_count} tokens, "
				f"exceeding --max-input-length ({self.cfg.max_input_length})."
			)
			return []

		self.last_prompt = prompt
		result = self._chat_completion(prompt)
		self.last_response = result
		self._generation_count += 1

		if self.cfg.log_every > 0 and self._generation_count % self.cfg.log_every == 0:
			print(f"[LLM] generation #{self._generation_count}")
			print("[LLM] Prompt:")
			print(self.last_prompt)
			print("[LLM] Response:")
			print(self.last_response)

		# 生成結果からQAペアを抽出
		extracted_pairs = []
		for payload in self._extract_json_payloads(result):
			if "items" in payload:
				for item in payload["items"]:
					question = item.get("question")
					answer = item.get("answer")
					if isinstance(question, str) and isinstance(answer, str):
						extracted_pairs.append({"question": question, "answer": answer})

		return extracted_pairs

	def generate_for_contexts(self, contexts: list[str]) -> list[list[dict[str, str]]]:
		prompts: list[str] = []
		valid_indexes: list[int] = []

		for index, context in enumerate(contexts):
			context = re.sub(r"\s+", " ", context).strip()
			if not context:
				continue
			prompt = self.build_prompt(context, self.cfg.num_questions)
			token_count = self._prompt_token_count(prompt)
			if token_count > self.cfg.max_input_length:
				print(
					f"[WARN] Skipping context at batch index {index}: prompt has "
					f"{token_count} tokens, exceeding --max-input-length "
					f"({self.cfg.max_input_length})."
				)
				continue
			valid_indexes.append(index)
			prompts.append(prompt)

		results: list[list[dict[str, str]]] = [[] for _ in contexts]
		responses = self._chat_completion_batch(prompts)

		for prompt, response, context_index in zip(prompts, responses, valid_indexes):
			self.last_prompt = prompt
			self.last_response = response
			self._generation_count += 1

			if self.cfg.log_every > 0 and self._generation_count % self.cfg.log_every == 0:
				print(f"[LLM] generation #{self._generation_count}")
				print("[LLM] Prompt:")
				print(self.last_prompt)
				print("[LLM] Response:")
				print(self.last_response)

			extracted_pairs: list[dict[str, str]] = []
			for payload in self._extract_json_payloads(response):
				for item in payload.get("items", []):
					question = item.get("question")
					answer = item.get("answer")
					if isinstance(question, str) and isinstance(answer, str):
						extracted_pairs.append({"question": question, "answer": answer})
			results[context_index] = extracted_pairs

		return results


def iter_jsonl(path: Path) -> Iterator[dict]:
	with path.open("r", encoding="utf-8") as f:
		for line_number, line in enumerate(f, start=1):
			line = line.strip()
			if not line:
				continue
			try:
				record = json.loads(line)
			except json.JSONDecodeError as exc:
				raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
			if isinstance(record, dict):
				yield record


def _iter_chunks_from(input_jsonl: Path, start_chunk: int) -> Iterator[dict]:
	if start_chunk < 0:
		raise ValueError("--start-chunk must be non-negative")
	yield from islice(iter_jsonl(input_jsonl), start_chunk, None)


def _load_existing_qa_indexes(output_jsonl: Path) -> tuple[dict[str, set[int]], set[str]]:
	existing_qa_indexes: dict[str, set[int]] = {}
	nodes_without_qa_id: set[str] = set()
	if output_jsonl.exists():
		for output_record in iter_jsonl(output_jsonl):
			node_id = str(output_record.get("node_id"))
			qa_id = output_record.get("qa_id")
			prefix = f"{node_id}_qa_"
			if isinstance(qa_id, str) and qa_id.startswith(prefix):
				try:
					qa_index = int(qa_id[len(prefix):])
				except ValueError:
					nodes_without_qa_id.add(node_id)
				else:
					existing_qa_indexes.setdefault(node_id, set()).add(qa_index)
			else:
				nodes_without_qa_id.add(node_id)
	return existing_qa_indexes, nodes_without_qa_id


def count_planned_pairs(
	input_jsonl: Path,
	output_jsonl: Path,
	num_questions: int,
	start_chunk: int = 0,
) -> int:
	existing_qa_indexes, nodes_without_qa_id = _load_existing_qa_indexes(output_jsonl)
	planned_count = 0
	scheduled_node_ids = set(nodes_without_qa_id)

	for record in _iter_chunks_from(input_jsonl, start_chunk):
		node_id = str(record.get("node_id"))
		if node_id in scheduled_node_ids:
			continue
		missing_indexes = [
			index for index in range(num_questions)
			if index not in existing_qa_indexes.get(node_id, set())
		]
		if not missing_indexes:
			continue

		scheduled_node_ids.add(node_id)
		context = re.sub(r"\s+", " ", str(record.get("text", ""))).strip()
		if context:
			planned_count += len(missing_indexes)

	return planned_count


def process_nodes(
	input_jsonl: Path,
	output_jsonl: Path,
	generator: QAGenerator,
	batch_size: int = 8,
	start_chunk: int = 0,
) -> int:
	"""Generate missing QA records with vLLM batch inference."""
	output_jsonl.parent.mkdir(parents=True, exist_ok=True)

	existing_qa_indexes, nodes_without_qa_id = _load_existing_qa_indexes(output_jsonl)

	generated_count = 0
	chunk_index = 0
	if output_jsonl.exists() and output_jsonl.stat().st_size > 0:
		with output_jsonl.open("rb") as f_out:
			f_out.seek(-1, os.SEEK_END)
			needs_separator = f_out.read(1) != b"\n"
	else:
		needs_separator = False

	with output_jsonl.open("a", encoding="utf-8") as f_out:
		if needs_separator:
			f_out.write("\n")

		batch_records: list[dict] = []
		scheduled_node_ids: set[str] = set(nodes_without_qa_id)

		for record in _iter_chunks_from(input_jsonl, start_chunk):
			node_id = str(record.get("node_id"))
			if node_id in scheduled_node_ids:
				continue
			existing_indexes = existing_qa_indexes.get(node_id, set())
			missing_indexes = [
				index for index in range(generator.cfg.num_questions)
				if index not in existing_indexes
			]
			if not missing_indexes:
				continue

			batch_records.append(record)
			scheduled_node_ids.add(node_id)
			if len(batch_records) < batch_size:
				continue

			chunk_index += len(batch_records)
			contexts = [str(record.get("text", "")).strip() for record in batch_records]
			batch_pairs = generator.generate_for_contexts(contexts)
			for record, pairs in zip(batch_records, batch_pairs):
				node_id = str(record.get("node_id"))
				missing_indexes = [
					index for index in range(generator.cfg.num_questions)
					if index not in existing_qa_indexes.get(node_id, set())
				]
				context = str(record.get("text", "")).strip()
				for qa_index, pair in zip(missing_indexes, pairs):
					output_record = {
						"doc_id": record.get("doc_id"),
						"node_id": record.get("node_id"),
						"source_pdf": record.get("source_pdf"),
						"context": context,
						"question": pair["question"],
						"answer": pair["answer"],
						"qa_id": f"{record.get('node_id', 'node')}_qa_{qa_index:04d}",
					}
					f_out.write(json.dumps(output_record, ensure_ascii=False) + "\n")
					generated_count += 1
					existing_qa_indexes.setdefault(node_id, set()).add(qa_index)

			if chunk_index % 100 == 0:
				print(f"[INFO] chunk {chunk_index}: generated batch QA pairs")
			batch_records = []

		if batch_records:
			chunk_index += len(batch_records)
			contexts = [str(record.get("text", "")).strip() for record in batch_records]
			batch_pairs = generator.generate_for_contexts(contexts)
			for record, pairs in zip(batch_records, batch_pairs):
				node_id = str(record.get("node_id"))
				missing_indexes = [
					index for index in range(generator.cfg.num_questions)
					if index not in existing_qa_indexes.get(node_id, set())
				]
				context = str(record.get("text", "")).strip()
				for qa_index, pair in zip(missing_indexes, pairs):
					output_record = {
						"doc_id": record.get("doc_id"),
						"node_id": record.get("node_id"),
						"source_pdf": record.get("source_pdf"),
						"context": context,
						"question": pair["question"],
						"answer": pair["answer"],
						"qa_id": f"{record.get('node_id', 'node')}_qa_{qa_index:04d}",
					}
					f_out.write(json.dumps(output_record, ensure_ascii=False) + "\n")
					generated_count += 1
					existing_qa_indexes.setdefault(node_id, set()).add(qa_index)

	return generated_count


def parse_args() -> argparse.Namespace:
	project_root = Path(__file__).resolve().parents[1]
	default_input = project_root / "data" / "chunks" / "nodes" / "all_nodes.jsonl"
	output_dir = (Path(__file__).resolve().parent / ".." / "data").resolve()
	default_output = output_dir / "QA.jsonl"

	parser = argparse.ArgumentParser(
		description="Generate question-answer pairs from semantically split textbook nodes."
	)
	parser.add_argument("--input", type=Path, default=default_input)
	parser.add_argument("--output", type=Path, default=default_output)
	parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
	parser.add_argument("--tensor-parallel-size", type=int, default=1)
	parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
	parser.add_argument(
		"--quantization",
		choices=["awq"],
		help="Load an AWQ-quantized model with vLLM (requires an AWQ checkpoint).",
	)
	parser.add_argument("--num-questions", type=int, default=1)
	parser.add_argument("--max-model-len", type=int, default=4096)
	parser.add_argument(
		"--max-input-length",
		type=int,
		default=1024,
		help="Maximum number of tokens in each complete prompt sent to the language model.",
	)
	parser.add_argument("--max-new-tokens", type=int, default=192)
	parser.add_argument("--temperature", type=float, default=0.7)
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--log-every", type=int, default=100)
	parser.add_argument("--gpu-ids", default="1", help="Comma-separated GPU IDs visible to vLLM")
	parser.add_argument("--batch-size", type=int, default=8)
	parser.add_argument(
		"--start-chunk",
		type=int,
		default=0,
		help="Zero-based input JSONL chunk index to start processing from.",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	if args.num_questions < 1:
		raise ValueError("--num-questions must be at least 1")
	if args.batch_size < 1:
		raise ValueError("--batch-size must be at least 1")
	if args.max_input_length < 1:
		raise ValueError("--max-input-length must be at least 1")
	if args.start_chunk < 0:
		raise ValueError("--start-chunk must be non-negative")

	cfg = QAGenerationConfig(
		model_name=args.model_name,
		tensor_parallel_size=args.tensor_parallel_size,
		gpu_memory_utilization=args.gpu_memory_utilization,
		quantization=args.quantization,
		num_questions=args.num_questions,
		max_model_len=args.max_model_len,
		max_input_length=args.max_input_length,
		max_new_tokens=args.max_new_tokens,
		temperature=args.temperature,
		seed=args.seed,
		log_every=args.log_every,
		gpu_ids=args.gpu_ids,
		batch_size=args.batch_size,
	)
	planned_count = count_planned_pairs(
		args.input,
		args.output,
		args.num_questions,
		start_chunk=args.start_chunk,
	)
	print(f"[INFO] 生成予定のQAペア数: {planned_count}")
	generator = QAGenerator(cfg)
	count = process_nodes(
		args.input,
		args.output,
		generator,
		args.batch_size,
		start_chunk=args.start_chunk,
	)
	print(f"[DONE] Wrote {count} QA pairs to: {args.output}")


if __name__ == "__main__":
	main()
