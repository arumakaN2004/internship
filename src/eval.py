from __future__ import annotations

import argparse
import asyncio
import gc
import ipaddress
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from collections.abc import Mapping, Sequence
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

from instructor.v2.core.errors import IncompleteOutputException

try:
	from .gpu import configure_gpu_argument
	from .vllm_model import DEFAULT_MODEL_NAME
except ImportError:
	from gpu import configure_gpu_argument
	from vllm_model import DEFAULT_MODEL_NAME


LOCAL_BASE_URL = "http://localhost:8000/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_LLM_MODEL = "openai/gpt-4o-mini"
DEFAULT_OPENROUTER_EMBEDDING_MODEL = "openai/text-embedding-3-small"
DEFAULT_LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM_MAX_OUTPUT_TOKENS = 4096
DEFAULT_LLM_MAX_MODEL_LEN = 32768
LLM_OUTPUT_TOKEN_RESERVE = 512


@lru_cache(maxsize=32)
def _tokenizer_encoding(model_name: str) -> Any:
	import tiktoken

	try:
		return tiktoken.encoding_for_model(model_name.rsplit("/", 1)[-1])
	except KeyError:
		return tiktoken.get_encoding("cl100k_base")


def _estimate_text_tokens(texts: Sequence[str], model_name: str) -> int:
	encoding = _tokenizer_encoding(model_name)
	return sum(len(encoding.encode(text)) for text in texts)


class _LLMTokenUsage:
	def __init__(self) -> None:
		self.estimated_input_tokens = 0
		self.estimated_request_count = 0
		self.input_tokens = 0
		self.output_tokens = 0
		self.response_count = 0
		self.usage_response_count = 0

	def estimate_input(self, request: Mapping[str, Any]) -> int | None:
		model = request.get("model")
		messages = request.get("messages")
		if not isinstance(model, str) or not isinstance(messages, Sequence):
			return None

		encoding = _tokenizer_encoding(model)

		token_count = 3
		for message in messages:
			if not isinstance(message, Mapping):
				return None
			token_count += 3
			for value in message.values():
				if isinstance(value, str):
					token_count += len(encoding.encode(value))
				elif value is not None:
					token_count += len(
						encoding.encode(json.dumps(value, ensure_ascii=False))
					)
		return token_count

	def record(self, response: Any) -> None:
		self.response_count += 1
		usage = getattr(response, "usage", None)
		if usage is None:
			return

		def token_value(*names: str) -> int | None:
			for name in names:
				value = (
					usage.get(name)
					if isinstance(usage, Mapping)
					else getattr(usage, name, None)
				)
				if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
					return value
			return None

		input_tokens = token_value("prompt_tokens", "input_tokens")
		output_tokens = token_value("completion_tokens", "output_tokens")
		if input_tokens is None or output_tokens is None:
			return
		self.input_tokens += input_tokens
		self.output_tokens += output_tokens
		self.usage_response_count += 1


def _track_llm_token_usage(client: Any, usage: _LLMTokenUsage) -> None:
	completions = client.chat.completions
	original_create = completions.create

	@wraps(original_create)
	async def tracked_create(*args: Any, **kwargs: Any) -> Any:
		estimated_input_tokens = usage.estimate_input(kwargs)
		if estimated_input_tokens is None:
			print(
				"[USAGE] LLM phase request estimated_input_tokens=unavailable",
				flush=True,
			)
		else:
			usage.estimated_input_tokens += estimated_input_tokens
			usage.estimated_request_count += 1
			print(
				f"[USAGE] LLM phase request "
				f"estimated_input_tokens={estimated_input_tokens}",
				flush=True,
			)
		response = await original_create(*args, **kwargs)
		usage.record(response)
		return response

	completions.create = tracked_create


def _dynamic_llm_max_output_tokens(
	request: Mapping[str, Any],
	max_model_len: int,
) -> int:
	estimated_input_tokens = _LLMTokenUsage().estimate_input(request)
	if estimated_input_tokens is None:
		return DEFAULT_LLM_MAX_OUTPUT_TOKENS

	remaining_tokens = max_model_len - estimated_input_tokens - LLM_OUTPUT_TOKEN_RESERVE
	return max(
		1,
		min(DEFAULT_LLM_MAX_OUTPUT_TOKENS, remaining_tokens),
	)


def _set_default_llm_max_output_tokens(
	client: Any,
	max_model_len: int = DEFAULT_LLM_MAX_MODEL_LEN,
) -> None:
	completions = client.chat.completions
	original_create = completions.create

	@wraps(original_create)
	async def create_with_max_output_tokens(*args: Any, **kwargs: Any) -> Any:
		kwargs.setdefault(
			"max_tokens",
			_dynamic_llm_max_output_tokens(kwargs, max_model_len),
		)
		return await original_create(*args, **kwargs)

	completions.create = create_with_max_output_tokens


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


def _record_context_source_counts(
	record: Mapping[str, Any],
	location: str,
) -> dict[str, int]:
	counts = {
		"arxiv_api": 0,
		"citation_reference": 0,
		"unclassified": 0,
	}
	for field in ("retrieved_contexts", "contexts", "context", "chunks"):
		if field not in record or record[field] is None:
			continue

		value = record[field]
		items: Sequence[Any] = value if isinstance(value, list) else [value]
		for index, item in enumerate(items):
			source_type: Any = None
			if isinstance(item, Mapping):
				text = item.get("text", item.get("full_text"))
				if not isinstance(text, str):
					raise ValueError(
						f"{location}: {field}[{index}] must be a string or contain text/full_text."
					)
				source_type = item.get("source_type")
				if source_type is not None and not isinstance(source_type, str):
					raise ValueError(
						f"{location}: {field}[{index}].source_type must be a string."
					)
			elif isinstance(item, str):
				text = item
				if text.startswith("[source_type="):
					source_type = (
						text[len("[source_type="):]
						.split(";", 1)[0]
						.split("]", 1)[0]
					)
			else:
				raise ValueError(
					f"{location}: {field}[{index}] must be a string or contain text/full_text."
				)

			if not text.strip():
				continue
			if source_type == "arxiv_api_search_result":
				counts["arxiv_api"] += 1
			elif source_type == "citation_reference":
				counts["citation_reference"] += 1
			else:
				counts["unclassified"] += 1
		if any(counts.values()):
			return counts
	return counts


def _summarize_scores(
	score_values: Mapping[str, Sequence[float]],
) -> dict[str, dict[str, float | int | None]]:
	return {
		name: {
			"count": len(values),
			"mean": sum(values) / len(values) if values else None,
		}
		for name, values in score_values.items()
	}


def _summarize_context_sources(counts: Mapping[str, int]) -> dict[str, Any]:
	total = sum(counts.values())
	return {
		"total": total,
		**{
			name: {
				"count": count,
				"ratio": count / total if total else None,
			}
			for name, count in counts.items()
		},
	}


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


def _response_text(response: Any) -> str | None:
	choices = getattr(response, "choices", None)
	if choices is None and isinstance(response, Mapping):
		choices = response.get("choices")
	if choices:
		choice = choices[0]
		message = getattr(choice, "message", None)
		if message is None and isinstance(choice, Mapping):
			message = choice.get("message")
		content = getattr(message, "content", None)
		if content is None and isinstance(message, Mapping):
			content = message.get("content")
		if isinstance(content, str):
			return content

		text = getattr(choice, "text", None)
		if text is None and isinstance(choice, Mapping):
			text = choice.get("text")
		if isinstance(text, str):
			return text
	return None


def _print_incomplete_llm_output(
	exception: Any,
	location: str,
	metric: str,
) -> None:
	completions = []
	last_completion = getattr(exception, "last_completion", None)
	if last_completion is not None:
		completions.append(last_completion)

	for failed_attempt in getattr(exception, "failed_attempts", None) or []:
		completion = getattr(failed_attempt, "completion", None)
		if completion is not None:
			completions.append(completion)

	print(
		f"[LLM OUTPUT ERROR] location={location} metric={metric}",
		flush=True,
	)
	for index, completion in enumerate(completions, start=1):
		text = _response_text(completion)
		choice = (
			completion.choices[0]
			if getattr(completion, "choices", None)
			else None
		)
		finish_reason = getattr(choice, "finish_reason", None)
		if finish_reason is not None:
			print(
				f"[LLM OUTPUT] attempt={index} finish_reason={finish_reason}",
				flush=True,
			)
		else:
			print(f"[LLM OUTPUT] attempt={index}", flush=True)
		if text is not None:
			print(text, flush=True)
		else:
			print(repr(completion), flush=True)


def _count_non_empty_lines(path: Path) -> int:
	with path.open(encoding="utf-8") as input_file:
		return sum(1 for line in input_file if line.strip())


def _input_files(input_dir: Path, output_path: Path) -> list[Path]:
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
	return input_files


async def _evaluate_llm_phase(
	input_files: Sequence[Path],
	intermediate_path: Path,
	*,
	llm: Any,
	faithfulness_statement_batch_size: int = 10,
) -> None:
	try:
		from .metric import (
			calculate_context_relevance,
			calculate_faithfulness,
			generate_answer_relevance_questions,
		)
	except ImportError:
		from metric import (
			calculate_context_relevance,
			calculate_faithfulness,
			generate_answer_relevance_questions,
		)

	total_records = sum(_count_non_empty_lines(path) for path in input_files)
	processed_records = 0
	print(
		f"[INFO] LLM phase started: {len(input_files)} file(s), "
		f"{total_records} record(s)",
		flush=True,
	)
	with intermediate_path.open("w", encoding="utf-8") as intermediate_file:
		for file_index, input_path in enumerate(input_files, start=1):
			print(
				f"[INFO] LLM phase file {file_index}/{len(input_files)}: "
				f"{input_path.name}",
				flush=True,
			)
			with input_path.open(encoding="utf-8") as input_file:
				for line_number, line in enumerate(input_file, start=1):
					if not line.strip():
						continue
					location = f"{input_path}:{line_number}"
					record = _load_record(line, location)
					question = record["question"]
					answer = record["answer"]
					contexts = _record_contexts(record, location)
					context_source_counts = _record_context_source_counts(record, location)
					try:
						generated_questions, noncommittal_flags = (
							await generate_answer_relevance_questions(
								answer,
								llm=llm,
							)
						)
					except IncompleteOutputException as exc:
						_print_incomplete_llm_output(
							exc,
							location,
							"answer_relevance_question_generation",
						)
						raise
					metrics: dict[str, float | None] = {
						"faithfulness": None,
						"answer_relevance": None,
						"context_relevance": None,
					}
					if contexts:
						try:
							metrics["faithfulness"] = await calculate_faithfulness(
								question,
								answer,
								contexts,
								llm=llm,
								statement_batch_size=faithfulness_statement_batch_size,
							)
						except IncompleteOutputException as exc:
							_print_incomplete_llm_output(
								exc,
								location,
								"faithfulness",
							)
							raise
						try:
							metrics["context_relevance"] = await calculate_context_relevance(
								question,
								contexts,
								llm=llm,
							)
						except IncompleteOutputException as exc:
							_print_incomplete_llm_output(
								exc,
								location,
								"context_relevance",
							)
							raise

					intermediate_file.write(
						json.dumps(
							{
								"record": record,
								"source_file": input_path.name,
								"source_line": line_number,
								"metrics": metrics,
								"context_sources": context_source_counts,
								"generated_questions": generated_questions,
								"noncommittal_flags": noncommittal_flags,
							},
							ensure_ascii=False,
						)
						+ "\n"
					)
					processed_records += 1
					print(
						f"[DONE] LLM phase record {processed_records}/{total_records}: "
						f"{input_path.name}:{line_number}",
						flush=True,
					)
	print(
		f"[DONE] LLM phase completed: {processed_records}/{total_records} record(s)",
		flush=True,
	)


async def _evaluate_embedding_phase(
	intermediate_path: Path,
	output_path: Path,
	*,
	embeddings: Any,
	embedding_model: str,
) -> dict[str, Any]:
	try:
		from .metric import calculate_answer_relevance_from_questions
	except ImportError:
		from metric import calculate_answer_relevance_from_questions

	score_values: dict[str, list[float]] = {
		"faithfulness": [],
		"answer_relevance": [],
		"context_relevance": [],
	}
	file_score_values: dict[str, dict[str, list[float]]] = {}
	file_context_sources: dict[str, dict[str, int]] = {}
	context_source_totals = {
		"arxiv_api": 0,
		"citation_reference": 0,
		"unclassified": 0,
	}
	total_records = _count_non_empty_lines(intermediate_path)
	processed_records = 0
	estimated_input_tokens = 0
	output_path.parent.mkdir(parents=True, exist_ok=True)
	print(
		f"[INFO] Embedding phase started: {total_records} record(s), "
		f"output={output_path}",
		flush=True,
	)
	with output_path.open("w", encoding="utf-8") as output_file:
		with intermediate_path.open(encoding="utf-8") as intermediate_file:
			for line in intermediate_file:
				if not line.strip():
					continue
				item = json.loads(line)
				record = item["record"]
				metrics = item["metrics"]
				generated_questions = item["generated_questions"]
				source_file = item["source_file"]
				context_sources = item.get(
					"context_sources",
					{"arxiv_api": 0, "citation_reference": 0, "unclassified": 0},
				)
				context_count = sum(context_sources.values())
				for source_name in context_source_totals:
					context_source_totals[source_name] += context_sources.get(
						source_name,
						0,
					)
				file_context_counts = file_context_sources.setdefault(
					source_file,
					{"arxiv_api": 0, "citation_reference": 0, "unclassified": 0},
				)
				for source_name in file_context_counts:
					file_context_counts[source_name] += context_sources.get(
						source_name,
						0,
					)
				file_values = file_score_values.setdefault(
					source_file,
					{name: [] for name in score_values},
				)
				for source_name in (
					"arxiv_api",
					"citation_reference",
					"unclassified",
				):
					ratio_metric = f"context_source_{source_name}_ratio"
					metrics[ratio_metric] = (
						context_sources.get(source_name, 0) / context_count
						if context_count
						else None
					)
				if generated_questions:
					input_batches = ([record["question"]], generated_questions)
					for input_batch in input_batches:
						batch_tokens = _estimate_text_tokens(
							input_batch,
							embedding_model,
						)
						estimated_input_tokens += batch_tokens
						print(
							"[USAGE] Embedding phase request "
							f"estimated_input_tokens={batch_tokens}",
							flush=True,
						)
				answer_relevance = await calculate_answer_relevance_from_questions(
					record["question"],
					generated_questions,
					item["noncommittal_flags"],
					embeddings=embeddings,
				)
				metrics["answer_relevance"] = answer_relevance
				score_values["answer_relevance"].append(answer_relevance)
				file_values["answer_relevance"].append(answer_relevance)
				for name in ("faithfulness", "context_relevance"):
					if metrics[name] is not None:
						score_values[name].append(metrics[name])
						file_values[name].append(metrics[name])
				for source_name in (
					"arxiv_api",
					"citation_reference",
					"unclassified",
				):
					ratio = metrics[f"context_source_{source_name}_ratio"]
					if ratio is not None:
						score_values.setdefault(
							f"context_source_{source_name}_ratio",
							[],
						).append(ratio)
						file_values.setdefault(
							f"context_source_{source_name}_ratio",
							[],
						).append(ratio)

				output_file.write(
					json.dumps(
						{
							**record,
							"metrics": metrics,
							"context_sources": context_sources,
							"source_file": item["source_file"],
							"source_line": item["source_line"],
						},
						ensure_ascii=False,
					)
					+ "\n"
				)
				processed_records += 1
				print(
					f"[DONE] Embedding phase record {processed_records}/{total_records}: "
					f"{item['source_file']}:{item['source_line']}",
					flush=True,
				)

	print(
		f"[DONE] Embedding phase completed: {processed_records}/{total_records} "
		f"record(s), output={output_path}",
		flush=True,
	)
	print(
		f"[USAGE] Embedding phase model={embedding_model} "
		f"estimated_input_tokens={estimated_input_tokens} "
		"output_tokens=not_applicable",
		flush=True,
	)

	file_summaries = {
		source_file: {
			"metrics": _summarize_scores(values),
			"context_sources": _summarize_context_sources(
				file_context_sources[source_file],
			),
		}
		for source_file, values in file_score_values.items()
	}
	summary = {
		**_summarize_scores(score_values),
		"context_sources": _summarize_context_sources(context_source_totals),
		"files": file_summaries,
	}
	with output_path.open("a", encoding="utf-8") as output_file:
		output_file.write(
			json.dumps(
				{"summary": summary},
				ensure_ascii=False,
			)
			+ "\n"
		)
	return summary


def _create_ragas_llm(
	api_key: str | None,
	base_url: str | None,
	llm_model: str,
	*,
	provider: str = "openrouter",
	max_retries: int = 2,
	max_model_len: int = DEFAULT_LLM_MAX_MODEL_LEN,
	usage: _LLMTokenUsage | None = None,
) -> Any:
	if provider not in ("openrouter", "local"):
		raise ValueError(f"Unsupported provider: {provider}")
	if provider == "openrouter" and not api_key:
		raise ValueError("Set OPENROUTER_API_KEY or pass --api-key to run evaluation.")

	from openai import AsyncOpenAI
	from ragas.llms import llm_factory

	client_args: dict[str, Any] = {
		"api_key": api_key if api_key else "EMPTY",
		"max_retries": max_retries,
	}
	if provider == "openrouter":
		client_args["base_url"] = base_url or OPENROUTER_BASE_URL
		headers = _openrouter_default_headers()
		if headers:
			client_args["default_headers"] = headers
	else:
		client_args["base_url"] = base_url or LOCAL_BASE_URL
	client = AsyncOpenAI(**client_args)
	_set_default_llm_max_output_tokens(client, max_model_len)

	if usage is not None:
		_track_llm_token_usage(client, usage)
	return llm_factory(llm_model, client=client)


def _log_llm_token_usage(model: str, usage: _LLMTokenUsage) -> None:
	input_tokens: int | str = (
		usage.input_tokens if usage.usage_response_count else "unavailable"
	)
	output_tokens: int | str = (
		usage.output_tokens if usage.usage_response_count else "unavailable"
	)
	print(
		f"[USAGE] LLM phase model={model} responses={usage.response_count} "
		f"responses_with_usage={usage.usage_response_count} "
		f"estimated_requests={usage.estimated_request_count} "
		f"estimated_input_tokens={usage.estimated_input_tokens} "
		f"input_tokens={input_tokens} output_tokens={output_tokens}",
		flush=True,
	)


def _create_ragas_embeddings(
	api_key: str | None,
	base_url: str | None,
	embedding_model: str,
	*,
	provider: str = "openrouter",
	max_retries: int = 2,
) -> Any:
	if provider not in ("openrouter", "local"):
		raise ValueError(f"Unsupported provider: {provider}")
	if provider == "openrouter" and not api_key:
		raise ValueError("Set OPENROUTER_API_KEY or pass --api-key to run evaluation.")

	from ragas.embeddings.base import embedding_factory

	if provider == "local":
		return embedding_factory("huggingface", model=embedding_model)

	from openai import AsyncOpenAI

	client_args: dict[str, Any] = {
		"api_key": api_key,
		"max_retries": max_retries,
	}
	client_args["base_url"] = base_url or OPENROUTER_BASE_URL
	headers = _openrouter_default_headers()
	if headers:
		client_args["default_headers"] = headers
	client = AsyncOpenAI(**client_args)
	return embedding_factory("openai", model=embedding_model, client=client)


def _openrouter_default_headers() -> dict[str, str]:
	headers: dict[str, str] = {}
	http_referer = os.getenv("OPENROUTER_HTTP_REFERER")
	app_title = os.getenv("OPENROUTER_APP_TITLE")
	if http_referer:
		headers["HTTP-Referer"] = http_referer
	if app_title:
		headers["X-Title"] = app_title
	return headers


def _server_address(
	base_url: str | None,
	default_host: str,
	default_port: int,
) -> tuple[str, int, str]:
	host = default_host
	port = default_port
	if base_url:
		parsed = urlsplit(base_url)
		hostname = parsed.hostname
		if (
			parsed.scheme != "http"
			or hostname is None
			or parsed.username is not None
			or parsed.password is not None
			or parsed.query
			or parsed.fragment
			or parsed.path not in ("", "/", "/v1", "/v1/")
		):
			raise ValueError(
				"--base-url for the local provider must be a loopback HTTP URL "
				"with no path other than /v1."
			)
		host = hostname
		port = parsed.port or 80
	try:
		is_loopback = (
		host.lower() == "localhost" or ipaddress.ip_address(host).is_loopback
		)
	except ValueError:
		is_loopback = False
	if not is_loopback:
		raise ValueError("The managed local LLM server must use a loopback address.")
	if not 1 <= port <= 65535:
		raise ValueError("Local server port must be between 1 and 65535.")
	url_host = f"[{host}]" if ":" in host else host
	return host, port, f"http://{url_host}:{port}/v1"


def _port_is_available(host: str, port: int) -> bool:
	family = socket.AF_INET6 if ":" in host else socket.AF_INET
	with socket.socket(family, socket.SOCK_STREAM) as listener:
		try:
			listener.bind((host, port))
		except OSError:
			return False
	return True


def _server_log_tail(log_file: Any) -> str:
	log_file.flush()
	log_file.seek(0, os.SEEK_END)
	size = log_file.tell()
	log_file.seek(max(0, size - 12000))
	return log_file.read().strip()


def _process_group_exists(process_group_id: int) -> bool:
	try:
		os.killpg(process_group_id, 0)
	except ProcessLookupError:
		return False
	return True


def _wait_for_process_group_exit(process_group_id: int, timeout: float) -> bool:
	deadline = time.monotonic() + timeout
	while _process_group_exists(process_group_id):
		if time.monotonic() >= deadline:
			return False
		time.sleep(0.1)
	return True


def _stop_local_vllm_server(process: subprocess.Popen[Any]) -> None:
	try:
		os.killpg(process.pid, signal.SIGTERM)
	except ProcessLookupError:
		process.wait()
		return
	try:
		process.wait(timeout=20)
	except subprocess.TimeoutExpired:
		pass
	if not _wait_for_process_group_exit(process.pid, timeout=20):
		try:
			os.killpg(process.pid, signal.SIGKILL)
		except ProcessLookupError:
			pass
		if process.poll() is None:
			process.wait(timeout=5)
		if not _wait_for_process_group_exit(process.pid, timeout=5):
			raise RuntimeError("Managed vLLM process group did not stop after SIGKILL.")


@contextmanager
def _managed_local_vllm_server(
	model_name: str,
	host: str,
	port: int,
	*,
	startup_timeout: float,
	max_num_seqs: int | None = None,
	max_model_len: int | None = None,
) -> Iterator[str]:
	if startup_timeout <= 0:
		raise ValueError("Server startup timeout must be greater than zero.")
	if max_num_seqs is not None and max_num_seqs < 1:
		raise ValueError("max_num_seqs must be at least 1.")
	if not _port_is_available(host, port):
		raise RuntimeError(
			f"Cannot start managed vLLM: {host}:{port} is already in use. "
			"Stop the existing server and retry."
		)
	executable = shutil.which("vllm")
	if executable is None:
		local_executable = Path(sys.executable).with_name("vllm")
		if local_executable.is_file():
			executable = str(local_executable)
	if executable is None:
		raise RuntimeError("Could not find the vLLM executable on PATH.")

	command = [
		executable,
		"serve",
		model_name,
		"--host",
		host,
		"--port",
		str(port),
	]
	if max_num_seqs is not None:
		command.extend(["--max-num-seqs", str(max_num_seqs)])
	if max_model_len is not None:
		command.extend(["--max-model-len", str(max_model_len)])

	with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as server_log:
		process = subprocess.Popen(
			command,
			stdout=server_log,
			stderr=subprocess.STDOUT,
			start_new_session=True,
		)
		try:
			endpoint = _server_address(None, host, port)[2]
			deadline = time.monotonic() + startup_timeout
			while True:
				exit_code = process.poll()
				if exit_code is not None:
					raise RuntimeError(
						f"Managed vLLM exited during startup with status {exit_code}.\n"
						f"{_server_log_tail(server_log)}"
					)
				try:
					with urlopen(f"{endpoint}/models", timeout=2) as response:
						if response.status == 200:
							break
				except HTTPError as exc:
					if exc.code < 500:
						raise RuntimeError(
							f"Managed vLLM returned HTTP {exc.code} during startup."
						) from exc
				except (URLError, TimeoutError):
					pass
				if time.monotonic() >= deadline:
					raise TimeoutError(
						f"Managed vLLM did not become ready within "
						f"{startup_timeout:g} seconds.\n{_server_log_tail(server_log)}"
					)
				time.sleep(0.5)
			print(f"[INFO] Managed vLLM ready at {endpoint}", flush=True)
			yield endpoint
		finally:
			_stop_local_vllm_server(process)
			print("[INFO] Managed vLLM server stopped.", flush=True)


def _release_local_embedding_model(embeddings: Any) -> None:
	if not hasattr(embeddings, "model_instance"):
		raise RuntimeError("The local embedding provider has no loaded model to release.")
	del embeddings.model_instance
	_clear_cuda_cache()


def _clear_cuda_cache() -> None:
	gc.collect()

	import torch

	if torch.cuda.is_available():
		torch.cuda.empty_cache()


def _local_processor_description(gpu_index: str | None) -> str:
	import torch

	selector = (
		f"--gpu {gpu_index}"
		if gpu_index is not None
		else f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES', 'auto')}"
	)
	if not torch.cuda.is_available():
		return f"CPU (CUDA unavailable; selector: {selector})"
	return f"{selector}; cuda:0 ({torch.cuda.get_device_name(0)})"


def parse_args() -> argparse.Namespace:
	project_root = Path(__file__).resolve().parents[1]
	parser = argparse.ArgumentParser(
		description="Calculate Ragas metrics for QA JSONL files in a generate_result directory."
	)
	parser.add_argument("--input-dir", type=Path, default=project_root / "generate_result")
	parser.add_argument(
		"--output",
		type=Path,
		default=project_root / "eval.jsonl",
		help="JSONL file for per-record metric scores.",
	)
	parser.add_argument("--api-key")
	parser.add_argument("--base-url")
	parser.add_argument(
		"--max-retries",
		type=int,
		default=2,
		help="Maximum SDK retries per API request; use 0 to disable retries (default: 2).",
	)
	parser.add_argument(
		"--gpu",
		help="Numeric GPU index used by both local model phases.",
	)
	parser.add_argument(
		"--provider",
		choices=("openrouter", "local"),
		default="openrouter",
		help="Use OpenRouter or a locally managed vLLM server.",
	)
	parser.add_argument("--local-server-host", default="127.0.0.1")
	parser.add_argument("--local-server-port", type=int, default=8000)
	parser.add_argument(
		"--server-startup-timeout",
		type=float,
		default=600,
		help="Maximum seconds to wait for the managed local vLLM server.",
	)
	parser.add_argument(
		"--max-num-seqs",
		type=int,
		help="Maximum number of sequences processed concurrently by local vLLM.",
	)
	parser.add_argument(
		"--max-model-len",
		type=int,
		default=DEFAULT_LLM_MAX_MODEL_LEN,
		help="LLM context length used to calculate dynamic output token limits.",
	)
	parser.add_argument(
		"--faithfulness-statement-batch-size",
		type=int,
		default=10,
		help="Maximum statements per faithfulness NLI request (default: 10).",
	)
	parser.add_argument(
		"--llm-model",
		help="LLM model name. Defaults to the configured default for the provider.",
	)
	parser.add_argument(
		"--embedding-model",
		help="Embedding model name. Defaults to the configured default for the provider.",
	)
	args = parser.parse_args()
	if args.max_retries < 0:
		parser.error("--max-retries must be non-negative.")
	if args.max_model_len < 1:
		parser.error("--max-model-len must be at least 1.")
	if args.faithfulness_statement_batch_size < 1:
		parser.error("--faithfulness-statement-batch-size must be at least 1.")
	if args.max_num_seqs is not None and args.max_num_seqs < 1:
		parser.error("--max-num-seqs must be at least 1.")
	return args


async def _run(args: argparse.Namespace) -> None:
	if args.gpu is not None:
		configure_gpu_argument(["--gpu", args.gpu])
	is_local = args.provider == "local"
	max_model_len = getattr(args, "max_model_len", DEFAULT_LLM_MAX_MODEL_LEN)
	faithfulness_statement_batch_size = getattr(
		args,
		"faithfulness_statement_batch_size",
		10,
	)
	api_key = args.api_key or (
		None if is_local else os.getenv("OPENROUTER_API_KEY")
	)
	base_url = args.base_url or (
		None
		if is_local
		else os.getenv("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL)
	)
	llm_model = args.llm_model or (
		DEFAULT_MODEL_NAME if is_local else DEFAULT_OPENROUTER_LLM_MODEL
	)
	embedding_model = args.embedding_model or (
		DEFAULT_LOCAL_EMBEDDING_MODEL
		if is_local
		else DEFAULT_OPENROUTER_EMBEDDING_MODEL
	)
	input_files = _input_files(args.input_dir, args.output)
	local_processor = _local_processor_description(args.gpu) if is_local else None
	usage = _LLMTokenUsage()
	llm_endpoint = (
		_server_address(
			base_url,
			args.local_server_host,
			args.local_server_port,
		)[2]
		if is_local
		else base_url or OPENROUTER_BASE_URL
	)

	with tempfile.TemporaryDirectory(prefix="myrag-eval-") as temporary_directory:
		intermediate_path = Path(temporary_directory) / "llm-results.jsonl"
		print(
			f"[INFO] LLM model details: provider={args.provider}, model={llm_model}, "
			f"endpoint={llm_endpoint}, max_retries={args.max_retries}, "
			f"max_output_tokens={DEFAULT_LLM_MAX_OUTPUT_TOKENS}, "
			f"max_model_len={max_model_len}",
			flush=True,
		)
		if is_local:
			print(
				f"[INFO] LLM processor: vLLM model={llm_model} on {local_processor}",
				flush=True,
			)
			host, port, _ = _server_address(
				base_url,
				args.local_server_host,
				args.local_server_port,
			)
			with _managed_local_vllm_server(
				llm_model,
				host,
				port,
				startup_timeout=args.server_startup_timeout,
				max_num_seqs=args.max_num_seqs,
				max_model_len=max_model_len,
			) as base_url:
				llm = _create_ragas_llm(
					api_key,
					base_url,
					llm_model,
					provider="local",
					max_retries=args.max_retries,
					max_model_len=max_model_len,
					usage=usage,
				)
				try:
					await _evaluate_llm_phase(
						input_files,
						intermediate_path,
						llm=llm,
						faithfulness_statement_batch_size=faithfulness_statement_batch_size,
					)
				finally:
					_log_llm_token_usage(llm_model, usage)
		else:
			print(
				f"[INFO] LLM processor: OpenRouter API model={llm_model}",
				flush=True,
			)
			llm = _create_ragas_llm(
				api_key,
				base_url,
				llm_model,
				provider="openrouter",
				max_retries=args.max_retries,
				max_model_len=max_model_len,
				usage=usage,
			)
			try:
				await _evaluate_llm_phase(
					input_files,
					intermediate_path,
					llm=llm,
					faithfulness_statement_batch_size=faithfulness_statement_batch_size,
				)
			finally:
				_log_llm_token_usage(llm_model, usage)

		del llm
		if is_local:
			_clear_cuda_cache()
		print(
			"[INFO] LLM phase ended; embedding model will be loaded after VRAM cleanup.",
			flush=True,
		)

		if is_local:
			print(
				f"[INFO] Embedding processor: local Hugging Face model="
				f"{embedding_model} on {local_processor}",
				flush=True,
			)
		else:
			print(
				f"[INFO] Embedding processor: OpenRouter embeddings API "
				f"model={embedding_model}",
				flush=True,
			)
		embeddings = _create_ragas_embeddings(
			api_key,
			base_url,
			embedding_model,
			provider=args.provider,
			max_retries=args.max_retries,
		)
		try:
			summary = await _evaluate_embedding_phase(
				intermediate_path,
				args.output,
				embeddings=embeddings,
				embedding_model=embedding_model,
			)
		finally:
			if is_local:
				_release_local_embedding_model(embeddings)
	print(f"Per-record scores: {args.output}")
	for name, values in summary.items():
		if name in ("context_sources", "files"):
			continue
		mean = values["mean"]
		if mean is None:
			print(f"{name}: not evaluated (no records with contexts)")
		else:
			print(f"{name}: mean={mean:.4f}, n={values['count']}")
	context_sources = summary["context_sources"]
	total_contexts = context_sources["total"]
	print(f"Context sources (all files, n={total_contexts}):")
	for source_name in ("arxiv_api", "citation_reference", "unclassified"):
		source = context_sources[source_name]
		ratio = source["ratio"]
		ratio_text = f"{ratio:.1%}" if ratio is not None else "n/a"
		print(f"  {source_name}: {ratio_text} ({source['count']}/{total_contexts})")
	for source_file, file_summary in summary["files"].items():
		print(f"File {source_file}:")
		for name, values in file_summary["metrics"].items():
			mean = values["mean"]
			if mean is None:
				print(f"  {name}: not evaluated")
			else:
				print(f"  {name}: mean={mean:.4f}, n={values['count']}")
		file_sources = file_summary["context_sources"]
		file_context_count = file_sources["total"]
		print(f"  Context sources (n={file_context_count}):")
		for source_name in ("arxiv_api", "citation_reference", "unclassified"):
			source = file_sources[source_name]
			ratio = source["ratio"]
			ratio_text = f"{ratio:.1%}" if ratio is not None else "n/a"
			print(
				f"    {source_name}: {ratio_text} "
				f"({source['count']}/{file_context_count})"
			)


def main() -> None:
	asyncio.run(_run(parse_args()))


if __name__ == "__main__":
	main()