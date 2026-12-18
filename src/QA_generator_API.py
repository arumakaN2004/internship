from __future__ import annotations

import argparse
import json
import re
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class QAGenerationConfig:
	model_name: str = "gpt-4o"
	provider: str = "openai"
	base_url: str | None = None
	api_key: str | None = None
	num_questions: int = 1
	batch_size: int = 10
	max_input_length: int = 1024
	max_new_tokens: int = 192
	temperature: float = 0.7
	request_timeout: float = 120.0
	max_retries: int = 3
	backoff_base: float = 2.0
	backoff_max: float = 60.0
	seed: int = 42
	log_every: int = 100


class QAGenerator:
	"""Generate context-grounded question-answer pairs with an OpenAI-compatible API."""

	def __init__(self, cfg: QAGenerationConfig) -> None:
		self.cfg = cfg
		if cfg.provider not in {"openai", "huggingface", "openrouter"}:
			raise ValueError("provider must be 'openai', 'huggingface', or 'openrouter'")
		key_env = {
			"openai": "OPENAI_API_KEY",
			"huggingface": "HF_TOKEN",
			"openrouter": "OPENROUTER_API_KEY",
		}[cfg.provider]
		self.api_key = cfg.api_key or os.getenv(key_env)
		if not self.api_key:
			raise ValueError(f"{key_env} is not set. Pass --api-key or set the environment variable.")

		default_base_url = {
			"openai": "https://api.openai.com/v1",
			"huggingface": "https://router.huggingface.co/v1",
			"openrouter": "https://openrouter.ai/api/v1",
		}[cfg.provider]
		self.endpoint = (cfg.base_url or default_base_url).rstrip("/") + "/chat/completions"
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
	def build_batch_prompt(contexts: list[str], num_questions: int) -> str:
		passages = "\n\n".join(
			f"[context_id={index}]\n{context}" for index, context in enumerate(contexts)
		)
		return (
			"You are an annotator creating study data from textbook text. "
			"Using only each numbered passage as evidence, generate important factual questions and answers that can be directly verified from that passage.\n"
			"Requirements:\n"
			"- Write all questions and answers in English, even if a passage is in another language.\n"
			"- Keep answers concise and faithful to their passages. Do not add external knowledge or speculation.\n"
			f"- Generate exactly {num_questions} question-and-answer object(s) for each context_id.\n"
			'- Return only JSON with this exact format: {"items": [{"context_id": 0, "question": "Question", "answer": "Answer"}]}.\n\n'
			f"Passages:\n{passages}\n\nOutput JSON:"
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

		object_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
		if object_match:
			candidates.append(object_match.group(0).strip())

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
		payload = {
			"model": self.cfg.model_name,
			"messages": [
				{"role": "system", "content": "You generate valid JSON and never add text outside the requested format."},
				{"role": "user", "content": prompt},
			],
			"temperature": self.cfg.temperature,
			"max_tokens": self.cfg.max_new_tokens,
		}
		if self.cfg.provider == "openai":
			payload["seed"] = self.cfg.seed
			payload["response_format"] = {"type": "json_object"}
		body = json.dumps(payload).encode("utf-8")
		headers = {
			"Authorization": f"Bearer {self.api_key}",
			"Content-Type": "application/json",
		}
		if self.cfg.provider == "openrouter":
			http_referer = os.getenv("OPENROUTER_HTTP_REFERER")
			app_title = os.getenv("OPENROUTER_APP_TITLE")
			if http_referer:
				headers["HTTP-Referer"] = http_referer
			if app_title:
				headers["X-Title"] = app_title

		last_error: Exception | None = None
		for attempt in range(self.cfg.max_retries):
			request = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
			try:
				with urllib.request.urlopen(request, timeout=self.cfg.request_timeout) as response:
					response_payload = json.loads(response.read().decode("utf-8"))
				try:
					choice = response_payload["choices"][0]
					message = choice["message"]
					content = message["content"]
				except (KeyError, IndexError, TypeError) as exc:
					raise RuntimeError(f"Unexpected API response: {response_payload}") from exc
				if not isinstance(content, str):
					raise RuntimeError(
						"API response content must be text; "
						f"got {content!r} (finish_reason={choice.get('finish_reason')!r}, "
						f"refusal={message.get('refusal')!r})."
					)
				return content
			except urllib.error.HTTPError as exc:
				last_error = exc
				if attempt + 1 >= self.cfg.max_retries:
					raise RuntimeError(
						f"API request failed after {self.cfg.max_retries} attempts "
						f"with HTTP {exc.code}: {exc.reason}"
					) from exc
				delay = self._backoff_delay(attempt, exc.headers)
				time.sleep(delay)
			except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
				last_error = exc
				if attempt + 1 >= self.cfg.max_retries:
					raise RuntimeError(
						f"API request failed after {self.cfg.max_retries} attempts: {exc}"
					) from exc
				delay = self._backoff_delay(attempt)
				time.sleep(delay)

		raise RuntimeError(f"API request failed: {last_error}")

	def generate_for_context(self, context: str) -> list[dict[str, str]]:
		context = re.sub(r"\s+", " ", context).strip()
		if not context:
			return []

		prompt = self.build_prompt(context, self.cfg.num_questions)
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

		extracted_pairs = []
		for payload in self._extract_json_payloads(result):
			for item in payload["items"]:
				question = item.get("question")
				answer = item.get("answer")
				if isinstance(question, str) and isinstance(answer, str):
					extracted_pairs.append({"question": question.strip(), "answer": answer.strip()})

		return extracted_pairs[: self.cfg.num_questions]

	def generate_for_contexts(self, contexts: list[str]) -> list[list[dict[str, str]]]:
		cleaned = [re.sub(r"\s+", " ", context).strip() for context in contexts]
		valid_indexes = [index for index, context in enumerate(cleaned) if context]
		valid_contexts = [cleaned[index] for index in valid_indexes]
		results: list[list[dict[str, str]]] = [[] for _ in contexts]
		if not valid_contexts:
			return results

		prompt = self.build_batch_prompt(valid_contexts, self.cfg.num_questions)
		self.last_prompt = prompt
		response = self._chat_completion(prompt)
		self.last_response = response
		self._generation_count += 1

		if self.cfg.log_every > 0 and self._generation_count % self.cfg.log_every == 0:
			print(f"[LLM] batch generation #{self._generation_count}")
			print("[LLM] Prompt:")
			print(self.last_prompt)
			print("[LLM] Response:")
			print(self.last_response)

		grouped: dict[int, list[dict[str, str]]] = {}
		for payload in self._extract_json_payloads(response):
			for item in payload["items"]:
				context_id = item.get("context_id")
				question = item.get("question")
				answer = item.get("answer")
				if not isinstance(context_id, int):
					continue
				if context_id not in range(len(valid_indexes)):
					continue
				if isinstance(question, str) and isinstance(answer, str):
					pair = {"question": question.strip(), "answer": answer.strip()}
					grouped.setdefault(context_id, []).append(pair)

		for valid_id, source_index in enumerate(valid_indexes):
			results[source_index] = grouped.get(valid_id, [])[: self.cfg.num_questions]
		return results

	def _backoff_delay(self, attempt: int, headers: object | None = None) -> float:
		if headers is not None:
			retry_after = headers.get("Retry-After")
			if retry_after:
				try:
					return max(0.0, min(float(retry_after), self.cfg.backoff_max))
				except ValueError:
					pass
		delay = self.cfg.backoff_base * (2 ** attempt)
		return min(delay, self.cfg.backoff_max)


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


def process_nodes(
	input_jsonl: Path,
	output_jsonl: Path,
	generator: QAGenerator,
) -> int:
	"""Generate QA records from data_preprocessing.py's node JSONL file."""
	output_jsonl.parent.mkdir(parents=True, exist_ok=True)

	generated_count = 0
	batch_size = generator.cfg.batch_size
	with output_jsonl.open("w", encoding="utf-8") as f_out:
		record_batch: list[dict] = []
		for chunk_index, record in enumerate(iter_jsonl(input_jsonl), start=1):
			record_batch.append(record)
			if len(record_batch) < batch_size:
				continue

			contexts = [str(record.get("text", "")).strip() for record in record_batch]
			batch_pairs = generator.generate_for_contexts(contexts)
			for record, pairs in zip(record_batch, batch_pairs):
				context = str(record.get("text", "")).strip()
				for qa_index, pair in enumerate(pairs):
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

			print(
				f"[INFO] processed chunks through {chunk_index}; "
				f"generated QA pairs={generated_count}; batch_size={batch_size}"
			)
			record_batch = []

		if record_batch:
			contexts = [str(record.get("text", "")).strip() for record in record_batch]
			batch_pairs = generator.generate_for_contexts(contexts)
			for record, pairs in zip(record_batch, batch_pairs):
				context = str(record.get("text", "")).strip()
				for qa_index, pair in enumerate(pairs):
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
	parser.add_argument("--model-name", default="gpt-4o-mini")
	parser.add_argument("--provider", choices=("openai", "huggingface", "openrouter"), default="openai")
	parser.add_argument("--base-url")
	parser.add_argument("--api-key")
	parser.add_argument("--num-questions", type=int, default=1)
	parser.add_argument("--batch-size", type=int, default=10)
	parser.add_argument("--max-input-length", type=int, default=1024)
	parser.add_argument("--max-new-tokens", type=int, default=192)
	parser.add_argument("--temperature", type=float, default=0.7)
	parser.add_argument("--request-timeout", type=float, default=120.0)
	parser.add_argument("--max-retries", type=int, default=int(os.getenv("OPENAI_MAX_RETRIES", "3")))
	parser.add_argument("--backoff-base", type=float, default=float(os.getenv("OPENAI_BACKOFF_BASE", "2.0")))
	parser.add_argument("--backoff-max", type=float, default=float(os.getenv("OPENAI_BACKOFF_MAX", "60.0")))
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--log-every", type=int, default=100)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	if args.num_questions < 1:
		raise ValueError("--num-questions must be at least 1")
	if args.batch_size < 1:
		raise ValueError("--batch-size must be at least 1")
	if args.max_retries < 1:
		raise ValueError("--max-retries must be at least 1")
	if args.backoff_base < 0:
		raise ValueError("--backoff-base must be non-negative")
	if args.backoff_max < 0:
		raise ValueError("--backoff-max must be non-negative")

	cfg = QAGenerationConfig(
		model_name=args.model_name,
		provider=args.provider,
		base_url=args.base_url or os.getenv(
			{
				"openai": "OPENAI_BASE_URL",
				"huggingface": "HF_BASE_URL",
				"openrouter": "OPENROUTER_BASE_URL",
			}[args.provider]
		),
		api_key=args.api_key,
		num_questions=args.num_questions,
		batch_size=args.batch_size,
		max_input_length=args.max_input_length,
		max_new_tokens=args.max_new_tokens,
		temperature=args.temperature,
		request_timeout=args.request_timeout,
		max_retries=args.max_retries,
		backoff_base=args.backoff_base,
		backoff_max=args.backoff_max,
		seed=args.seed,
		log_every=args.log_every,
	)
	generator = QAGenerator(cfg)
	count = process_nodes(args.input, args.output, generator)
	print(f"[DONE] Wrote {count} QA pairs to: {args.output}")


if __name__ == "__main__":
	main()
