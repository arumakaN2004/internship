from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import TypedDict
from urllib.parse import quote, unquote, urlparse

import arxiv
import requests

try:
	from ..vllm_model import DEFAULT_MODEL_NAME, load_vllm_model as _load_vllm_model
except ImportError:
	if not __package__:
		sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
	sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
	from vllm_model import DEFAULT_MODEL_NAME, load_vllm_model as _load_vllm_model

try:
	from .get_from_S2 import (
		get_corpus_id_from_arxiv,
		get_paper_info,
	)
except ImportError:
	from get_from_S2 import (
		get_corpus_id_from_arxiv,
		get_paper_info,
	)


'''
TRANSFORM_INSTRUCTION = (
	"Transform the following detailed inquiry into a concise and focused research query suitable for academic search databases. The summary should highlight the main topic, applicable domain, and specific requirements or goals in a maximum of 10 words."
)
'''
TRANSFORM_INSTRUCTION = (
	"Please generate a search query that you would use on a search engine to find the answers to the following inquiry."
	"Do not formulate it as a question or a sentence; instead, list the keywords."
	"Please return only the search query; do not include any other information."
)
_CITATION_REQUEST_DELAY_SECONDS = 1.0
DEFAULT_QUERY_MODEL = DEFAULT_MODEL_NAME


class TransformedQuery(TypedDict):
	question: str
	transformed_query: str
	question_index: int


def _build_prompt(query: str) -> str:
	return (
		f"{TRANSFORM_INSTRUCTION}\n\n"
		f"Inquiry: {query}\n"
		"Concise research query:"
	)


def _validate_query(query: str) -> str:
	if not isinstance(query, str):
		raise TypeError("query must be a string.")
	if not query.strip():
		raise ValueError("query must not be empty.")
	return query.strip()


def _enforce_max_words(text: str, max_words: int = 10) -> str:
	cleaned = " ".join((text or "").replace('"', "").strip().split())
	words = cleaned.split(" ") if cleaned else []
	if len(words) <= max_words:
		return cleaned
	return " ".join(words[:max_words])


def _load_vllm_query_model(
	model_name: str,
	max_model_len: int | None = None,
	max_num_seqs: int | None = None,
	gpu_memory_utilization: float | None = None,
):
	model, _ = _load_vllm_model(
		model_name,
		max_model_len,
		max_num_seqs,
		gpu_memory_utilization,
	)
	return model, model.get_tokenizer()


def transform_queries_with_llm(
	input_query: str,
	model_name: str = DEFAULT_QUERY_MODEL,
	max_words: int = 10,
	max_new_tokens: int = 32,
	temperature: float = 0.0,
	max_model_len: int | None = None,
	max_num_seqs: int | None = None,
	gpu_memory_utilization: float | None = None,
) -> str:
	"""Convert a detailed query into a concise academic search query using vLLM.

	Args:
		input_query: Original detailed inquiry.
		model_name: Hugging Face model name or local vLLM model path.
		max_words: Word cap for output query.
		max_new_tokens: Generation length cap for the model.
		temperature: Sampling temperature for query generation.
		max_model_len: Maximum model context length passed to vLLM.
		max_num_seqs: Maximum number of sequences processed concurrently by vLLM.
		gpu_memory_utilization: Fraction of GPU memory available to vLLM.

	Returns:
		A concise transformed query.
	"""
	input_query = _validate_query(input_query)
	if max_words < 1:
		raise ValueError("max_words must be at least 1.")
	if max_new_tokens < 1:
		raise ValueError("max_new_tokens must be at least 1.")
	if temperature < 0:
		raise ValueError("temperature must be non-negative.")
	if max_model_len is not None and max_model_len < 1:
		raise ValueError("max_model_len must be at least 1.")
	if max_num_seqs is not None and max_num_seqs < 1:
		raise ValueError("max_num_seqs must be at least 1.")
	if gpu_memory_utilization is not None and not (
		0 < gpu_memory_utilization <= 1
	):
		raise ValueError("gpu_memory_utilization must be greater than 0 and at most 1.")
	try:
		from vllm import SamplingParams
	except ImportError as exc:
		raise RuntimeError(
			"vLLM is required for query transformation. Install the project dependencies."
		) from exc
	model, tokenizer = _load_vllm_query_model(
		model_name,
		max_model_len,
		max_num_seqs,
		gpu_memory_utilization,
	)
	sampling_params = SamplingParams(temperature=temperature, max_tokens=max_new_tokens)
	prompt_token_ids = tokenizer.encode(_build_prompt(input_query))
	outputs = model.generate(
		[{"prompt_token_ids": prompt_token_ids}],
		sampling_params,
		use_tqdm=False,
	)
	if not outputs or not outputs[0].outputs:
		raise RuntimeError("The query transformation model returned an empty response.")
	text = outputs[0].outputs[0].text
	return _enforce_max_words(text, max_words=max_words)


def transform_default_queries(
	input_query: str,
	model_name: str = DEFAULT_QUERY_MODEL,
) -> str:
	"""Transform caller-provided queries using the configured instruction prompt."""
	return transform_queries_with_llm(
		input_query,
		model_name=model_name,
	)


def _search_arxiv(
	query: str,
	max_results: int = 5,
	max_retries: int = 3,
	backoff_base: float = 1.0,
) -> list[dict]:
	"""Search arXiv with the arxiv library and return normalized paper records."""
	search = arxiv.Search(
		query=f"all:{query}",
		max_results=max_results,
	)
	client = arxiv.Client(
		num_retries=max_retries,
		delay_seconds=backoff_base,
	)
	return [
		{
			"id": result.entry_id,
			"title": result.title.strip(),
			"abstract": result.summary.strip(),
			"published": result.published.isoformat().replace("+00:00", "Z"),
			"authors": [author.name for author in result.authors],
		}
		for result in client.results(search)
	]


def _arxiv_id_from_entry(entry: dict) -> str:
	"""Extract a canonical arXiv ID from the Atom entry's URL or ID."""
	entry_id = str(entry.get("id", "")).strip()
	if not entry_id:
		raise ValueError("arXiv entry is missing its ID.")

	path = urlparse(entry_id).path
	if "/abs/" in path:
		arxiv_id = path.split("/abs/", 1)[1]
	else:
		arxiv_id = path.rsplit("/", 1)[-1]
	arxiv_id = unquote(arxiv_id).strip("/")
	arxiv_id = re.sub(r"v\d+$", "", arxiv_id)
	if not arxiv_id:
		raise ValueError(f"Could not parse an arXiv ID from {entry_id!r}.")
	return arxiv_id


def _arxiv_id_from_url(url: str) -> str:
	"""Extract and validate an arXiv ID from an arXiv abstract or PDF URL."""
	if not isinstance(url, str):
		raise TypeError("Each arXiv URL must be a string.")
	parsed_url = urlparse(url.strip())
	if (
		parsed_url.scheme not in {"http", "https"}
		or parsed_url.hostname not in {"arxiv.org", "www.arxiv.org"}
		or parsed_url.username is not None
		or parsed_url.password is not None
	):
		raise ValueError(f"Invalid arXiv URL: {url!r}.")

	match = re.fullmatch(r"/(?:abs|pdf)/(.+)", parsed_url.path)
	if match is None:
		raise ValueError(f"Invalid arXiv URL path: {url!r}.")
	arxiv_id = unquote(match.group(1)).strip("/")
	if arxiv_id.endswith(".pdf"):
		arxiv_id = arxiv_id[:-4]
	if (
		not arxiv_id
		or any(part in {"", ".", ".."} for part in arxiv_id.split("/"))
		or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?", arxiv_id)
		is None
	):
		raise ValueError(f"Invalid arXiv ID in URL: {url!r}.")
	return arxiv_id


def download_selected_papers(
	arxiv_urls: list[str],
) -> list[bytes]:
	"""Download PDFs for arXiv abstract/PDF URLs and return their bytes."""
	if not isinstance(arxiv_urls, list):
		raise TypeError("arxiv_urls must be a list of URLs.")

	downloads: dict[str, str] = {}
	for url in arxiv_urls:
		arxiv_id = _arxiv_id_from_url(url)
		downloads.setdefault(arxiv_id, f"https://arxiv.org/pdf/{quote(arxiv_id, safe='/-._')}")

	pdf_contents = []
	for arxiv_id, pdf_url in downloads.items():
		pdf_bytes = bytearray()
		with requests.get(pdf_url, stream=True, timeout=(10, 120)) as response:
			if response.status_code == 404:
				logging.warning("Skipping arXiv:%s because its PDF returned HTTP 404.", arxiv_id)
				continue
			response.raise_for_status()
			for chunk in response.iter_content(chunk_size=1024 * 1024):
				if chunk:
					pdf_bytes.extend(chunk)
		if not pdf_bytes.startswith(b"%PDF-"):
			raise ValueError(f"Downloaded file for arXiv:{arxiv_id} is not a PDF.")
		pdf_contents.append(bytes(pdf_bytes))
	return pdf_contents


def _add_corpus_id_info(results_by_query: dict[str, list[dict]]) -> None:
	arxiv_ids: list[str] = []
	for papers in results_by_query.values():
		for paper in papers:
			arxiv_id = _arxiv_id_from_entry(paper)
			if arxiv_id not in arxiv_ids:
				arxiv_ids.append(arxiv_id)

	if not arxiv_ids:
		return

	corpus_ids = get_corpus_id_from_arxiv(arxiv_ids, max_retries=30)
	if not isinstance(corpus_ids, list) or len(corpus_ids) != len(arxiv_ids):
		raise ValueError("Unexpected Semantic Scholar response while resolving CorpusIds.")
	corpus_id_by_arxiv_id = dict(zip(arxiv_ids, corpus_ids))
	for papers in results_by_query.values():
		resolved_papers = []
		for paper in papers:
			arxiv_id = _arxiv_id_from_entry(paper)
			corpus_id = corpus_id_by_arxiv_id[arxiv_id]
			if corpus_id is None:
				logging.warning(
					"Skipping arXiv:%s because its CorpusId was unavailable.",
					arxiv_id,
				)
				continue
			paper["corpusId"] = corpus_id
			resolved_papers.append(paper)
		papers[:] = resolved_papers


def _add_citation_info(results_by_query: dict[str, list[dict]]) -> None:
	citations_by_corpus_id: dict[int, object] = {}
	for papers in results_by_query.values():
		for paper in papers:
			corpus_id = paper["corpusId"]
			if corpus_id not in citations_by_corpus_id:
				if citations_by_corpus_id:
					time.sleep(_CITATION_REQUEST_DELAY_SECONDS)
				paper_info = get_paper_info(
					corpus_id,
					# fields=["citations.corpusId", "citations.abstract"],
					fields=["citations.corpusId"],
					max_retries=30,
				)
				citations_by_corpus_id[corpus_id] = paper_info.get("citations")
			paper["citations"] = citations_by_corpus_id[corpus_id]


def search_transformed_queries_on_arxiv(
	transformed_query: str,
	arxiv_max_results: int = 5,
	include_citations: bool = True,
	original_query: str | None = None,
	include_corpus_ids: bool = True,
) -> dict:
	"""Search arXiv for one pre-transformed query and return the results.

	Set include_corpus_ids to False to skip Semantic Scholar ID resolution.
	Citation lookup requires corpus ID resolution.

	Returns:
		A dictionary with the original query, transformed query, and search results.
	"""
	if include_citations and not include_corpus_ids:
		raise ValueError("include_citations requires include_corpus_ids.")
	transformed_query = _validate_query(transformed_query)
	input_query = (
		_validate_query(original_query) if original_query is not None else transformed_query
	)
	results_by_query = {
		transformed_query: _search_arxiv(
			transformed_query,
			max_results=arxiv_max_results,
			max_retries=100,
		)
	}

	if include_corpus_ids:
		_add_corpus_id_info(results_by_query)
	if include_citations:
		_add_citation_info(results_by_query)
	return {
		"input_query": input_query,
		"transformed_query": transformed_query,
		"arxiv_results": results_by_query,
	}


# Example variable that stores transformed queries and arXiv search results.
# Call this in your runtime script/notebook when needed.
ALRAG_ARXIV_RESULTS = None


def build_default_arxiv_results(
	transformed_query: str,
	arxiv_max_results: int = 5,
	include_citations: bool = True,
	original_query: str | None = None,
	include_corpus_ids: bool = True,
) -> dict:
	"""Search arXiv for pre-transformed queries and return the module-level results."""
	global ALRAG_ARXIV_RESULTS
	ALRAG_ARXIV_RESULTS = search_transformed_queries_on_arxiv(
		transformed_query,
		arxiv_max_results=arxiv_max_results,
		include_citations=include_citations,
		original_query=original_query,
		include_corpus_ids=include_corpus_ids,
	)
	return ALRAG_ARXIV_RESULTS


def _write_jsonl(path: Path, records: list[dict]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8") as f:
		for record in records:
			f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_arxiv_corpus_id_records(query: str, arxiv_max_results: int = 5) -> list[dict]:
	"""Search arXiv for a query and resolve each result to a Semantic Scholar CorpusId."""
	query = _validate_query(query)

	papers = _search_arxiv(query, max_results=arxiv_max_results)
	arxiv_ids = list(
		dict.fromkeys(_arxiv_id_from_entry(paper) for paper in papers)
	)
	if not arxiv_ids:
		return []

	corpus_ids = get_corpus_id_from_arxiv(arxiv_ids)
	if not isinstance(corpus_ids, list) or len(corpus_ids) != len(arxiv_ids):
		raise ValueError("Unexpected Semantic Scholar response while resolving CorpusIds.")
	corpus_id_by_arxiv_id = dict(zip(arxiv_ids, corpus_ids))

	return [
		{"query": query, "corpusId": corpus_id_by_arxiv_id[arxiv_id]}
		for arxiv_id in (_arxiv_id_from_entry(paper) for paper in papers)
		if corpus_id_by_arxiv_id[arxiv_id] is not None
	]


def build_and_save_arxiv_corpus_ids(
	query: str,
	output_dir: str | Path | None = None,
	filename: str = "papers.jsonl",
	arxiv_max_results: int = 5,
) -> Path:
	"""Search arXiv and save query/CorpusId pairs as JSONL."""
	base_dir = (
		Path(output_dir)
		if output_dir is not None
		else Path(__file__).resolve().parents[2] / "data"
	)
	output_path = base_dir / filename
	records = build_arxiv_corpus_id_records(query, arxiv_max_results=arxiv_max_results)
	_write_jsonl(output_path, records)
	return output_path


def save_arxiv_results_jsonl(
	results: dict,
	output_dir: str | Path | None = None,
	filename: str = "papers.jsonl",
) -> Path:
	"""Save arXiv papers and their citations as JSONL under myRAG/data."""
	base_dir = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parents[2] / "data"
	output_path = base_dir / filename

	arxiv_results = results.get("arxiv_results", {})
	input_query = results.get("input_query")
	transformed_query = results.get("transformed_query")
	if isinstance(transformed_query, str):
		query_pairs = [(input_query, transformed_query)]
	else:
		query_pairs = ((None, query) for query in arxiv_results)

	records = []
	for question, transformed_query in query_pairs:
		papers = arxiv_results.get(transformed_query, [])
		for paper in papers:
			record = {"transformed_query": transformed_query, "paper": paper}
			if isinstance(question, str):
				record["question"] = question
			records.append(record)
			citations = paper.get("citations")
			if isinstance(citations, list):
				for citation in citations:
					if isinstance(citation, dict):
						citation_record = {
							"transformed_query": transformed_query,
							"paper": citation,
						}
						if isinstance(question, str):
							citation_record["question"] = question
						records.append(citation_record)

	_write_jsonl(output_path, records)
	return output_path


def build_and_save_default_arxiv_results(
	transformed_query: str,
	arxiv_max_results: int = 5,
	output_dir: str | Path | None = None,
	filename: str = "papers.jsonl",
	include_citations: bool = True,
	original_query: str | None = None,
	include_corpus_ids: bool = True,
) -> Path:
	"""Search using one pre-transformed query and save results as JSONL."""
	results = build_default_arxiv_results(
		transformed_query=transformed_query,
		arxiv_max_results=arxiv_max_results,
		include_citations=include_citations,
		original_query=original_query,
		include_corpus_ids=include_corpus_ids,
	)
	return save_arxiv_results_jsonl(
		results,
		output_dir=output_dir,
		filename=filename,
	)


def load_transformed_queries_from_jsonl(path: Path) -> list[TransformedQuery]:
	"""Load question/transformed-query pairs from JSONL."""
	if not path.exists():
		raise FileNotFoundError(f"transformed queries JSONL not found: {path}")

	queries: list[TransformedQuery] = []
	seen_question_indexes: set[int] = set()
	with path.open("r", encoding="utf-8") as f:
		for line_number, line in enumerate(f, start=1):
			line = line.strip()
			if not line:
				continue
			try:
				record = json.loads(line)
			except json.JSONDecodeError as exc:
				raise ValueError(
					f"Invalid JSON at line {line_number} in {path}: {exc}"
				) from exc
			if not isinstance(record, dict):
				raise ValueError(f"Expected a JSON object at line {line_number} in {path}.")

			question = record.get("question")
			transformed_query = record.get("transformed_query")
			if not isinstance(question, str) or not question.strip():
				raise ValueError(f"Missing question at line {line_number} in {path}.")
			if not isinstance(transformed_query, str) or not transformed_query.strip():
				raise ValueError(
					f"Missing transformed_query at line {line_number} in {path}."
				)
			question_index = record.get("question_index", len(queries) + 1)
			if (
				not isinstance(question_index, int)
				or isinstance(question_index, bool)
				or question_index < 1
			):
				raise ValueError(
					f"Invalid question_index at line {line_number} in {path}."
				)
			if question_index in seen_question_indexes:
				raise ValueError(
					f"Duplicate question_index at line {line_number} in {path}."
				)
			seen_question_indexes.add(question_index)
			queries.append(
				{
					"question": question.strip(),
					"transformed_query": transformed_query.strip(),
					"question_index": question_index,
				}
			)

	if not queries:
		raise ValueError(f"No transformed queries found in {path}")
	return queries


def build_and_save_arxiv_results_from_jsonl(
	queries_path: Path,
	output_path: Path,
	arxiv_max_results: int = 5,
) -> Path:
	"""Search arXiv for pre-transformed queries and save all results as JSONL."""
	queries = load_transformed_queries_from_jsonl(queries_path)
	papers_by_query: dict[str, list[dict]] = {}
	for query in queries:
		transformed_query = query["transformed_query"]
		if transformed_query not in papers_by_query:
			results = search_transformed_queries_on_arxiv(
				transformed_query,
				arxiv_max_results=arxiv_max_results,
				include_citations=False,
				original_query=query["question"],
				include_corpus_ids=True,
			)
			papers_by_query[transformed_query] = results["arxiv_results"][
				transformed_query
			]

		papers = papers_by_query[transformed_query]
		if not papers:
			logging.warning("No arXiv results found for question: %s", query["question"])

	records = []
	for query in queries:
		papers = papers_by_query[query["transformed_query"]]
		if not papers:
			records.append(
				{
					"question": query["question"],
					"question_index": query["question_index"],
					"transformed_query": query["transformed_query"],
					"paper": None,
				}
			)
			continue
		for paper in papers:
			records.append(
				{
					"question": query["question"],
					"question_index": query["question_index"],
					"transformed_query": query["transformed_query"],
					"paper": paper,
				}
			)

	_write_jsonl(output_path, records)
	return output_path


def load_queries_from_jsonl(path: Path) -> list[str]:
	"""Load query texts from a JSONL file.

	Each line must be a JSON object containing one of these keys:
	- question (preferred)
	- query
	- text
	"""
	if not path.exists():
		raise FileNotFoundError(f"questions JSONL not found: {path}")

	queries: list[str] = []
	with path.open("r", encoding="utf-8") as f:
		for line_number, line in enumerate(f, start=1):
			line = line.strip()
			if not line:
				continue

			# Some exported JSONL files contain a trailing comma before `}`.
			# Normalize it so the file remains parseable without changing valid JSON.
			candidate = line.rstrip().rstrip(",")
			if candidate.endswith("}"):
				candidate = candidate[:-1].rstrip()
				if candidate.endswith(" ,"):
					candidate = candidate[:-2].rstrip() + "}"
				elif candidate.endswith(","):
					candidate = candidate[:-1].rstrip() + "}"
				else:
					candidate = candidate + "}"

			try:
				row = json.loads(candidate)
			except json.JSONDecodeError as exc:
				raise ValueError(f"Invalid JSON at line {line_number} in {path}: {exc}") from exc

			value = row.get("question")
			if value is None:
				value = row.get("query")
			if value is None:
				value = row.get("text")

			if value is None:
				raise ValueError(
					f"Missing question/query/text key at line {line_number} in {path}"
				)

			query = str(value).strip()
			if query:
				queries.append(query)

	if not queries:
		raise ValueError(f"No valid query rows found in {path}")
	return queries


def resolve_start_question_index(questions: list[str], start: str | int | None) -> int:
	"""Resolve --start-question to a zero-based question index."""
	if start is None:
		return 0

	if isinstance(start, int):
		question_number = start
	else:
		value = str(start).strip()
		if not value:
			raise ValueError("--start-question must not be empty.")
		if value.isdigit():
			question_number = int(value)
		else:
			matches = [
				index
				for index, question in enumerate(questions)
				if question == value
			]
			if not matches:
				partial_matches = [
					index
					for index, question in enumerate(questions)
					if value.lower() in question.lower()
				]
				if len(partial_matches) == 1:
					matches = partial_matches
			if not matches:
				raise ValueError(
					f"No question matched --start-question={value!r}."
				)
			if len(matches) > 1:
				raise ValueError(
					f"--start-question={value!r} matches multiple questions; "
					"provide the exact question or a 1-based question number."
				)
			return matches[0]

	if question_number < 1 or question_number > len(questions):
		raise ValueError(
			f"--start-question must be between 1 and {len(questions)}."
	)
	return question_number - 1


__all__ = [
	"transform_queries_with_llm",
	"transform_default_queries",
	"download_selected_papers",
	"build_arxiv_corpus_id_records",
	"build_and_save_arxiv_corpus_ids",
	"search_transformed_queries_on_arxiv",
	"build_default_arxiv_results",
	"save_arxiv_results_jsonl",
	"build_and_save_default_arxiv_results",
	"load_transformed_queries_from_jsonl",
	"build_and_save_arxiv_results_from_jsonl",
	"load_queries_from_jsonl",
	"main",
]


def main(argv: list[str] | None = None) -> None:
	project_root = Path(__file__).resolve().parents[2]
	parser = argparse.ArgumentParser(
		description="Search arXiv using either a query or pre-transformed queries in JSONL."
	)
	parser.add_argument(
		"keywords",
		nargs="?",
		help="One search query (use --queries for a transformed-query JSONL file).",
	)
	parser.add_argument(
		"--queries",
		type=Path,
		help="JSONL file containing question and transformed_query fields.",
	)
	parser.add_argument(
		"--arxiv-max-results",
		"--max-results",
		type=int,
		default=5,
		help="Maximum number of papers to return per query.",
	)
	parser.add_argument(
		"--output-dir",
		type=Path,
		default=project_root / "data",
		help="Directory for the output JSONL file.",
	)
	parser.add_argument("--filename", default="papers.jsonl")
	parser.add_argument(
		"--output",
		type=Path,
		help="Full output path for --queries mode.",
	)
	args = parser.parse_args(argv)
	if args.arxiv_max_results < 1:
		parser.error("--arxiv-max-results must be at least 1.")
	if bool(args.queries) == bool(args.keywords):
		parser.error("Provide either a positional query or --queries, but not both.")

	if args.queries:
		output_path = args.output or args.output_dir / args.filename
		result_path = build_and_save_arxiv_results_from_jsonl(
			args.queries,
			output_path,
			arxiv_max_results=args.arxiv_max_results,
		)
	else:
		if args.output is not None:
			parser.error("--output is only valid with --queries.")
		result_path = build_and_save_arxiv_corpus_ids(
			query=args.keywords,
			arxiv_max_results=args.arxiv_max_results,
			output_dir=args.output_dir,
			filename=args.filename,
		)
	print(f"Saved arXiv results to {result_path}.")


if __name__ == "__main__":
	main()