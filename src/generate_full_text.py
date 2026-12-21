from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import numpy as np

if not __package__:
	sys.path.insert(0, str(Path(__file__).resolve().parent))
	sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if __package__:
	from .gpu import clear_cuda_cache, configure_gpu_argument, describe_device
else:
	from gpu import clear_cuda_cache, configure_gpu_argument, describe_device

if __package__:
	from .abstract_search import (
		load_similarity_results,
		rank_papers_by_abstract_similarity,
		save_similarity_results,
	)
	from .RAG_generator import (
		RAGConfig,
		get_pending_question_indices,
		load_completed_questions,
		prepare_generation_chunks,
		prepare_generation_output,
	)
	from .generation_workers import (
		generate_answers_in_subprocess,
		transform_queries_in_subprocess,
	)
	from .dataloader.search_papers import (
		_arxiv_id_from_entry,
		build_and_save_default_arxiv_results,
		download_selected_papers,
		load_queries_from_jsonl,
		load_transformed_queries_from_jsonl,
		resolve_start_question_index,
	)
	from .dataloader.get_from_S2 import (
		get_papers_full_text,
		get_papers_info,
		get_reference_corpus_ids,
	)
	from .pdf_cleaner import GrobidConfig, clean_pdf_bytes_batch
else:
	from abstract_search import (
		load_similarity_results,
		rank_papers_by_abstract_similarity,
		save_similarity_results,
	)
	from RAG_generator import (
		RAGConfig,
		get_pending_question_indices,
		load_completed_questions,
		prepare_generation_chunks,
		prepare_generation_output,
	)
	from generation_workers import (
		generate_answers_in_subprocess,
		transform_queries_in_subprocess,
	)
	from dataloader.search_papers import (
		_arxiv_id_from_entry,
		build_and_save_default_arxiv_results,
		download_selected_papers,
		load_queries_from_jsonl,
		load_transformed_queries_from_jsonl,
		resolve_start_question_index,
	)
	from dataloader.get_from_S2 import (
		get_papers_full_text,
		get_papers_info,
		get_reference_corpus_ids,
	)
	from pdf_cleaner import GrobidConfig, clean_pdf_bytes_batch

if TYPE_CHECKING:
	from .dataloader.data_preprocessing import SemanticNodeSplitter
	from .model import AcademicEmbeddingModel

_INITIAL_RANKING_TOP_K = 100


def parse_args() -> argparse.Namespace:
	project_root = Path(__file__).resolve().parents[1]
	parser = argparse.ArgumentParser(
		description=(
			"Search arXiv, rank papers by abstract similarity, and retrieve their full texts."
		)
	)
	parser.add_argument("--checkpoint", type=Path, default=project_root / "snap")
	parser.add_argument("--questions", type=Path, default=project_root / "data" / "questions.jsonl")
	parser.add_argument(
		"--start-question",
		help="Start at a 1-based question number or an exact/unique question text.",
	)
	parser.add_argument("--papers", type=Path, default=project_root / "data" / "papers.jsonl")
	parser.add_argument(
		"--generation-output",
		type=Path,
		default=project_root / "generate_result" / "generated_answers.jsonl",
		help="Output JSONL for generated answers.",
	)
	output_options = parser.add_mutually_exclusive_group()
	output_options.add_argument(
		"--overwrite-output",
		action="store_true",
		help="Clear --generation-output before appending newly generated answers.",
	)
	output_options.add_argument(
		"--resume-output",
		action="store_true",
		help="Skip questions that already have answers in --generation-output.",
	)
	parser.add_argument("--model-name", type=str, default=RAGConfig().model_name)
	parser.add_argument(
		"--quantization",
		choices=["none", "8bit", "4bit"],
		default="none",
		help="Load the checkpoint without quantization, in 8-bit, or in 4-bit.",
	)
	parser.add_argument("--arxiv-max-results", type=int, default=100)
	parser.add_argument(
		"--skip-search",
		action="store_true",
		help="Use existing arXiv results in --papers instead of transforming and searching.",
	)
	parser.add_argument(
		"--batch-size",
		type=int,
		default=1,
		help="Question batch size and model embedding batch size.",
	)
	parser.add_argument(
		"--max-input-tokens",
		type=int,
		help="Maximum number of tokens in the prompt sent to the language model.",
	)
	parser.add_argument(
		"--temperature",
		type=float,
		default=RAGConfig().temperature,
		help="Sampling temperature shared by query transformation and answer generation.",
	)
	parser.add_argument(
		"--max-new-tokens",
		type=int,
		default=RAGConfig().max_new_tokens,
		help="Maximum generated tokens shared by query transformation and answer generation.",
	)
	parser.add_argument("--max-model-len", type=int)
	parser.add_argument("--max-num-seqs", type=int)
	parser.add_argument("--gpu-memory-utilization", type=float)
	parser.add_argument(
		"--ranking-top-k",
		"--top-k",
		dest="ranking_top_k",
		type=int,
		default=5,
		help="Number of papers to select by abstract similarity (legacy alias: --top-k).",
	)
	parser.add_argument(
		"--generation-top-k",
		type=int,
		default=5,
		help="Number of document chunks to retrieve for answer generation.",
	)
	parser.add_argument(
		"--similarity-output",
		type=Path,
		default=project_root / "data" / "question_top_k_papers.jsonl",
	)
	parser.add_argument(
		"--transformed-queries",
		type=Path,
		default=project_root / "data" / "transformed_queries.jsonl",
		help="JSONL file for saving and loading one transformed query per question.",
	)
	parser.add_argument(
		"--skip-query-transform",
		action="store_true",
		help=(
			"Reuse matching saved transformed queries and regenerate missing or "
			"outdated entries."
		),
	)
	parser.add_argument(
		"--verbose",
		action="store_true",
		help="Print paper metadata and full-text retrieval progress.",
	)
	parser.add_argument("--grobid-url", type=str, default=GrobidConfig().base_url)
	parser.add_argument("--grobid-timeout", type=int, default=GrobidConfig().timeout_sec)
	parser.add_argument("--grobid-retries", type=int, default=GrobidConfig().retries)
	parser.add_argument(
		"--grobid-batch-size",
		type=int,
		default=GrobidConfig().batch_size,
		help="Number of arXiv PDFs to process concurrently with GROBID.",
	)
	return parser.parse_args()


def load_papers(path: Path) -> list[dict]:
	if not path.exists():
		raise FileNotFoundError(f"arXiv papers JSONL not found: {path}")

	records: list[dict] = []
	with path.open("r", encoding="utf-8") as f:
		for line_number, line in enumerate(f, start=1):
			line = line.strip()
			if not line:
				continue
			try:
				record = json.loads(line)
			except json.JSONDecodeError as exc:
				raise ValueError(f"Invalid JSON at line {line_number} in {path}") from exc
			if isinstance(record, dict):
				records.append(record)
	return records


def load_saved_search_results(
	papers: list[dict],
	question: str,
	question_index: int | None = None,
) -> tuple[str, list[dict]]:
	question_papers = [
		record
		for record in papers
		if record.get("question") == question
		and (
			question_index is None
			or record.get("question_index", question_index) == question_index
		)
	]
	transformed_queries = list(
		dict.fromkeys(
			record.get("transformed_query")
			for record in question_papers
			if isinstance(record.get("transformed_query"), str)
			and record["transformed_query"].strip()
		)
	)
	if not question_papers:
		raise ValueError(
			f"Expected one saved transformed query for question: {question}; "
			"no saved arXiv records match this question"
			+ (
				f" at question index {question_index}"
				if question_index is not None
				else ""
			)
			+ ". Re-run search without --skip-search."
		)
	if len(transformed_queries) != 1:
		raise ValueError(
			f"Expected one saved transformed query for question: {question}; "
			f"found {len(transformed_queries)}"
		)
	return transformed_queries[0], question_papers


def save_transformed_query(
	output_path: Path,
	question: str,
	question_index: int,
	transformed_query: str,
) -> None:
	output_path.parent.mkdir(parents=True, exist_ok=True)
	records: dict[int, dict] = {}
	if output_path.exists():
		with output_path.open("r", encoding="utf-8") as f:
			for line_number, line in enumerate(f, start=1):
				line = line.strip()
				if not line:
					continue
				try:
					record = json.loads(line)
				except json.JSONDecodeError as exc:
					raise ValueError(
						f"Invalid JSON at line {line_number} in {output_path}"
					) from exc
				if not isinstance(record, dict):
					raise ValueError(
						f"Expected a JSON object at line {line_number} in {output_path}"
					)
				index = record.get("question_index")
				if (
					isinstance(index, int)
					and not isinstance(index, bool)
					and index >= 1
				):
					records[index] = record

	records[question_index] = {
		"question": question,
		"question_index": question_index,
		"transformed_query": transformed_query,
	}
	with output_path.open("w", encoding="utf-8") as f:
		for index in sorted(records):
			f.write(json.dumps(records[index], ensure_ascii=False) + "\n")


def _retrieve_reference_corpus_ids(
	corpus_ids: list[int],
	verbose: bool = False,
) -> list[list[int]]:
	if not corpus_ids:
		print("No ranked arXiv CorpusIds; skipping S2AG reference lookup.")
		return []
	print(
		f"Retrieving cited-paper CorpusIds from S2AG for "
		f"{len(corpus_ids)} ranked arXiv paper(s)."
	)
	reference_ids_by_corpus_id = get_reference_corpus_ids(
		corpus_ids,
		max_retries=30,
		verbose=verbose,
		batch_size=300,
	)
	if not isinstance(reference_ids_by_corpus_id, list) or len(reference_ids_by_corpus_id) != len(
		corpus_ids
	):
		raise ValueError("Semantic Scholar did not return references for each ranked paper.")

	reference_ids_by_corpus_id = [
		ids if isinstance(ids, list) else [] for ids in reference_ids_by_corpus_id
	]
	reference_count = len(
		{
			reference_id
			for reference_ids in reference_ids_by_corpus_id
			for reference_id in reference_ids
		}
	)
	print(f"Found {reference_count} unique cited-paper CorpusId(s) in S2AG.")
	return reference_ids_by_corpus_id


def _retrieve_reference_abstracts(
	reference_ids: list[int],
	verbose: bool = False,
) -> dict[int, dict]:
	if not reference_ids:
		print("No cited-paper CorpusIds found; skipping S2AG abstract retrieval.")
		return {}
	print(f"Retrieving abstracts for {len(reference_ids)} cited paper(s) from S2AG.")
	reference_infos = get_papers_info(
		reference_ids,
		fields=["title", "abstract"],
		max_retries=30,
		verbose=verbose,
		batch_size=300,
	)
	if len(reference_infos) != len(reference_ids):
		raise ValueError("Semantic Scholar did not return metadata for each cited paper.")
	reference_by_id = {}
	for reference_id, info in zip(reference_ids, reference_infos, strict=True):
		if not isinstance(info, dict):
			continue
		abstract = info.get("abstract")
		if not isinstance(abstract, str) or not abstract.strip():
			continue
		title = info.get("title")
		reference_by_id[reference_id] = {
			"id": f"CorpusId:{reference_id}",
			"corpusId": reference_id,
			"title": title.strip() if isinstance(title, str) and title.strip() else str(reference_id),
			"abstract": abstract.strip(),
		}
	print(
		f"Retrieved abstracts for {len(reference_by_id)} of "
		f"{len(reference_ids)} cited paper(s) from S2AG."
	)
	return reference_by_id


def _retrieve_batch_reference_papers(
	searches: list[dict],
	verbose: bool = False,
) -> list[list[dict]]:
	corpus_ids = list(
		dict.fromkeys(
			record["paper"]["corpusId"]
			for search in searches
			for record in search["papers"]
			if isinstance(record.get("paper"), dict)
			and isinstance(record["paper"].get("corpusId"), int)
			and not isinstance(record["paper"].get("corpusId"), bool)
			and _arxiv_id_from_entry(record["paper"])
			in {
				ranked_paper["arxiv_id"]
				for ranked_paper in search["ranking"]["results"]
			}
		)
	)
	reference_ids_by_corpus_id = _retrieve_reference_corpus_ids(
		corpus_ids,
		verbose=verbose,
	)

	all_reference_ids = list(
		dict.fromkeys(
			reference_id
			for reference_ids in reference_ids_by_corpus_id
			for reference_id in reference_ids
		)
	)
	reference_by_id = _retrieve_reference_abstracts(
		all_reference_ids,
		verbose=verbose,
	)

	references_by_search = []
	corpus_id_to_index = {
		corpus_id: index for index, corpus_id in enumerate(corpus_ids)
	}
	for search in searches:
		ranked_arxiv_ids = {
			paper["arxiv_id"] for paper in search["ranking"]["results"]
		}
		search_corpus_ids = list(
			dict.fromkeys(
				record["paper"]["corpusId"]
				for record in search["papers"]
				if isinstance(record.get("paper"), dict)
				and isinstance(record["paper"].get("corpusId"), int)
				and not isinstance(record["paper"].get("corpusId"), bool)
				and _arxiv_id_from_entry(record["paper"]) in ranked_arxiv_ids
			)
		)
		reference_papers = []
		seen_reference_ids = set()
		for corpus_id in search_corpus_ids:
			for reference_id in reference_ids_by_corpus_id[corpus_id_to_index[corpus_id]]:
				paper = reference_by_id.get(reference_id)
				if paper is not None and reference_id not in seen_reference_ids:
					reference_papers.append(paper)
					seen_reference_ids.add(reference_id)
		search["reference_papers"] = reference_papers
		references_by_search.append(reference_papers)
	return references_by_search


def _rerank_searches_with_references(
	searches: list[dict],
	embedding_model: AcademicEmbeddingModel,
	top_k: int,
	batch_size: int,
	verbose: bool = False,
) -> None:
	references_by_search = _retrieve_batch_reference_papers(searches, verbose=verbose)
	all_references = list(
		dict.fromkeys(
			paper["corpusId"]
			for references in references_by_search
			for paper in references
		)
	)
	reference_by_id = {
		paper["corpusId"]: paper
		for references in references_by_search
		for paper in references
	}
	if all_references:
		query_embeddings = np.asarray(
			embedding_model.encode_queries(
				[search["transformed_query"] for search in searches],
				batch_size=batch_size,
			),
			dtype=np.float32,
		)
		reference_embeddings = np.asarray(
			embedding_model.encode_passages(
				[reference_by_id[paper_id]["abstract"] for paper_id in all_references],
				batch_size=batch_size,
			),
			dtype=np.float32,
		)
		if query_embeddings.shape != (len(searches), embedding_model.embedding_dim):
			raise ValueError("The model must return one valid embedding per transformed query.")
		if reference_embeddings.shape != (
			len(all_references),
			embedding_model.embedding_dim,
		):
			raise ValueError("The model must return one valid embedding per reference abstract.")
		if not np.isfinite(query_embeddings).all() or not np.isfinite(
			reference_embeddings
		).all():
			raise ValueError("Query and reference embeddings must contain only finite values.")
		query_embeddings /= np.clip(
			np.linalg.norm(query_embeddings, axis=1, keepdims=True),
			1e-12,
			None,
		)
		reference_embeddings /= np.clip(
			np.linalg.norm(reference_embeddings, axis=1, keepdims=True),
			1e-12,
			None,
		)
		reference_index_by_id = {
			paper_id: index for index, paper_id in enumerate(all_references)
		}
		similarities_by_search = [
			{
				paper["corpusId"]: float(
					reference_embeddings[
						reference_index_by_id[paper["corpusId"]]
					]
					@ query_embeddings[search_index]
				)
				for paper in references
			}
			for search_index, references in enumerate(references_by_search)
		]
	else:
		similarities_by_search = [{} for _ in searches]

	for search_index, (search, references) in enumerate(
		zip(searches, references_by_search, strict=True)
	):
		candidates = [
			{
				**paper,
				"source_type": "arxiv",
			}
			for paper in search["ranking"]["results"]
		]
		candidates.extend(
			{
				"paper_id": paper["id"],
				"corpus_id": paper["corpusId"],
				"title": paper["title"],
				"abstract": paper["abstract"],
				"source_type": "reference",
				"cosine_similarity": similarities_by_search[search_index][paper["corpusId"]],
			}
			for paper in references
		)
		candidates.sort(key=lambda paper: paper["cosine_similarity"], reverse=True)
		search["ranking"]["results"] = [
			{**paper, "rank": rank}
			for rank, paper in enumerate(candidates[:top_k], start=1)
		]


def _retrieve_batch_full_texts(
	searches: list[dict],
	verbose: bool = False,
	grobid_config: GrobidConfig | None = None,
) -> list[list[dict]]:
	config = grobid_config or GrobidConfig()
	output_dir = Path(__file__).resolve().parents[1] / "data" / "selected_papers"
	tei_dir = output_dir / "tei"
	text_dir = output_dir / "text"
	tei_dir.mkdir(parents=True, exist_ok=True)
	text_dir.mkdir(parents=True, exist_ok=True)
	documents_by_search: list[list[dict]] = [[] for _ in searches]
	arxiv_jobs = []
	reference_ids = []
	for search_index, search in enumerate(searches):
		for paper in search["ranking"]["results"]:
			if paper.get("source_type") == "reference":
				reference_ids.append(paper["corpus_id"])
			else:
				arxiv_jobs.append((search_index, paper))

	pdf_jobs = []
	for search_index, paper in arxiv_jobs:
		arxiv_id = paper["arxiv_id"]
		pdf_contents = download_selected_papers([f"https://arxiv.org/abs/{arxiv_id}"])
		if not pdf_contents:
			logging.warning("Skipping arXiv:%s because its PDF was unavailable.", arxiv_id)
			continue
		if len(pdf_contents) != 1:
			raise ValueError(
				f"Expected one downloaded PDF for arXiv:{arxiv_id}, received {len(pdf_contents)}."
			)
		pdf_jobs.append((search_index, paper, pdf_contents[0]))

	grobid_jobs = [
		(
			pdf_bytes,
			f"{paper['arxiv_id']}.pdf",
			tei_dir / f"{paper['arxiv_id']}.tei.xml",
			text_dir / f"{paper['arxiv_id']}.txt",
		)
		for _, paper, pdf_bytes in pdf_jobs
	]
	for (search_index, paper, _), full_text in zip(
		pdf_jobs,
		clean_pdf_bytes_batch(grobid_jobs, config),
		strict=True,
	):
		if not full_text.strip():
			continue
		if verbose:
			print(f"Retrieved GROBID full text for arXiv:{paper['arxiv_id']}.")
		documents_by_search[search_index].append(
			{
				"text": full_text,
				"source": paper["title"] or paper["arxiv_id"],
				"source_type": "arxiv_api_search_result",
			}
		)

	if reference_ids:
		full_texts_by_corpus_id = get_papers_full_text(
			list(dict.fromkeys(reference_ids)),
			max_retries=30,
			verbose=verbose,
		)
		for search_index, search in enumerate(searches):
			for paper in search["ranking"]["results"]:
				if paper.get("source_type") != "reference":
					continue
				full_text = full_texts_by_corpus_id.get(str(paper["corpus_id"]))
				if isinstance(full_text, str) and full_text.strip():
					documents_by_search[search_index].append(
						{
							"text": full_text,
							"source": paper["title"],
							"source_type": "citation_reference",
						}
					)
	return documents_by_search


def fetch_and_chunk_papers(
	papers: list[dict],
	splitter: SemanticNodeSplitter,
	api_key: str | None = None,
	verbose: bool = False,
	arxiv_ids: set[str] | None = None,
) -> list[dict]:
	papers_by_arxiv_id: dict[str, dict] = {}
	for record in papers:
		paper = record.get("paper")
		if not isinstance(paper, dict) or not isinstance(paper.get("id"), str):
			logging.debug("Skipping a saved record without an arXiv entry ID.")
			continue

		arxiv_id = _arxiv_id_from_entry(paper)
		if arxiv_ids is not None and arxiv_id not in arxiv_ids:
			continue
		if arxiv_id not in papers_by_arxiv_id:
			papers_by_arxiv_id[arxiv_id] = {
				"arxiv_id": arxiv_id,
				"paper": paper,
				"transformed_queries": [],
			}
		query = record.get("transformed_query")
		if isinstance(query, str) and query and query not in papers_by_arxiv_id[arxiv_id][
			"transformed_queries"
		]:
			papers_by_arxiv_id[arxiv_id]["transformed_queries"].append(query)

	if not papers_by_arxiv_id:
		if arxiv_ids is not None:
			raise ValueError("No arXiv search results matched the selected IDs.")
		raise ValueError("No arXiv search results with arXiv IDs were found.")

	corpus_ids: dict[str, int] = {}
	for arxiv_id, paper_record in papers_by_arxiv_id.items():
		corpus_id = paper_record["paper"].get("corpusId")
		if not isinstance(corpus_id, int) or isinstance(corpus_id, bool):
			logging.warning(
				"Skipping arXiv:%s because its CorpusId was unavailable.",
				arxiv_id,
			)
			continue
		corpus_ids[arxiv_id] = corpus_id
		print(f"Retrieved Semantic Scholar CorpusId:{corpus_id} for arXiv:{arxiv_id}.")

	if not corpus_ids:
		raise ValueError("No arXiv results had a usable Semantic Scholar CorpusId.")

	full_texts_by_corpus_id = get_papers_full_text(
		list(dict.fromkeys(corpus_ids.values())),
		api_key=api_key,
		verbose=verbose,
		max_retries=10,
	)
	chunked_papers: list[dict] = []
	for arxiv_id, corpus_id in corpus_ids.items():
		full_text = full_texts_by_corpus_id.get(str(corpus_id))
		if not isinstance(full_text, str) or not full_text.strip():
			logging.warning("Skipping arXiv:%s because no S2ORC full text was found.", arxiv_id)
			continue

		chunks = splitter.split_text(full_text)
		if not chunks:
			logging.warning("Skipping arXiv:%s because semantic chunking returned no chunks.", arxiv_id)
			continue
		chunked_papers.append(
			{
				**papers_by_arxiv_id[arxiv_id],
				"corpus_id": corpus_id,
				"full_text": full_text,
				"chunks": chunks,
			}
		)

	if not chunked_papers:
		raise ValueError("No full-text papers could be chunked.")
	return chunked_papers


def embed_and_save(
	embedding_model: AcademicEmbeddingModel,
	papers: list[dict],
	output_path: Path,
	batch_size: int,
) -> tuple[int, int]:
	chunk_texts: list[str] = []
	chunk_counts: list[int] = []
	for paper in papers:
		chunks = paper.get("chunks")
		if not isinstance(chunks, list) or any(
			not isinstance(chunk, str) or not chunk.strip() for chunk in chunks
		):
			raise ValueError("Each paper must contain a list of non-empty semantic chunks.")
		chunk_counts.append(len(chunks))
		chunk_texts.extend(chunks)

	if not chunk_texts:
		raise ValueError("No semantic chunks are available to embed.")

	embeddings = np.asarray(
		embedding_model.encode_passages(chunk_texts, batch_size=batch_size),
		dtype=np.float32,
	)
	if (
		embeddings.ndim != 2
		or embeddings.shape[0] != len(chunk_texts)
		or embeddings.shape[1] != embedding_model.embedding_dim
	):
		raise ValueError("The model must return one valid embedding per semantic chunk.")

	output_path.parent.mkdir(parents=True, exist_ok=True)
	chunk_offset = 0
	with output_path.open("w", encoding="utf-8") as f:
		for paper, chunk_count in zip(papers, chunk_counts):
			output_record = {
				key: value for key, value in paper.items() if key != "chunks"
			}
			output_record["chunks"] = [
				{
					"chunk_index": chunk_index,
					"text": paper["chunks"][chunk_index],
					"embedding": embeddings[chunk_offset + chunk_index].tolist(),
				}
				for chunk_index in range(chunk_count)
			]
			f.write(json.dumps(output_record, ensure_ascii=False) + "\n")
			chunk_offset += chunk_count

	return len(papers), len(chunk_texts)


def main() -> None:
	args = parse_args()
	print(f"[INFO] LLM device: {describe_device()}", flush=True)
	if args.batch_size < 1:
		raise ValueError("--batch-size must be at least 1.")
	ranking_top_k = getattr(args, "ranking_top_k", getattr(args, "top_k", 5))
	generation_top_k = getattr(args, "generation_top_k", ranking_top_k)
	if ranking_top_k < 1:
		raise ValueError("--ranking-top-k must be at least 1.")
	if generation_top_k < 1:
		raise ValueError("--generation-top-k must be at least 1.")

	print(f"Loading questions from {args.questions}.")
	questions = load_queries_from_jsonl(args.questions)
	print(f"Loaded {len(questions)} question(s).")
	start_question_index = resolve_start_question_index(
		questions,
		getattr(args, "start_question", None),
	)
	resume_output = getattr(args, "resume_output", False)
	overwrite_output = getattr(args, "overwrite_output", False)
	if resume_output and overwrite_output:
		raise ValueError("--resume-output and --overwrite-output cannot be combined.")
	completed_questions = (
		load_completed_questions(
			args.generation_output,
			input_paths=(args.questions, args.papers),
		)
		if resume_output
		else set()
	)
	pending_question_indices = get_pending_question_indices(
		questions,
		start_question_index,
		completed_questions,
	)
	if resume_output:
		print(
			f"Resuming from output: skipped "
			f"{len(questions) - start_question_index - len(pending_question_indices)} "
			"completed question(s)."
		)
		if not pending_question_indices:
			print("All selected questions already have generated answers.")
			return
	if start_question_index:
		print(
			f"Starting at question {start_question_index + 1}: "
			f"{questions[start_question_index]}"
		)
	if __package__:
		from .model import AcademicEmbeddingModel
	else:
		from model import AcademicEmbeddingModel

	skip_search = getattr(args, "skip_search", False)
	skip_query_transform = getattr(args, "skip_query_transform", False)
	transformed_queries_path = getattr(
		args,
		"transformed_queries",
		Path(__file__).resolve().parents[1]
		/ "data"
		/ "transformed_queries.jsonl",
	)
	transformed_queries_by_index: dict[int, dict] = {}
	reused_query_indices: set[int] = set()
	if skip_query_transform and not skip_search:
		for saved_query in load_transformed_queries_from_jsonl(
			transformed_queries_path
		):
			transformed_queries_by_index[saved_query["question_index"]] = saved_query
	query_indices_to_transform = []
	if not skip_search:
		for index in pending_question_indices:
			question_index = index + 1
			saved_query = transformed_queries_by_index.get(question_index)
			if (
				skip_query_transform
				and saved_query is not None
				and saved_query["question"] == questions[index]
			):
				reused_query_indices.add(question_index)
				continue
			if skip_query_transform and saved_query is None:
				print(
					f"Question {question_index}/{len(questions)}: "
					"no saved transformed query; transforming."
				)
			elif skip_query_transform:
				print(
					f"Question {question_index}/{len(questions)}: "
					"saved transformed query is for a different question; "
					"regenerating."
				)
			else:
				print(f"Question {question_index}/{len(questions)}: transforming query.")
			query_indices_to_transform.append(index)
	if query_indices_to_transform:
		print("Starting query transformation process.")
		transformed_queries = transform_queries_in_subprocess(
			[questions[index] for index in query_indices_to_transform],
			model_name=args.model_name,
			max_new_tokens=args.max_new_tokens,
			temperature=args.temperature,
			max_model_len=args.max_model_len,
			max_num_seqs=args.max_num_seqs,
			gpu_memory_utilization=args.gpu_memory_utilization,
		)
		for index, transformed_query in zip(
			query_indices_to_transform,
			transformed_queries,
			strict=True,
		):
			question_index = index + 1
			question = questions[index]
			save_transformed_query(
				transformed_queries_path,
				question,
				question_index,
				transformed_query,
			)
			transformed_queries_by_index[question_index] = {
				"question": question,
				"question_index": question_index,
				"transformed_query": transformed_query,
			}

	print(f"Loading embedding checkpoint from {args.checkpoint}.")
	embedding_model = AcademicEmbeddingModel.from_checkpoint(
		args.checkpoint,
		device="cuda",
		quantization=args.quantization,
		batch_size=args.batch_size,
	)
	print("Embedding checkpoint loaded.")
	print(f"[INFO] Embedding device: {embedding_model.model.device}")
	print(f"checkpoint: {args.checkpoint}")
	print(f"epoch: {getattr(embedding_model, 'checkpoint_epoch', None)}")
	print(f"embedding_dim: {embedding_model.embedding_dim}")

	similarity_results = (
		load_similarity_results(args.similarity_output) if resume_output else []
	)
	preloaded_papers = load_papers(args.papers) if skip_search else []
	generation_jobs = []
	batch_count = (
		len(pending_question_indices) + args.batch_size - 1
	) // args.batch_size
	for batch_start in range(0, len(pending_question_indices), args.batch_size):
		batch_index = batch_start // args.batch_size + 1
		batch_question_indices = pending_question_indices[
			batch_start : batch_start + args.batch_size
		]
		question_batch = [questions[index] for index in batch_question_indices]
		print(f"Processing question batch {batch_index}/{batch_count}.")
		searches = []
		for question_index_zero, question in zip(
			batch_question_indices,
			question_batch,
			strict=True,
		):
			question_index = question_index_zero + 1
			if skip_search:
				print(f"Question {question_index}/{len(questions)}: loading saved arXiv results.")
				transformed_query, papers = load_saved_search_results(
					preloaded_papers,
					question,
					question_index,
				)
			else:
				saved_query = transformed_queries_by_index[question_index]
				transformed_query = saved_query["transformed_query"]
				if question_index in reused_query_indices:
					print(
						f"Question {question_index}/{len(questions)}: "
						"loading saved transformed query."
					)
				print(f"Question {question_index}/{len(questions)}: searching arXiv.")
				papers_path = build_and_save_default_arxiv_results(
					transformed_query=transformed_query,
					arxiv_max_results=args.arxiv_max_results,
					output_dir=args.papers.parent,
					filename=args.papers.name,
					include_citations=False,
					original_query=question,
					include_corpus_ids=True,
				)
				print(f"papers_path: {papers_path}")
				papers = load_papers(papers_path)
			print(
				f"Question {question_index}/{len(questions)}: "
				f"loaded {len(papers)} arXiv result(s)."
			)
			arxiv_ids = list(
				dict.fromkeys(
					_arxiv_id_from_entry(record["paper"])
					for record in papers
					if isinstance(record.get("paper"), dict)
					and isinstance(record["paper"].get("id"), str)
				)
			)
			if not arxiv_ids:
				raise ValueError(f"No arXiv search results were found for question: {question}")
			searches.append(
				{
					"question": question,
					"transformed_query": transformed_query,
					"papers": papers,
				}
			)

		ranking_records = []
		for search in searches:
			for record in search["papers"]:
				paper = record.get("paper")
				if not isinstance(paper, dict) or not isinstance(paper.get("id"), str):
					continue
				abstract = paper.get("abstract")
				if not isinstance(abstract, str) or not abstract.strip():
					abstract = paper.get("summary")
				if isinstance(abstract, str) and abstract.strip():
					ranking_records.append(
						{
							"question": search["transformed_query"],
							"paper": {**paper, "abstract": abstract.strip()},
						}
					)
		print(f"Batch {batch_index}/{batch_count}: ranking papers.")
		transformed_queries = [search["transformed_query"] for search in searches]
		batch_rankings = rank_papers_by_abstract_similarity(
			embedding_model,
			transformed_queries,
			ranking_records,
			_INITIAL_RANKING_TOP_K,
			args.batch_size,
		)
		for search, ranking in zip(searches, batch_rankings, strict=True):
			search["ranking"] = ranking
		_rerank_searches_with_references(
			searches,
			embedding_model,
			ranking_top_k,
			args.batch_size,
			verbose=args.verbose,
		)
		for search in searches:
			question = search["question"]
			ranking = search["ranking"]
			ranking["question"] = question
			ranking["transformed_query"] = search["transformed_query"]
			similarity_results.append(ranking)
			for paper in ranking["results"]:
				print(
					f"{paper['rank']}. {paper['title']} "
					f"(cosine_similarity={paper['cosine_similarity']:.6f})"
				)

		print(f"Batch {batch_index}/{batch_count}: retrieving selected full texts.")
		documents_by_search = _retrieve_batch_full_texts(
			searches,
			verbose=args.verbose,
			grobid_config=GrobidConfig(
				base_url=getattr(args, "grobid_url", GrobidConfig().base_url),
				timeout_sec=getattr(
					args,
					"grobid_timeout",
					GrobidConfig().timeout_sec,
				),
				retries=getattr(args, "grobid_retries", GrobidConfig().retries),
				batch_size=getattr(
					args,
					"grobid_batch_size",
					GrobidConfig().batch_size,
				),
			),
		)
		for question_index_zero, question, question_documents in zip(
			batch_question_indices,
			question_batch,
			documents_by_search,
			strict=True,
		):
			question_index = question_index_zero + 1
			if not question_documents:
				raise ValueError(f"No full-text papers were found for question: {question}")

			if overwrite_output:
				prepare_generation_output(
					args.generation_output,
					overwrite=True,
					input_paths=(args.questions, args.papers),
				)
				overwrite_output = False
			print(f"Question {question_index}/{len(questions)}: generating answer.")
			selected_chunks = prepare_generation_chunks(
				question,
				question_documents,
				embedding_model,
				top_k=generation_top_k,
				batch_size=args.batch_size,
			)
			generation_jobs.append(
				{
					"question": question,
					"chunks": selected_chunks,
					"completion_message": (
						f"Question {question_index}/{len(questions)}: completed."
					),
				}
			)

	print(f"Saving similarity results to {args.similarity_output}.")
	save_similarity_results(similarity_results, args.similarity_output)
	print(f"similarity_output: {args.similarity_output}")
	if generation_jobs:
		print("Embedding and search process completed; releasing GPU memory.")
		del embedding_model
		clear_cuda_cache()
		print("Starting answer generation process.")
		generate_answers_in_subprocess(
			generation_jobs,
			model_name=args.model_name,
			temperature=args.temperature,
			max_new_tokens=args.max_new_tokens,
			max_input_tokens=args.max_input_tokens,
			max_model_len=args.max_model_len,
			max_num_seqs=args.max_num_seqs,
			gpu_memory_utilization=args.gpu_memory_utilization,
			output_path=args.generation_output,
		)
	print("Pipeline completed.")


def dispatch(argv: list[str] | None = None) -> None:
	script_args = list(sys.argv[1:] if argv is None else argv)
	script_args = configure_gpu_argument(script_args)
	sys.argv = [sys.argv[0], *script_args]
	main()


if __name__ == "__main__":
	dispatch()
