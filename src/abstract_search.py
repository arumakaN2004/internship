from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

try:
	from .dataloader.search_papers import _arxiv_id_from_entry
except ImportError:
	from dataloader.search_papers import _arxiv_id_from_entry

if TYPE_CHECKING:
	from .model import AcademicEmbeddingModel


def rank_papers_by_abstract_similarity(
	embedding_model: AcademicEmbeddingModel,
	questions: list[str],
	papers: list[dict],
	top_k: int,
	batch_size: int,
	question_embeddings: np.ndarray | None = None,
) -> list[dict]:
	if top_k < 1:
		raise ValueError("top_k must be at least 1.")
	if not questions:
		raise ValueError("At least one question is required.")

	papers_by_arxiv_id: dict[str, dict] = {}
	question_paper_ids: dict[str, list[str]] = {question: [] for question in questions}
	question_paper_id_sets: dict[str, set[str]] = {question: set() for question in questions}
	for record in papers:
		paper = record.get("paper")
		if not isinstance(paper, dict) or not isinstance(paper.get("id"), str):
			continue

		abstract = str(paper.get("abstract", paper.get("summary", ""))).strip()
		title = str(paper.get("title", "")).strip()
		if not abstract or not title:
			logging.warning("Skipping an arXiv result without a title or abstract.")
			continue

		question = record.get("question")
		if not isinstance(question, str):
			if len(questions) > 1:
				raise ValueError(
					"Paper records must include their originating 'question' when "
					"ranking multiple questions. Rerun the arXiv search to regenerate them."
				)
			question = questions[0]
		if question not in question_paper_ids:
			continue

		arxiv_id = _arxiv_id_from_entry(paper)
		papers_by_arxiv_id.setdefault(
			arxiv_id,
			{
				"arxiv_id": arxiv_id,
				"title": title,
				"abstract": abstract,
			},
		)
		if arxiv_id not in question_paper_id_sets[question]:
			question_paper_ids[question].append(arxiv_id)
			question_paper_id_sets[question].add(arxiv_id)

	if not papers_by_arxiv_id:
		raise ValueError("No arXiv papers with both titles and abstracts were found.")
	for question, arxiv_ids in question_paper_ids.items():
		if not arxiv_ids:
			raise ValueError(f"No search-result abstracts were found for question: {question}")

	unique_papers = list(papers_by_arxiv_id.values())
	abstract_embeddings = np.asarray(
		embedding_model.encode_passages(
			[paper["abstract"] for paper in unique_papers],
			batch_size=batch_size,
		),
		dtype=np.float32,
	)
	if question_embeddings is None:
		question_embeddings = np.asarray(
			embedding_model.encode_queries(questions, batch_size=batch_size),
			dtype=np.float32,
		)
	else:
		question_embeddings = np.asarray(question_embeddings, dtype=np.float32)
	if (
		abstract_embeddings.ndim != 2
		or abstract_embeddings.shape[0] != len(unique_papers)
		or abstract_embeddings.shape[1] != embedding_model.embedding_dim
	):
		raise ValueError("The model must return one valid embedding per paper abstract.")
	if (
		question_embeddings.ndim != 2
		or question_embeddings.shape[0] != len(questions)
		or question_embeddings.shape[1] != embedding_model.embedding_dim
	):
		raise ValueError("The model must return one valid embedding per question.")
	if not np.isfinite(question_embeddings).all():
		raise ValueError("Question embeddings must contain only finite values.")
	if not np.isfinite(abstract_embeddings).all():
		raise ValueError("Abstract embeddings must contain only finite values.")

	abstract_norms = np.linalg.norm(abstract_embeddings, axis=1, keepdims=True)
	question_norms = np.linalg.norm(question_embeddings, axis=1, keepdims=True)
	normalized_abstracts = abstract_embeddings / np.clip(abstract_norms, 1e-12, None)
	normalized_questions = question_embeddings / np.clip(question_norms, 1e-12, None)
	paper_index_by_id = {
		paper["arxiv_id"]: index for index, paper in enumerate(unique_papers)
	}

	results = []
	for question_index, question in enumerate(questions):
		candidate_indices = [
			paper_index_by_id[arxiv_id] for arxiv_id in question_paper_ids[question]
		]
		similarities = (
			normalized_abstracts[candidate_indices] @ normalized_questions[question_index]
		)
		top_positions = np.argsort(-similarities, kind="stable")[
			: min(top_k, len(candidate_indices))
		]
		results.append(
			{
				"question": question,
				"results": [
					{
						"rank": rank,
						"arxiv_id": unique_papers[candidate_indices[int(position)]]["arxiv_id"],
						"title": unique_papers[candidate_indices[int(position)]]["title"],
						"abstract": unique_papers[candidate_indices[int(position)]]["abstract"],
						"cosine_similarity": float(similarities[position]),
					}
					for rank, position in enumerate(top_positions, start=1)
				],
			}
		)
	return results


def rank_search_result_abstracts(
	embedding_model: AcademicEmbeddingModel,
	transformed_query: str,
	papers: list[dict],
	abstracts: list[str | None],
	top_k: int,
	batch_size: int,
) -> dict:
	if top_k < 1:
		raise ValueError("top_k must be at least 1.")
	if len(papers) != len(abstracts):
		raise ValueError("Each arXiv result must have one matching Semantic Scholar abstract.")

	candidates: list[dict] = []
	seen_arxiv_ids: set[str] = set()
	for record, abstract in zip(papers, abstracts):
		paper = record.get("paper")
		if not isinstance(paper, dict) or not isinstance(paper.get("id"), str):
			continue
		arxiv_id = _arxiv_id_from_entry(paper)
		if arxiv_id in seen_arxiv_ids or not isinstance(abstract, str) or not abstract.strip():
			continue
		seen_arxiv_ids.add(arxiv_id)
		candidates.append(
			{
				"arxiv_id": arxiv_id,
				"title": str(paper.get("title", "")).strip(),
				"abstract": abstract.strip(),
			}
		)

	if not candidates:
		raise ValueError("No search-result abstracts were available for ranking.")

	query_embeddings = np.asarray(
		embedding_model.encode_queries([transformed_query], batch_size=batch_size),
		dtype=np.float32,
	)
	abstract_embeddings = np.asarray(
		embedding_model.encode_passages(
			[candidate["abstract"] for candidate in candidates],
			batch_size=batch_size,
		),
		dtype=np.float32,
	)
	if query_embeddings.shape != (1, embedding_model.embedding_dim):
		raise ValueError("The model must return one valid embedding for the transformed query.")
	if abstract_embeddings.shape != (len(candidates), embedding_model.embedding_dim):
		raise ValueError("The model must return one valid embedding per paper abstract.")
	if not np.isfinite(query_embeddings).all() or not np.isfinite(abstract_embeddings).all():
		raise ValueError("Query and abstract embeddings must contain only finite values.")

	query_embedding = query_embeddings[0]
	query_embedding = query_embedding / max(float(np.linalg.norm(query_embedding)), 1e-12)
	abstract_norms = np.linalg.norm(abstract_embeddings, axis=1, keepdims=True)
	normalized_abstracts = abstract_embeddings / np.clip(abstract_norms, 1e-12, None)
	similarities = normalized_abstracts @ query_embedding
	top_positions = np.argsort(-similarities, kind="stable")[: min(top_k, len(candidates))]
	return {
		"transformed_query": transformed_query,
		"results": [
			{
				"rank": rank,
				**candidates[int(position)],
				"cosine_similarity": float(similarities[position]),
			}
			for rank, position in enumerate(top_positions, start=1)
		],
	}


def save_similarity_results(results: list[dict], output_path: Path) -> None:
	output_path.parent.mkdir(parents=True, exist_ok=True)
	with output_path.open("w", encoding="utf-8") as file:
		for result in results:
			file.write(json.dumps(result, ensure_ascii=False) + "\n")


def load_similarity_results(input_path: Path) -> list[dict]:
	if not input_path.exists():
		return []

	results = []
	with input_path.open(encoding="utf-8") as file:
		for line_number, line in enumerate(file, start=1):
			if not line.strip():
				continue
			try:
				result = json.loads(line)
			except json.JSONDecodeError as error:
				raise ValueError(
					f"Invalid similarity result JSON at "
					f"{input_path}:{line_number}."
				) from error
			if not isinstance(result, dict):
				raise ValueError(
					f"Similarity result at {input_path}:{line_number} "
					"must be a JSON object."
				)
			results.append(result)
	return results