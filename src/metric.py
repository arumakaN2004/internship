from __future__ import annotations

import math
from typing import Callable, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import AnswerRelevancy, ContextRelevance, Faithfulness


def pairwise_l2_distance(
	query_embeddings: torch.Tensor,
	document_embeddings: torch.Tensor,
) -> torch.Tensor:
	"""Compute all-pairs L2 (Euclidean) distances between embedding rows.

	Args:
		query_embeddings: Tensor of shape [num_queries, dim].
		document_embeddings: Tensor of shape [num_documents, dim].

	Returns:
		Tensor of shape [num_queries, num_documents]. Entry ``[i, j]`` is
		the L2 distance between query vector i and document vector j.
	"""
	if query_embeddings.ndim != 2 or document_embeddings.ndim != 2:
		raise ValueError("Both inputs must be 2D tensors with shape [count, dim].")
	if query_embeddings.size(1) != document_embeddings.size(1):
		raise ValueError("Embedding dimensions of query and document tensors must match.")
	if query_embeddings.size(0) == 0:
		raise ValueError("query_embeddings must contain at least one vector.")
	if document_embeddings.size(0) == 0:
		raise ValueError("document_embeddings must contain at least one vector.")
	if query_embeddings.device != document_embeddings.device:
		raise ValueError("query_embeddings and document_embeddings must be on the same device.")
	if not torch.is_floating_point(query_embeddings) or not torch.is_floating_point(document_embeddings):
		raise TypeError("Embedding tensors must have a floating-point dtype.")
	if query_embeddings.dtype != document_embeddings.dtype:
		document_embeddings = document_embeddings.to(dtype=query_embeddings.dtype)

	return torch.cdist(query_embeddings, document_embeddings, p=2)


def pairwise_cosine_similarity(
	query_embeddings: torch.Tensor,
	document_embeddings: torch.Tensor,
) -> torch.Tensor:
	"""Compute all-pairs cosine similarities between query/doc embedding rows.

	Args:
		query_embeddings: Tensor of shape [num_queries, dim].
		document_embeddings: Tensor of shape [num_documents, dim].

	Returns:
		Tensor of shape [num_queries, num_documents] where each entry is
		the cosine similarity between one query and one document vector.
	"""
	if query_embeddings.ndim != 2 or document_embeddings.ndim != 2:
		raise ValueError("Both inputs must be 2D tensors with shape [count, dim].")
	if query_embeddings.size(1) != document_embeddings.size(1):
		raise ValueError("Embedding dimensions of query and document tensors must match.")
	if query_embeddings.size(0) == 0:
		raise ValueError("query_embeddings must contain at least one vector.")
	if document_embeddings.size(0) == 0:
		raise ValueError("document_embeddings must contain at least one vector.")

	query_norm = F.normalize(query_embeddings, p=2, dim=1)
	doc_norm = F.normalize(document_embeddings, p=2, dim=1)
	return torch.matmul(query_norm, doc_norm.T)


def binary_cross_entropy_from_similarity(
	similarity: torch.Tensor,
	labels: torch.Tensor,
) -> torch.Tensor:
	"""Compute binary cross-entropy loss from similarity logits and 0/1 labels.

	Args:
		similarity: Similarity logits with any shape.
		labels: Binary labels (0/1) with the same shape as similarity.

	Returns:
		A scalar loss tensor.
	"""
	if similarity.numel() == 0:
		raise ValueError("similarity must contain at least one element.")
	if labels.shape != similarity.shape:
		raise ValueError("labels must have the same shape as similarity.")

	labels_float = labels.to(device=similarity.device, dtype=similarity.dtype)
	return F.binary_cross_entropy_with_logits(similarity, labels_float)


def CEloss(
	similarity: torch.Tensor,
	labels: torch.Tensor,
) -> torch.Tensor:
	"""Backward-compatible alias for binary cross-entropy loss."""
	return binary_cross_entropy_from_similarity(similarity, labels)


def infonce_loss(
	query_embeddings: torch.Tensor,
	document_embeddings: torch.Tensor,
	temperature: float = 0.05,
	normalize: bool = True,
) -> torch.Tensor:
	"""Compute InfoNCE loss for aligned query-document pairs.

	Args:
		query_embeddings: Tensor of shape [batch_size, dim].
		document_embeddings: Tensor of shape [batch_size, dim].
		temperature: Softmax temperature for similarity logits.
		normalize: Whether to L2-normalize embeddings before similarity.

	Returns:
		A scalar tensor containing the InfoNCE loss.
	"""
	if query_embeddings.ndim != 2 or document_embeddings.ndim != 2:
		raise ValueError("Both inputs must be 2D tensors with shape [batch_size, dim].")
	if query_embeddings.size(0) != document_embeddings.size(0):
		raise ValueError("Batch sizes of query and document embeddings must match.")
	if query_embeddings.size(1) != document_embeddings.size(1):
		raise ValueError("Embedding dimensions of query and document tensors must match.")
	if query_embeddings.size(0) == 0:
		raise ValueError("Batch size must be greater than 0.")
	if temperature <= 0:
		raise ValueError("temperature must be greater than 0.")

	if normalize:
		query_embeddings = F.normalize(query_embeddings, p=2, dim=1)
		document_embeddings = F.normalize(document_embeddings, p=2, dim=1)

	logits = torch.matmul(query_embeddings, document_embeddings.T) / temperature
	labels = torch.arange(logits.size(0), device=logits.device)
	return F.cross_entropy(logits, labels)


def mnrl_loss(
	query_embeddings: torch.Tensor,
	document_embeddings: torch.Tensor,
	temperature: float = 0.05,
) -> torch.Tensor:
	"""Compute Multiple Negatives Ranking Loss for aligned embeddings.

	Args:
		query_embeddings: Tensor of shape [batch_size, dim].
		document_embeddings: Tensor of shape [batch_size, dim].
		temperature: Softmax temperature used by the MNRL objective.

	Returns:
		A scalar tensor containing the MNRL loss.
	"""
	return infonce_loss(
		query_embeddings,
		document_embeddings,
		temperature=temperature,
		normalize=True,
	)


def cosine_similarity_loss(
	query_embeddings: torch.Tensor,
	document_embeddings: torch.Tensor,
) -> torch.Tensor:
	"""Compute mean cosine distance (1 - cosine similarity) for aligned pairs."""
	if query_embeddings.ndim != 2 or document_embeddings.ndim != 2:
		raise ValueError("Both inputs must be 2D tensors with shape [batch_size, dim].")
	if query_embeddings.size(0) != document_embeddings.size(0):
		raise ValueError("Batch sizes of query and document embeddings must match.")

	cosine_similarities = pairwise_cosine_similarity(
		query_embeddings,
		document_embeddings,
	).diagonal()
	return (1.0 - cosine_similarities).mean()


def recall_at_100(
	predicted_doc_ids: Sequence[Sequence[str]],
	relevant_doc_ids: Sequence[set[str]],
) -> float:
	"""Compute the mean Recall@100 across queries.

	Args:
		predicted_doc_ids: Ranked document-id lists for each query.
		relevant_doc_ids: Relevant-document sets for each query.

	Returns:
		The average recall@100 value over all queries.
	"""
	if not predicted_doc_ids and not relevant_doc_ids:
		return 0.0
	if len(predicted_doc_ids) != len(relevant_doc_ids):
		raise ValueError("predicted_doc_ids and relevant_doc_ids must have the same length.")

	recall_values: list[float] = []
	for ranked_ids, relevant_set in zip(predicted_doc_ids, relevant_doc_ids):
		if not relevant_set:
			recall_values.append(0.0)
			continue
		retrieved_relevant = set(ranked_ids[:100]) & relevant_set
		recall_values.append(len(retrieved_relevant) / len(relevant_set))
	return float(sum(recall_values) / len(recall_values)) if recall_values else 0.0


def ndcg_at_10(
	predicted_doc_ids: Sequence[Sequence[str]],
	relevance_by_query: Sequence[Mapping[str, float]],
) -> float:
	"""Compute the mean nDCG@10 across queries using graded relevance scores.

	Args:
		predicted_doc_ids: Ranked document-id lists for each query.
		relevance_by_query: Mapping from doc_id to relevance score for each query.

	Returns:
		The average nDCG@10 value over all queries.
	"""
	if not predicted_doc_ids and not relevance_by_query:
		return 0.0
	if len(predicted_doc_ids) != len(relevance_by_query):
		raise ValueError("predicted_doc_ids and relevance_by_query must have the same length.")

	ndcg_values: list[float] = []
	for ranked_ids, relevance_map in zip(predicted_doc_ids, relevance_by_query):
		if not relevance_map:
			ndcg_values.append(0.0)
			continue

		def dcg(doc_list: Sequence[str], rel_map: Mapping[str, float], k: int) -> float:
			score = 0.0
			for rank, doc_id in enumerate(doc_list[:k], start=1):
				relevance = float(rel_map.get(doc_id, 0.0))
				if relevance <= 0:
					continue
				score += (2.0 ** relevance - 1.0) / math.log2(rank + 1)
			return score

		ideal_relevance = sorted(relevance_map.values(), reverse=True)[:10]
		ideal_dcg = sum((2.0 ** rel - 1.0) / math.log2(rank + 1) for rank, rel in enumerate(ideal_relevance, start=1))
		if ideal_dcg == 0.0:
			ndcg_values.append(0.0)
			continue
		ndcg_values.append(dcg(ranked_ids, relevance_map, 10) / ideal_dcg)
	return float(sum(ndcg_values) / len(ndcg_values)) if ndcg_values else 0.0


async def calculate_faithfulness(
	user_input: str,
	response: str,
	retrieved_contexts: Sequence[str],
	*,
	llm: InstructorBaseRagasLLM,
) -> float:
	"""Calculate Ragas faithfulness for a response against retrieved contexts."""
	result = await Faithfulness(llm=llm).ascore(
		user_input=user_input,
		response=response,
		retrieved_contexts=list(retrieved_contexts),
	)
	return result.value


async def calculate_answer_relevance(
	user_input: str,
	response: str,
	*,
	llm: InstructorBaseRagasLLM,
	embeddings: BaseRagasEmbedding,
) -> float:
	"""Calculate Ragas answer relevance for a response and its question."""
	result = await AnswerRelevancy(llm=llm, embeddings=embeddings).ascore(
		user_input=user_input,
		response=response,
	)
	return result.value


async def calculate_context_relevance(
	user_input: str,
	retrieved_contexts: Sequence[str],
	*,
	llm: InstructorBaseRagasLLM,
) -> float:
	"""Calculate Ragas context relevance for retrieved contexts and a question."""
	result = await ContextRelevance(llm=llm).ascore(
		user_input=user_input,
		retrieved_contexts=list(retrieved_contexts),
	)
	return result.value
