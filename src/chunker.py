from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass(frozen=True)
class SplitterConfig:
	embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
	batch_size: int = 32
	max_length: int = 256
	similarity_threshold: float = 0.45
	min_sentences_per_node: int = 3
	max_sentences_per_node: int = 8
	normalize_embeddings: bool = True
	device: str | None = None


class SentenceEmbedder(Protocol):
	def encode(self, texts: list[str]) -> torch.Tensor: ...


class SemanticNodeSplitter:
	"""Semantic splitter based on adjacent-sentence embedding similarity."""

	def __init__(self, embedder: SentenceEmbedder, cfg: SplitterConfig) -> None:
		self.embedder = embedder
		self.cfg = cfg

	@staticmethod
	def _sentence_split(text: str) -> list[str]:
		clean = re.sub(r"\s+", " ", text).strip()
		if not clean:
			return []
		sentences = re.split(r"(?<=[.!?])\s+", clean)
		return [sentence.strip() for sentence in sentences if sentence.strip()]

	def split_text(self, text: str) -> list[str]:
		sentences = self._sentence_split(text)
		if not sentences:
			return []
		if len(sentences) <= self.cfg.min_sentences_per_node:
			return [" ".join(sentences)]

		embeddings = self.embedder.encode(sentences)
		nodes: list[str] = []
		current: list[str] = [sentences[0]]

		for index in range(1, len(sentences)):
			similarity = torch.dot(embeddings[index - 1], embeddings[index]).item()
			should_split = (
				len(current) >= self.cfg.min_sentences_per_node
				and (
					similarity < self.cfg.similarity_threshold
					or len(current) >= self.cfg.max_sentences_per_node
				)
			)

			if should_split:
				nodes.append(" ".join(current).strip())
				current = [sentences[index]]
			else:
				current.append(sentences[index])

		if current:
			nodes.append(" ".join(current).strip())

		return [node for node in nodes if node]
