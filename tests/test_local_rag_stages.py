import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.RAG_generator import prepare_generation_chunks


class LocalRAGStageTests(unittest.TestCase):
	def test_embedding_stage_embeds_document_chunks_and_query_without_loading_llm(self):
		class FakeEmbeddingModel:
			embedding_dim = 2
			encode_passages = Mock(
				return_value=np.array([[1.0, 0.0]], dtype=np.float32)
			)
			encode_queries = Mock(
				return_value=np.array([[1.0, 0.0]], dtype=np.float32)
			)

		embedding_model = FakeEmbeddingModel()
		document_chunks = [
			{"text": "Full-text passage", "source": "paper", "chunk_index": 0}
		]

		with (
			patch("src.RAG_generator.chunk_documents", return_value=document_chunks) as chunk,
			patch("src.RAG_generator.RAGGenerator") as generator_factory,
		):
			selected = prepare_generation_chunks(
				"Research question",
				[{"text": "Full paper body", "source": "paper"}],
				embedding_model,
				top_k=1,
			)

		chunk.assert_called_once()
		embedding_model.encode_passages.assert_called_once_with(
			["Full-text passage"],
			batch_size=32,
		)
		embedding_model.encode_queries.assert_called_once_with(
			["Research question"],
			batch_size=32,
		)
		generator_factory.assert_not_called()
		self.assertEqual(
			selected,
			[
				{
					"text": "Full-text passage",
					"source": "paper",
					"chunk_index": 0,
					"cosine_similarity": 1.0,
				}
			],
		)


if __name__ == "__main__":
	unittest.main()
