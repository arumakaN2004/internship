import unittest

import torch

from src.metric import cosine_similarity_loss, mnrl_loss


class MetricTests(unittest.TestCase):
	def test_mnrl_loss_tracks_gradients(self) -> None:
		query_embeddings = torch.tensor(
			[[1.0, 0.0], [0.0, 1.0]],
			requires_grad=True,
		)
		document_embeddings = torch.tensor(
			[[1.0, 0.0], [0.0, 1.0]],
			requires_grad=True,
		)

		loss = mnrl_loss(
			query_embeddings,
			document_embeddings,
			temperature=1.0,
		)

		self.assertTrue(torch.isfinite(loss))
		self.assertGreater(loss.item(), 0.0)
		loss.backward()
		self.assertIsNotNone(query_embeddings.grad)
		self.assertIsNotNone(document_embeddings.grad)

	def test_cosine_loss_is_zero_for_aligned_embeddings(self) -> None:
		query_embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
		document_embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

		loss = cosine_similarity_loss(query_embeddings, document_embeddings)

		self.assertAlmostEqual(loss.item(), 0.0, places=6)

	def test_cosine_loss_penalizes_misaligned_pairs(self) -> None:
		query_embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
		document_embeddings = torch.tensor([[-1.0, 0.0], [0.0, -1.0]])

		loss = cosine_similarity_loss(query_embeddings, document_embeddings)

		self.assertAlmostEqual(loss.item(), 2.0, places=6)

	def test_rejects_mismatched_batch_sizes(self) -> None:
		with self.assertRaises(ValueError):
			mnrl_loss(torch.ones(2, 3), torch.ones(1, 3))
		with self.assertRaises(ValueError):
			cosine_similarity_loss(torch.ones(2, 3), torch.ones(1, 3))


if __name__ == "__main__":
	unittest.main()
