import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.train import _compute_loss, _encode_batch, _save_checkpoint, get_args_from_script


class TrainModelTests(unittest.TestCase):
	def test_loss_fn_choices_are_mnrl_and_cosine_sim(self) -> None:
		for loss_name in ("mnrl", "cosine_sim"):
			with self.subTest(loss_name=loss_name):
				with patch.object(sys, "argv", ["train.py", "--loss_fn", loss_name]):
					args = get_args_from_script()
				self.assertEqual(args.loss_fn, loss_name)

	def test_batch_size_can_be_set_with_hyphen_or_underscore_option(self) -> None:
		for option in ("--batch_size", "--batch-size"):
			with self.subTest(option=option):
				with patch.object(sys, "argv", ["train.py", option, "12"]):
					args = get_args_from_script()
				self.assertEqual(args.batch_size, 12)

	def test_checkpoint_output_directory_can_be_set(self) -> None:
		with patch.object(sys, "argv", ["train.py", "--output_dir", "checkpoints/custom"]):
			args = get_args_from_script()
		self.assertEqual(args.output_dir, "checkpoints/custom")

	def test_compute_loss_delegates_to_metric_functions(self) -> None:
		query_embeddings = torch.ones(2, 3)
		answer_embeddings = torch.ones(2, 3)
		expected_loss = torch.tensor(1.0)

		with patch("src.train.mnrl_loss", return_value=expected_loss) as mnrl:
			loss = _compute_loss("mnrl", query_embeddings, answer_embeddings, 0.2)
		self.assertIs(loss, expected_loss)
		mnrl.assert_called_once_with(query_embeddings, answer_embeddings, temperature=0.2)

		with patch("src.train.cosine_similarity_loss", return_value=expected_loss) as cosine:
			loss = _compute_loss("cosine_sim", query_embeddings, answer_embeddings, 0.2)
		self.assertIs(loss, expected_loss)
		cosine.assert_called_once_with(query_embeddings, answer_embeddings)

	def test_checkpoint_path_includes_loss_function(self) -> None:
		class FakeEmbeddingModel:
			def save(self, output_dir) -> None:
				output_dir.mkdir(parents=True)

		args = argparse.Namespace(loss_fn="mnrl", qa_path="data/QA.jsonl")
		with tempfile.TemporaryDirectory() as temporary_dir:
			checkpoint_dir = _save_checkpoint(
				FakeEmbeddingModel(),
				args,
				epoch=3,
				epoch_loss=0.25,
				project_root=Path(temporary_dir),
			)

			self.assertEqual(
				checkpoint_dir,
				Path(temporary_dir) / "snap" / "mnrl" / "epoch_3",
			)
			self.assertTrue((checkpoint_dir / "training_meta.json").is_file())

	def test_checkpoint_uses_configured_output_directory(self) -> None:
		class FakeEmbeddingModel:
			def save(self, output_dir) -> None:
				output_dir.mkdir(parents=True)

		args = argparse.Namespace(
			loss_fn="mnrl",
			qa_path="data/QA.jsonl",
			output_dir="custom_checkpoints",
		)
		with tempfile.TemporaryDirectory() as temporary_dir:
			checkpoint_dir = _save_checkpoint(
				FakeEmbeddingModel(),
				args,
				epoch=2,
				epoch_loss=0.25,
				project_root=Path(temporary_dir),
			)

			self.assertEqual(
				checkpoint_dir,
				Path(temporary_dir) / "custom_checkpoints" / "epoch_2",
			)
			self.assertTrue((checkpoint_dir / "training_meta.json").is_file())

	def test_batch_encoding_tracks_gradients_when_called_under_no_grad(self) -> None:
		class TinyModel(torch.nn.Module):
			def __init__(self) -> None:
				super().__init__()
				self.scale = torch.nn.Parameter(torch.tensor(2.0))

			def tokenize(self, texts: list[str]) -> dict[str, torch.Tensor]:
				return {"values": torch.ones(len(texts))}

			def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
				return {"sentence_embedding": features["values"] * self.scale}

		model = TinyModel()
		with torch.no_grad():
			embeddings = _encode_batch(model, ["question"], "cpu")

		embeddings.sum().backward()

		self.assertIsNotNone(model.scale.grad)
		self.assertEqual(model.scale.grad.item(), 1.0)


if __name__ == "__main__":
	unittest.main()
