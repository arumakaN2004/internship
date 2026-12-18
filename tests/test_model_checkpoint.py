import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


class FakeSentenceTransformer:
	loaded_paths: list[str] = []
	loaded_kwargs: list[dict] = []

	def __init__(
		self,
		model_name_or_path: str,
		*,
		device: str | None = None,
		**kwargs,
	) -> None:
		self.loaded_paths.append(model_name_or_path)
		self.loaded_kwargs.append(kwargs)
		self.max_seq_length = 0
		self.loaded_state_dict = None

	def get_sentence_embedding_dimension(self) -> int:
		return 4

	def load_state_dict(self, state_dict: dict) -> None:
		self.loaded_state_dict = state_dict


sentence_transformers_stub = types.ModuleType("sentence_transformers")
sentence_transformers_stub.SentenceTransformer = FakeSentenceTransformer
try:
	__import__("sentence_transformers")
except ModuleNotFoundError as exc:
	if exc.name != "sentence_transformers":
		raise
	sys.modules["sentence_transformers"] = sentence_transformers_stub
from src.model import AcademicEmbeddingModel, EmbeddingModelConfig


class ModelCheckpointTests(unittest.TestCase):
	def test_encode_passages_forwards_batch_size(self) -> None:
		with patch("src.model.SentenceTransformer", FakeSentenceTransformer):
			model = AcademicEmbeddingModel(EmbeddingModelConfig(model_name_or_path="base"))

		embeddings = np.zeros((1, model.embedding_dim), dtype=np.float32)
		with patch.object(model, "encode_texts", return_value=embeddings) as encode_texts:
			result = model.encode_passages(["abstract"], batch_size=7)

		encode_texts.assert_called_once_with(["abstract"], batch_size=7)
		self.assertIs(result, embeddings)

	def test_quantization_is_passed_to_sentence_transformer(self) -> None:
		class FakeBitsAndBytesConfig:
			def __init__(self, **kwargs) -> None:
				self.kwargs = kwargs

		transformers_stub = types.ModuleType("transformers")
		transformers_stub.BitsAndBytesConfig = FakeBitsAndBytesConfig
		for mode, expected_kwargs in (
			("8bit", {"load_in_8bit": True}),
			("4bit", {"load_in_4bit": True}),
		):
			with self.subTest(mode=mode):
				FakeSentenceTransformer.loaded_kwargs = []
				with (
					patch("src.model.SentenceTransformer", FakeSentenceTransformer),
					patch.dict(sys.modules, {"transformers": transformers_stub}),
				):
					AcademicEmbeddingModel(
						EmbeddingModelConfig(model_name_or_path="base", quantization=mode)
					)

				quantization_config = FakeSentenceTransformer.loaded_kwargs[-1]["model_kwargs"][
					"quantization_config"
				]
				self.assertEqual(quantization_config.kwargs, expected_kwargs)

	def test_loads_latest_epoch_from_snap_directory(self) -> None:
		FakeSentenceTransformer.loaded_paths = []
		with tempfile.TemporaryDirectory() as temporary_dir:
			snap_dir = Path(temporary_dir) / "snap"
			for epoch in (2, 11):
				checkpoint_dir = snap_dir / f"epoch_{epoch}"
				checkpoint_dir.mkdir(parents=True)
				(checkpoint_dir / "modules.json").write_text("[]", encoding="utf-8")
				(checkpoint_dir / "training_meta.json").write_text(
					json.dumps({"epoch": epoch, "args": {"model_name": "base"}}),
					encoding="utf-8",
				)

			with patch("src.model.SentenceTransformer", FakeSentenceTransformer):
				model = AcademicEmbeddingModel.from_checkpoint(snap_dir)

		self.assertEqual(
			FakeSentenceTransformer.loaded_paths,
			[str(snap_dir / "epoch_11")],
		)
		self.assertEqual(model.checkpoint_epoch, 11)
		self.assertEqual(model.checkpoint_args, {"model_name": "base"})

	def test_loads_latest_epoch_from_loss_function_subdirectories(self) -> None:
		FakeSentenceTransformer.loaded_paths = []
		with tempfile.TemporaryDirectory() as temporary_dir:
			snap_dir = Path(temporary_dir) / "snap"
			for loss_fn, epoch in (("mnrl", 5), ("cosine_sim", 9)):
				checkpoint_dir = snap_dir / loss_fn / f"epoch_{epoch}"
				checkpoint_dir.mkdir(parents=True)
				(checkpoint_dir / "modules.json").write_text("[]", encoding="utf-8")
				(checkpoint_dir / "training_meta.json").write_text(
					json.dumps({"epoch": epoch, "args": {"model_name": "base"}}),
					encoding="utf-8",
				)

			with patch("src.model.SentenceTransformer", FakeSentenceTransformer):
				model = AcademicEmbeddingModel.from_checkpoint(snap_dir)

		self.assertEqual(
			FakeSentenceTransformer.loaded_paths,
			[str(snap_dir / "cosine_sim" / "epoch_9")],
		)
		self.assertEqual(model.checkpoint_epoch, 9)

	def test_loads_weights_from_pt_checkpoint(self) -> None:
		FakeSentenceTransformer.loaded_paths = []
		state_dict = {"encoder.weight": object()}
		with tempfile.TemporaryDirectory() as temporary_dir:
			checkpoint_path = Path(temporary_dir) / "epoch_3.pt"
			checkpoint_path.touch()
			payload = {
				"args": {"model_name": "base"},
				"model_state_dict": state_dict,
				"epoch": 3,
			}
			with (
				patch("src.model.SentenceTransformer", FakeSentenceTransformer),
				patch("src.model.torch.load", return_value=payload),
			):
				model = AcademicEmbeddingModel.from_checkpoint(checkpoint_path)

		self.assertIs(model.model.loaded_state_dict["encoder.weight"], state_dict["encoder.weight"])
		self.assertEqual(model.checkpoint_epoch, 3)


if __name__ == "__main__":
	unittest.main()
