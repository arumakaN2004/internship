import sys
import types
import unittest
from unittest.mock import patch

import torch

try:
	__import__("sentence_transformers")
except ModuleNotFoundError as exc:
	if exc.name != "sentence_transformers":
		raise
	sentence_transformers_stub = types.ModuleType("sentence_transformers")
	sentence_transformers_stub.SentenceTransformer = object
	sys.modules["sentence_transformers"] = sentence_transformers_stub

from src.model import AcademicEmbeddingModel, EmbeddingModelConfig


class QuantizedTrainingTests(unittest.TestCase):
	def test_lora_adapters_are_prepared_on_quantized_transformer(self) -> None:
		base_model = torch.nn.Linear(2, 2)
		prepared_model = torch.nn.Linear(2, 2)
		lora_model = torch.nn.Linear(2, 2)

		class TransformerModule(torch.nn.Module):
			def __init__(self, auto_model: torch.nn.Module) -> None:
				super().__init__()
				self.model = auto_model

			@property
			def auto_model(self) -> torch.nn.Module:
				return self.model

		transformer = TransformerModule(base_model)
		embedding_model = object.__new__(AcademicEmbeddingModel)
		embedding_model.config = EmbeddingModelConfig(quantization="4bit")
		embedding_model.model = [transformer]

		calls: dict[str, object] = {}

		class FakeLoraConfig:
			def __init__(self, **kwargs) -> None:
				calls["config"] = kwargs

		peft_stub = types.ModuleType("peft")
		peft_stub.LoraConfig = FakeLoraConfig
		peft_stub.TaskType = types.SimpleNamespace(FEATURE_EXTRACTION="feature_extraction")

		def prepare_model_for_kbit_training(model, activation_checkpointing_kwargs=None):
			calls["prepared_input"] = model
			calls["checkpointing_kwargs"] = activation_checkpointing_kwargs
			return prepared_model

		def get_peft_model(model, config):
			calls["peft_input"] = model
			return lora_model

		peft_stub.prepare_model_for_kbit_training = prepare_model_for_kbit_training
		peft_stub.get_peft_model = get_peft_model

		with patch.dict(sys.modules, {"peft": peft_stub}):
			embedding_model.enable_lora_training(rank=4, alpha=8, dropout=0.2)

		self.assertIs(calls["prepared_input"], base_model)
		self.assertEqual(calls["checkpointing_kwargs"], {"use_reentrant": False})
		self.assertIs(calls["peft_input"], prepared_model)
		self.assertIs(transformer.auto_model, lora_model)
		self.assertIs(transformer._modules["model"], lora_model)
		self.assertNotIn("auto_model", transformer._modules)
		self.assertEqual(
			calls["config"],
			{
				"task_type": "feature_extraction",
				"r": 4,
				"lora_alpha": 8,
				"lora_dropout": 0.2,
				"target_modules": "all-linear",
			},
		)

	def test_lora_training_rejects_full_precision_configuration(self) -> None:
		embedding_model = object.__new__(AcademicEmbeddingModel)
		embedding_model.config = EmbeddingModelConfig(quantization="none")

		with self.assertRaisesRegex(ValueError, "requires 4-bit or 8-bit"):
			embedding_model.enable_lora_training()


if __name__ == "__main__":
	unittest.main()
