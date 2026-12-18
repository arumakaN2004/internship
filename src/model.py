from __future__ import annotations

import inspect
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class EmbeddingModelConfig:
	model_name_or_path: str = "sentence-transformers/all-mpnet-base-v2"
	device: str | None = None
	quantization: Literal["none", "8bit", "4bit"] = "none"
	batch_size: int = 64
	max_seq_length: int | None = 512
	normalize_embeddings: bool = True
	show_progress_bar: bool = False
	projection_dim: int | None = None


class AcademicEmbeddingModel:
	"""Common bi-encoder wrapper following the configuration described by Aytar et al. (2024).

	Queries, abstracts, textbook nodes, and document chunks are expected to use the
	same model. Methods are separated to make the responsibilities clear and to
	make model replacement easier.
	"""

	def __init__(self, config: EmbeddingModelConfig) -> None:
		self.config = config
		model_kwargs: dict[str, object] = {}
		if config.quantization != "none":
			try:
				from transformers import BitsAndBytesConfig
			except ImportError as exc:
				raise ImportError(
					"Quantized model loading requires the optional 'quantization' dependencies. "
					"Install them with `uv sync --extra quantization`."
				) from exc

			if config.quantization == "8bit":
				quantization_config = BitsAndBytesConfig(load_in_8bit=True)
			elif config.quantization == "4bit":
				quantization_config = BitsAndBytesConfig(load_in_4bit=True)
			else:
				raise ValueError(f"Unsupported quantization mode: {config.quantization}")
			model_kwargs["quantization_config"] = quantization_config

		sentence_transformer_kwargs: dict[str, object] = {"device": config.device}
		if model_kwargs:
			sentence_transformer_kwargs["model_kwargs"] = model_kwargs
		self.model = SentenceTransformer(config.model_name_or_path, **sentence_transformer_kwargs)
		if config.max_seq_length is not None:
			self.model.max_seq_length = config.max_seq_length
		base_dim = self.model.get_sentence_embedding_dimension()
		if base_dim is None:
			raise ValueError("Could not determine the embedding dimension.")
		projection_dim = config.projection_dim
		self.projection = None
		if projection_dim is not None:
			self.projection = torch.nn.Linear(base_dim, projection_dim)
			if config.device:
				self.projection.to(config.device)

	def enable_lora_training(
		self,
		*,
		rank: int = 8,
		alpha: int = 16,
		dropout: float = 0.1,
	) -> None:
		"""Attach trainable LoRA adapters to a quantized transformer model."""
		if self.config.quantization == "none":
			raise ValueError("LoRA adapter training requires 4-bit or 8-bit quantization.")
		if rank < 1:
			raise ValueError("LoRA rank must be at least 1.")
		if alpha < 1:
			raise ValueError("LoRA alpha must be at least 1.")
		if not 0 <= dropout < 1:
			raise ValueError("LoRA dropout must be in the range [0, 1).")

		try:
			from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
		except ImportError as exc:
			raise ImportError(
				"Quantized training requires the optional 'quantization' dependencies. "
				"Install them with `uv sync --extra quantization`."
			) from exc

		transformer = self.model[0]
		if not hasattr(transformer, "auto_model"):
			raise TypeError("The first SentenceTransformer module must expose an auto_model.")

		auto_model = transformer.auto_model
		prepare_parameters = inspect.signature(prepare_model_for_kbit_training).parameters
		checkpointing_parameter = (
			"activation_checkpointing_kwargs"
			if "activation_checkpointing_kwargs" in prepare_parameters
			else "gradient_checkpointing_kwargs"
		)
		base_model = prepare_model_for_kbit_training(
			auto_model,
			**{checkpointing_parameter: {"use_reentrant": False}},
		)
		peft_model = get_peft_model(
			base_model,
			LoraConfig(
				task_type=TaskType.FEATURE_EXTRACTION,
				r=rank,
				lora_alpha=alpha,
				lora_dropout=dropout,
				target_modules="all-linear",
			),
		)
		module_name = next(
			(
				name
				for name, module in transformer._modules.items()
				if module is auto_model
			),
			None,
		)
		if module_name is None:
			raise RuntimeError("Could not find the registered transformer auto_model module.")
		setattr(transformer, module_name, peft_model)
		if transformer.auto_model is not peft_model:
			raise RuntimeError("Failed to replace the transformer auto_model with the PEFT model.")

	@property
	def embedding_dim(self) -> int:
		if self.projection is not None:
			return self.projection.out_features
		dim = self.model.get_sentence_embedding_dimension()
		if dim is None:
			raise ValueError("Could not determine the embedding dimension.")
		return dim

	def encode_texts(
		self,
		texts: Sequence[str],
		*,
		batch_size: int | None = None,
		normalize: bool | None = None,
	) -> np.ndarray:
		"""Convert a sequence of texts into a float32 array of shape (N, D)."""
		if not texts:
			return np.empty((0, self.embedding_dim), dtype=np.float32)

		vectors = self.model.encode(
			list(texts),
			batch_size=batch_size or self.config.batch_size,
			normalize_embeddings=(
				self.config.normalize_embeddings if normalize is None else normalize
			),
			show_progress_bar=self.config.show_progress_bar,
			convert_to_numpy=True,
		)
		if self.projection is not None:
			device = next(self.projection.parameters()).device
			with torch.no_grad():
				vectors = self.projection(torch.from_numpy(vectors).to(device)).cpu().numpy()
			if normalize is None:
				if self.config.normalize_embeddings:
					vectors = vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)
			elif normalize:
				vectors = vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)
		return vectors.astype(np.float32, copy=False)

	def encode_queries(
		self,
		queries: Sequence[str],
		*,
		batch_size: int | None = None,
	) -> np.ndarray:
		"""Encode search queries using the shared model."""
		return self.encode_texts(queries, batch_size=batch_size)

	def encode_passages(
		self,
		passages: Sequence[str],
		*,
		batch_size: int | None = None,
	) -> np.ndarray:
		"""Encode abstracts, textbook nodes, and document chunks using the shared model."""
		return self.encode_texts(passages, batch_size=batch_size)

	def save(self, output_dir: str | Path) -> Path:
		"""Save the fine-tuned model to the specified directory."""
		target = Path(output_dir)
		target.mkdir(parents=True, exist_ok=True)
		self.model.save_pretrained(str(target))
		return target

	@classmethod
	def from_checkpoint(
		cls,
		checkpoint: str | Path,
		*,
		device: str | None = None,
		quantization: Literal["none", "8bit", "4bit"] = "none",
		batch_size: int = 64,
		max_seq_length: int | None = 512,
		normalize_embeddings: bool = True,
	) -> AcademicEmbeddingModel:
		"""Restore an AcademicEmbeddingModel from a saved model or epoch checkpoint."""
		checkpoint_path = Path(checkpoint)
		if not checkpoint_path.exists():
			raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

		if checkpoint_path.is_dir() and not (checkpoint_path / "modules.json").is_file():
			candidate_paths = list(checkpoint_path.iterdir())
			for child in candidate_paths.copy():
				if child.is_dir() and not re.fullmatch(r"epoch_(\d+)(\.pt)?", child.name):
					candidate_paths.extend(child.iterdir())

			candidates: list[tuple[int, int, int, Path]] = []
			for child in candidate_paths:
				match = re.fullmatch(r"epoch_(\d+)(\.pt)?", child.name)
				if not match:
					continue
				is_directory = child.is_dir() and match.group(2) is None
				is_file = child.is_file() and match.group(2) == ".pt"
				if is_directory or is_file:
					candidates.append(
						(int(match.group(1)), int(is_directory), child.stat().st_mtime_ns, child)
					)
			if not candidates:
				raise FileNotFoundError(
					f"No supported checkpoints found in: {checkpoint_path}"
				)
			checkpoint_path = max(candidates, key=lambda candidate: candidate[:3])[3]

		if checkpoint_path.is_dir():
			if not (checkpoint_path / "modules.json").is_file():
				raise ValueError(f"Unsupported checkpoint directory: {checkpoint_path}")

			metadata_path = checkpoint_path / "training_meta.json"
			metadata: dict = {}
			if metadata_path.is_file():
				try:
					metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
				except json.JSONDecodeError as exc:
					raise ValueError(f"Invalid checkpoint metadata: {metadata_path}") from exc
				if not isinstance(metadata, dict):
					raise ValueError(f"Invalid checkpoint metadata: {metadata_path}")

			args = metadata.get("args", {})
			if not isinstance(args, dict):
				args = {}
			cfg = EmbeddingModelConfig(
				model_name_or_path=str(checkpoint_path),
				device=device,
				quantization=quantization,
				batch_size=batch_size,
				max_seq_length=max_seq_length,
				normalize_embeddings=normalize_embeddings,
			)
			model = cls(cfg)
			epoch_match = re.fullmatch(r"epoch_(\d+)", checkpoint_path.name)
			model.checkpoint_epoch = metadata.get(
				"epoch", int(epoch_match.group(1)) if epoch_match else None
			)
			model.checkpoint_metrics = metadata.get("metrics")
			model.checkpoint_args = args
			return model

		payload = torch.load(
			checkpoint_path,
			map_location=device or "cpu",
			weights_only=False,
		)
		if not isinstance(payload, dict) or "model_state_dict" not in payload:
			raise ValueError("Unsupported checkpoint format: model_state_dict is missing")

		args = payload.get("args", {})
		if not isinstance(args, dict):
			args = {}
		model_name = args.get("model_name", "bert-base-uncased")
		state_dict = payload["model_state_dict"]
		if not isinstance(state_dict, dict):
			raise ValueError("Unsupported checkpoint format: model_state_dict is not a mapping")

		projection_weight = state_dict.get("projection.weight")
		projection_dim = None
		if projection_weight is not None:
			projection_dim = int(projection_weight.shape[0])

		cfg = EmbeddingModelConfig(
			model_name_or_path=model_name,
			device=device,
			quantization=quantization,
			batch_size=batch_size,
			max_seq_length=max_seq_length,
			normalize_embeddings=normalize_embeddings,
			projection_dim=projection_dim,
		)
		model = cls(cfg)

		model_state = {
			key: value for key, value in state_dict.items()
			if not key.startswith("projection.")
		}
		model.model.load_state_dict(model_state)

		if model.projection is not None:
			projection_keys = {
				key.replace("projection.", "", 1): value
				for key, value in state_dict.items()
				if key.startswith("projection.")
			}
			model.projection.load_state_dict(projection_keys)

		model.checkpoint_epoch = payload.get("epoch")
		model.checkpoint_metrics = payload.get("metrics")
		model.checkpoint_args = args
		return model
