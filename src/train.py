import argparse
import json
from pathlib import Path

import torch
from torch.optim import Adam, AdamW, SGD
from torch.utils.data import DataLoader, Dataset

try:
	from .metric import cosine_similarity_loss, mnrl_loss
	from .model import AcademicEmbeddingModel, EmbeddingModelConfig
except ImportError:
	from metric import cosine_similarity_loss, mnrl_loss
	from model import AcademicEmbeddingModel, EmbeddingModelConfig


class QAPairDataset(Dataset):
	"""Simple dataset of question-answer text pairs loaded from JSONL."""

	def __init__(self, records: list[tuple[str, str]]) -> None:
		self.records = records

	def __len__(self) -> int:
		return len(self.records)

	def __getitem__(self, idx: int) -> tuple[str, str]:
		return self.records[idx]


def get_args_from_script() -> argparse.Namespace:
	"""Parse command-line arguments for QA-pair training."""
	parser = argparse.ArgumentParser(description="Train retrieval encoder with QA pairs.")
	parser.add_argument("--local_rank", type=int, default=0)
	parser.add_argument("--dataset", type=str, default="qa")
	parser.add_argument("--qa_path", type=str, default="data/QA.jsonl")
	parser.add_argument(
		"--output_dir",
		type=str,
		default=None,
		help="Directory for epoch checkpoints (default: snap/<loss_fn>).",
	)
	parser.add_argument("--max_seq_length", type=int, default=512)
	parser.add_argument("--model_name", type=str, default="sentence-transformers/all-mpnet-base-v2")
	parser.add_argument(
		"--quantization",
		choices=["none", "8bit", "4bit"],
		default="none",
		help="Train in full precision or train LoRA adapters on an 8-bit/4-bit model.",
	)
	parser.add_argument("--lora_r", type=int, default=8)
	parser.add_argument("--lora_alpha", type=int, default=16)
	parser.add_argument("--lora_dropout", type=float, default=0.1)
	parser.add_argument("--batch_size", "--batch-size", type=int, default=32)
	parser.add_argument("--optim", type=str, default="adamw", choices=["adamw", "adam", "sgd"])
	parser.add_argument("--lr", type=float, default=2e-5)
	parser.add_argument("--epoch", type=int, default=10)
	parser.add_argument(
		"--loss_fn",
		type=str,
		default="mnrl",
		choices=["mnrl", "cosine_sim"],
	)
	parser.add_argument("--temperature", type=float, default=0.05)
	return parser.parse_args()


def _resolve_qa_path(project_root: Path, qa_path_arg: str) -> Path:
	qa_path = Path(qa_path_arg)
	if not qa_path.is_absolute():
		qa_path = project_root / qa_path
	return qa_path


def _load_qa_pairs(qa_path: Path) -> list[tuple[str, str]]:
	if not qa_path.exists():
		raise FileNotFoundError(f"QA file not found: {qa_path}")

	records: list[tuple[str, str]] = []
	with qa_path.open("r", encoding="utf-8") as f:
		for line_number, line in enumerate(f, start=1):
			line = line.strip()
			if not line:
				continue
			row = json.loads(line)
			if "question" not in row or "answer" not in row:
				raise ValueError(f"Missing 'question' or 'answer' keys at line {line_number} in {qa_path}")
			question = str(row["question"]).strip()
			answer = str(row["answer"]).strip()
			if question and answer:
				records.append((question, answer))

	if not records:
		raise ValueError(f"No valid question/answer rows found in {qa_path}")
	return records


def _build_optimizer(name: str, parameters, lr: float) -> torch.optim.Optimizer:
	if name == "adamw":
		return AdamW(parameters, lr=lr)
	if name == "adam":
		return Adam(parameters, lr=lr)
	if name == "sgd":
		return SGD(parameters, lr=lr)
	raise ValueError(f"Unsupported optimizer: {name}")


def _encode_batch(model, texts: list[str], device: str) -> torch.Tensor:
	features = model.tokenize(texts)
	features = {
		key: value.to(device) if isinstance(value, torch.Tensor) else value
		for key, value in features.items()
	}
	with torch.enable_grad():
		outputs = model(features)
	embeddings = outputs["sentence_embedding"]
	if not embeddings.requires_grad:
		raise RuntimeError(
			"Training embeddings are not connected to trainable model parameters."
		)
	return embeddings


def _compute_loss(
	loss_name: str,
	question_embeddings: torch.Tensor,
	answer_embeddings: torch.Tensor,
	temperature: float,
) -> torch.Tensor:
	if loss_name == "mnrl":
		return mnrl_loss(question_embeddings, answer_embeddings, temperature=temperature)
	if loss_name == "cosine_sim":
		return cosine_similarity_loss(question_embeddings, answer_embeddings)
	raise ValueError(f"Unsupported loss function: {loss_name}")


def _save_checkpoint(
	embedding_model: AcademicEmbeddingModel,
	args: argparse.Namespace,
	epoch: int,
	epoch_loss: float,
	project_root: Path,
) -> Path:
	output_dir = getattr(args, "output_dir", None)
	snap_dir = Path(output_dir) if output_dir else project_root / "snap" / args.loss_fn
	if not snap_dir.is_absolute():
		snap_dir = project_root / snap_dir
	snap_dir.mkdir(parents=True, exist_ok=True)

	checkpoint_dir = snap_dir / f"epoch_{epoch}"
	embedding_model.save(checkpoint_dir)

	metadata_path = checkpoint_dir / "training_meta.json"
	metadata = {
		"epoch": epoch,
		"loss": epoch_loss,
		"loss_fn": args.loss_fn,
		"qa_path": args.qa_path,
		"args": vars(args),
	}
	metadata_path.write_text(json.dumps(metadata, ensure_ascii=True, indent=2), encoding="utf-8")
	return checkpoint_dir


def _append_train_log(output_path: Path, epoch: int, loss_name: str, epoch_loss: float) -> None:
	record = {
		"epoch": epoch,
		"loss_fn": loss_name,
		"train_loss": epoch_loss,
	}
	with output_path.open("a", encoding="utf-8") as f:
		f.write(json.dumps(record) + "\n")


def main() -> None:
	args = get_args_from_script()
	project_root = Path(__file__).resolve().parents[1]
	qa_path = _resolve_qa_path(project_root, args.qa_path)
	qa_records = _load_qa_pairs(qa_path)
	if args.batch_size < 1:
		raise ValueError("--batch_size must be at least 1.")
	used_qa_pairs = len(qa_records)
	print(f"Training QA pairs: {used_qa_pairs} per epoch ({len(qa_records)} valid pairs loaded)")

	result_dir = project_root / "generate_result" / "no_cited"
	result_dir.mkdir(parents=True, exist_ok=True)
	train_log_path = result_dir / "train.jsonl"
	train_log_path.write_text("", encoding="utf-8")

	if torch.cuda.is_available() and args.local_rank >= 0:
		device = f"cuda:{args.local_rank}"
		torch.cuda.set_device(args.local_rank)
		processor_name = torch.cuda.get_device_name(args.local_rank)
	else:
		device = "cpu"
		processor_name = "CPU"
	print(f"Using processor: {processor_name} ({device})")
	if args.quantization != "none" and not device.startswith("cuda"):
		raise ValueError("Quantized LoRA training requires a CUDA device.")

	config = EmbeddingModelConfig(
		model_name_or_path=args.model_name,
		device=device,
		quantization=args.quantization,
		batch_size=args.batch_size,
		max_seq_length=args.max_seq_length,
		normalize_embeddings=True,
		show_progress_bar=False,
	)
	embedding_model = AcademicEmbeddingModel(config)
	model = embedding_model.model
	if args.quantization == "none":
		model.to(device)
	else:
		embedding_model.enable_lora_training(
			rank=args.lora_r,
			alpha=args.lora_alpha,
			dropout=args.lora_dropout,
		)
	model.train()

	dataset = QAPairDataset(qa_records)
	data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

	trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
	if not trainable_parameters:
		raise ValueError("The model has no trainable parameters.")
	optimizer = _build_optimizer(args.optim, trainable_parameters, args.lr)

	for epoch in range(1, args.epoch + 1):
		cumulative_loss = 0.0
		step_count = 0

		for questions, answers in data_loader:
			optimizer.zero_grad()
			question_embeddings = _encode_batch(model, list(questions), device)
			answer_embeddings = _encode_batch(model, list(answers), device)
			loss = _compute_loss(
				args.loss_fn,
				question_embeddings,
				answer_embeddings,
				args.temperature,
			)
			loss.backward()
			optimizer.step()

			cumulative_loss += float(loss.detach().item())
			step_count += 1

		epoch_loss = cumulative_loss / max(step_count, 1)
		checkpoint_dir = _save_checkpoint(embedding_model, args, epoch, epoch_loss, project_root)
		_append_train_log(train_log_path, epoch, args.loss_fn, epoch_loss)

		print(f"epoch {epoch}/{args.epoch} loss={epoch_loss:.6f}")
		print(f"checkpoint saved: {checkpoint_dir}")


if __name__ == "__main__":
	main()

