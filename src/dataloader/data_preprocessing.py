from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

try:
	from ..pdf_cleaner import GrobidConfig, clean_pdf
	from ..chunker import SemanticNodeSplitter, SplitterConfig
except ImportError:
	from src.pdf_cleaner import GrobidConfig, clean_pdf
	from src.chunker import SemanticNodeSplitter, SplitterConfig


class TransformerSentenceEmbedder:
	def __init__(self, cfg: SplitterConfig) -> None:
		self.cfg = cfg
		self.device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
		self.tokenizer = AutoTokenizer.from_pretrained(cfg.embedding_model)
		self.model = AutoModel.from_pretrained(cfg.embedding_model).to(self.device)
		self.model.eval()

	@staticmethod
	def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
		mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
		summed = torch.sum(last_hidden_state * mask, dim=1)
		counts = torch.clamp(mask.sum(dim=1), min=1e-9)
		return summed / counts

	def encode(self, texts: list[str]) -> torch.Tensor:
		if not texts:
			raise ValueError("texts must not be empty")

		vectors: list[torch.Tensor] = []
		with torch.no_grad():
			for i in range(0, len(texts), self.cfg.batch_size):
				batch = texts[i : i + self.cfg.batch_size]
				encoded = self.tokenizer(
					batch,
					padding=True,
					truncation=True,
					max_length=self.cfg.max_length,
					return_tensors="pt",
				)
				encoded = {k: v.to(self.device) for k, v in encoded.items()}
				output = self.model(**encoded)
				pooled = self._mean_pool(output.last_hidden_state, encoded["attention_mask"])
				if self.cfg.normalize_embeddings:
					pooled = F.normalize(pooled, p=2, dim=1)
				vectors.append(pooled)

		return torch.cat(vectors, dim=0)


def iter_pdf_files(pdf_dir: Path) -> Iterable[Path]:
	yield from sorted(pdf_dir.glob("*.pdf"))


def process_textbooks(
	pdf_dir: Path,
	output_dir: Path,
	grobid_cfg: GrobidConfig,
	split_cfg: SplitterConfig,
	sleep_sec: float = 0.5,
	overwrite: bool = False,
) -> None:
	pdf_dir = pdf_dir.resolve()
	output_dir = output_dir.resolve()
	tei_dir = output_dir / "tei"
	text_dir = output_dir / "text"
	nodes_dir = output_dir / "nodes"
	tei_dir.mkdir(parents=True, exist_ok=True)
	text_dir.mkdir(parents=True, exist_ok=True)
	nodes_dir.mkdir(parents=True, exist_ok=True)

	embedder: TransformerSentenceEmbedder | None = None
	splitter: SemanticNodeSplitter | None = None

	all_nodes_jsonl = nodes_dir / "all_nodes.jsonl"
	all_nodes_jsonl.write_text("", encoding="utf-8")

	for pdf_path in iter_pdf_files(pdf_dir):
		tei_path = tei_dir / f"{pdf_path.stem}.tei.xml"
		text_path = text_dir / f"{pdf_path.stem}.txt"
		doc_nodes_jsonl = nodes_dir / f"{pdf_path.stem}.nodes.jsonl"

		if not overwrite and tei_path.exists() and text_path.exists() and doc_nodes_jsonl.exists():
			print(f"[SKIP] Existing outputs: {pdf_path.name}")
			with doc_nodes_jsonl.open("r", encoding="utf-8") as f_doc:
				with all_nodes_jsonl.open("a", encoding="utf-8") as f_all:
					for line in f_doc:
						if line.strip():
							f_all.write(line)
			continue

		print(f"[INFO] Processing: {pdf_path.name}")
		if splitter is None:
			embedder = TransformerSentenceEmbedder(split_cfg)
			splitter = SemanticNodeSplitter(embedder, split_cfg)

		body_text = clean_pdf(pdf_path, tei_path, text_path, grobid_cfg)
		if not body_text:
			continue

		nodes = splitter.split_text(body_text)
		with doc_nodes_jsonl.open("w", encoding="utf-8") as f_doc, all_nodes_jsonl.open("a", encoding="utf-8") as f_all:
			for idx, node_text in enumerate(nodes):
				record = {
					"doc_id": pdf_path.stem,
					"node_id": f"{pdf_path.stem}_node_{idx:04d}",
					"source_pdf": str(pdf_path),
					"text": node_text,
				}
				line = json.dumps(record, ensure_ascii=False)
				f_doc.write(line + "\n")
				f_all.write(line + "\n")

		print(f"[INFO] Extracted {len(nodes)} nodes: {doc_nodes_jsonl.name}")
		time.sleep(sleep_sec)

	print(f"[DONE] Outputs written to: {output_dir}")


def parse_args() -> argparse.Namespace:
	project_root = Path(__file__).resolve().parents[2]
	default_pdf_dir = project_root / "data" / "textbooks"
	default_output_dir = project_root / "data" / "chunks"

	parser = argparse.ArgumentParser(
		description="Run GROBID fulltext extraction and semantic node splitting for textbook PDFs."
	)
	parser.add_argument("--pdf-dir", type=Path, default=default_pdf_dir)
	parser.add_argument("--output-dir", type=Path, default=default_output_dir)
	parser.add_argument("--grobid-url", type=str, default="http://localhost:8070")
	parser.add_argument("--grobid-timeout", type=int, default=180)
	parser.add_argument("--grobid-retries", type=int, default=3)
	parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
	parser.add_argument("--batch-size", type=int, default=32)
	parser.add_argument("--max-length", type=int, default=256)
	parser.add_argument("--similarity-threshold", type=float, default=0.45)
	parser.add_argument("--min-sentences", type=int, default=3)
	parser.add_argument("--max-sentences", type=int, default=8)
	parser.add_argument("--device", type=str, default=None)
	parser.add_argument("--sleep-sec", type=float, default=0.5)
	parser.add_argument("--overwrite", action="store_true", help="Reprocess PDFs even when output files already exist")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	if not args.pdf_dir.exists():
		raise FileNotFoundError(f"PDF directory does not exist: {args.pdf_dir}")

	grobid_cfg = GrobidConfig(
		base_url=args.grobid_url,
		timeout_sec=args.grobid_timeout,
		retries=args.grobid_retries,
	)
	split_cfg = SplitterConfig(
		embedding_model=args.embedding_model,
		batch_size=args.batch_size,
		max_length=args.max_length,
		similarity_threshold=args.similarity_threshold,
		min_sentences_per_node=args.min_sentences,
		max_sentences_per_node=args.max_sentences,
		device=args.device,
	)
	process_textbooks(
		pdf_dir=args.pdf_dir,
		output_dir=args.output_dir,
		grobid_cfg=grobid_cfg,
		split_cfg=split_cfg,
		sleep_sec=args.sleep_sec,
		overwrite=args.overwrite,
	)


if __name__ == "__main__":
	main()
