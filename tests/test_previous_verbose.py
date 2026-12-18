import sys
import unittest
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

import src.generate_previous as test_previous
from src.generate_previous import fetch_and_chunk_papers, parse_args


class PreviousVerboseTests(unittest.TestCase):
	def test_parse_args_enables_verbose_from_cli(self):
		with patch.object(
			sys,
			"argv",
			["generate_previous.py", "--verbose", "--batch-size", "3"],
		):
			args = parse_args()

		self.assertTrue(args.verbose)
		self.assertEqual(args.batch_size, 3)
		self.assertEqual(args.temperature, test_previous.RAGConfig().temperature)
		self.assertEqual(args.max_new_tokens, test_previous.RAGConfig().max_new_tokens)

	def test_parse_args_accepts_detailed_llm_settings(self):
		with patch.object(
			sys,
			"argv",
			[
				"generate_previous.py",
				"--temperature",
				"0.35",
				"--max-new-tokens",
				"48",
				"--max-model-len",
				"8192",
				"--max-num-seqs",
				"4",
				"--max-input-tokens",
				"4096",
				"--gpu-memory-utilization",
				"0.65",
			],
		):
			args = parse_args()

		self.assertEqual(args.temperature, 0.35)
		self.assertEqual(args.max_new_tokens, 48)
		self.assertEqual(args.max_model_len, 8192)
		self.assertEqual(args.max_num_seqs, 4)
		self.assertEqual(args.max_input_tokens, 4096)
		self.assertEqual(args.gpu_memory_utilization, 0.65)

	@patch(
		"src.generate_previous._retrieve_paper_full_texts",
		return_value={"2301.01234": "Paper body."},
	)
	def test_passes_verbose_to_pdf_and_grobid_retrieval(self, retrieve_text):
		papers = [
			{
				"paper": {
					"id": "https://arxiv.org/abs/2301.01234",
					"title": "A paper",
					"corpusId": 123,
				}
			}
		]
		splitter = Mock()
		splitter.split_text.return_value = ["Paper body."]

		result = fetch_and_chunk_papers(papers, splitter, verbose=True)

		retrieve_text.assert_called_once_with(
			[{"arxiv_id": "2301.01234", "title": "A paper"}],
			test_previous.GrobidConfig(),
			verbose=True,
		)
		self.assertEqual(result[0]["chunks"], ["Paper body."])

	def _legacy_test_main_forwards_cli_verbose_flag_to_paper_fetch(self):
		args = Namespace(
			batch_size=4,
			top_k=1,
			questions=Path("questions.jsonl"),
			papers=Path("papers.jsonl"),
			embedded_chunks=Path("embedded_chunks.jsonl"),
			generation_output=Path("generated_answers.jsonl"),
			skip_search=True,
			checkpoint=Path("snap"),
			quantization="none",
			similarity_output=Path("similarities.jsonl"),
			verbose=True,
		)

		class FakeSplitterConfig:
			def __init__(self, batch_size):
				self.batch_size = batch_size

		class FakeEmbeddingModel:
			embedding_dim = 2
			checkpoint_epoch = 1

			@staticmethod
			def from_checkpoint(checkpoint, quantization):
				return FakeEmbeddingModel()

			@staticmethod
			def encode_queries(queries, *, batch_size=None):
				return np.array([[1.0, 0.0]], dtype=np.float32)

		preprocessing_module = ModuleType("src.dataloader.data_preprocessing")
		preprocessing_module.SemanticNodeSplitter = Mock(return_value="splitter")
		preprocessing_module.SplitterConfig = FakeSplitterConfig
		preprocessing_module.TransformerSentenceEmbedder = Mock(return_value="embedder")
		model_module = ModuleType("src.model")
		model_module.AcademicEmbeddingModel = FakeEmbeddingModel
		papers = [{"paper": {"id": "https://arxiv.org/abs/2301.01234"}}]
		events = []

		with (
			patch.object(test_previous, "parse_args", return_value=args),
			patch.object(test_previous, "load_queries_from_jsonl", return_value=["question"]),
			patch.object(test_previous, "load_papers", return_value=papers),
			patch.object(
				test_previous,
				"rank_papers_by_abstract_similarity",
				side_effect=lambda *args, **kwargs: events.append("rank")
				or [
					{
						"question": "question",
						"results": [
							{
								"rank": 1,
								"arxiv_id": "2301.01234",
								"title": "A paper",
								"cosine_similarity": 0.9,
							}
						],
					}
				],
			),
			patch.object(
				test_previous,
				"save_similarity_results",
				side_effect=lambda *args: events.append("save_similarity"),
			),
			patch.object(
				test_previous,
				"fetch_and_chunk_papers",
				side_effect=lambda *args, **kwargs: events.append("fetch_full_text")
				or [
					{
						"arxiv_id": "2301.01234",
						"paper": {"title": "A paper"},
						"full_text": "Paper body.",
						"chunks": ["chunk"],
					}
				],
			) as fetch,
			patch.object(
				test_previous,
				"embed_and_save",
				side_effect=lambda *args, **kwargs: events.append("embed_chunks"),
			),
			patch.object(
				test_previous,
				"generate_response",
				side_effect=lambda *args, **kwargs: events.append("generate")
				or Mock(answer="Generated answer."),
			) as generate,
			patch.dict(
				sys.modules,
				{
					"src.dataloader.data_preprocessing": preprocessing_module,
					"src.model": model_module,
				},
			),
			patch("builtins.print"),
		):
			test_previous.main()

		fetch.assert_called_once_with(
			papers,
			"splitter",
			verbose=True,
			arxiv_ids={"2301.01234"},
		)
		self.assertEqual(
			events,
			[
				"rank",
				"save_similarity",
				"fetch_full_text",
				"embed_chunks",
				"generate",
			],
		)
		self.assertEqual(
			generate.call_args.args[:2],
			("question", [{"text": "Paper body.", "source": "A paper"}]),
		)
		self.assertEqual(generate.call_args.args[2].embedding_dim, 2)
		self.assertEqual(
			generate.call_args.kwargs,
			{
				"config": test_previous.RAGConfig(),
				"top_k": args.top_k,
				"batch_size": args.batch_size,
				"output_path": args.generation_output,
			},
		)


if __name__ == "__main__":
	unittest.main()
