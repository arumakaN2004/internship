import sys
import unittest
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

from src.generate_previous import generate_previous_online as test_previous_online


class PreviousOnlinePipelineTests(unittest.TestCase):
	def test_skips_grobid_500_and_processes_the_next_paper(self):
		args = Namespace(
			batch_size=4,
			checkpoint=Path("snap"),
			model_name="query-model",
			arxiv_max_results=3,
			questions=Path("questions.jsonl"),
			papers=Path("papers.jsonl"),
			generation_output=Path("answers.jsonl"),
			top_k=1,
			similarity_output=Path("similarities.jsonl"),
			quantization="none",
			verbose=False,
		)
		model = Mock()
		model.embedding_dim = 2
		model.checkpoint_epoch = 2
		model.encode_queries.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
		model.encode_passages.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
		model_class = Mock()
		model_class.from_checkpoint.return_value = model
		model_module = ModuleType("src.model")
		model_module.AcademicEmbeddingModel = model_class
		questions = ["question one", "question two"]
		paper = {
			"paper": {
				"id": "https://arxiv.org/abs/2301.00001",
				"title": "A paper",
				"abstract": "arXiv API summary",
			}
		}
		next_paper = {
			"paper": {
				"id": "https://arxiv.org/abs/2301.00002",
				"title": "The next paper",
				"abstract": "Another arXiv API summary",
			}
		}
		selected_papers = [
			{
				**paper["paper"],
				"arxiv_id": "2301.00001",
			},
			{
				**next_paper["paper"],
				"arxiv_id": "2301.00002",
			},
		]
		events = []
		generated_documents = []

		def transform(question, **kwargs):
			events.append(f"transform:{question}")
			return f"query for {question}"

		def search(**kwargs):
			events.append(f"search:{kwargs['original_query']}")
			self.assertTrue(kwargs["include_corpus_ids"])
			self.assertTrue(kwargs["include_citations"])
			return args.papers

		def download_pdfs(urls):
			events.append(f"download:{urls[0].rsplit('/', 1)[-1]}")
			return [b"%PDF-1.7 paper bytes"]

		def clean_paper(_, filename, *_paths):
			events.append(f"grobid:{Path(filename).stem}")
			if filename.startswith("2301.00001"):
				return ""
			return "GROBID-cleaned full paper"

		def generate(question, documents, *args, **kwargs):
			events.append(f"generate:{question}")
			generated_documents.extend(documents)
			return Mock(answer=f"answer to {question}")

		with (
			patch.object(test_previous_online, "parse_args", return_value=args),
			patch.object(test_previous_online, "load_queries_from_jsonl", return_value=questions),
			patch.object(test_previous_online, "transform_queries_with_llm", side_effect=transform),
			patch.object(
				test_previous_online,
				"build_and_save_default_arxiv_results",
				side_effect=search,
			),
			patch.object(
				test_previous_online,
				"load_papers",
				return_value=[paper, next_paper],
			),
			patch.object(
				test_previous_online,
				"rank_papers_by_abstract_similarity",
				return_value=[{"results": selected_papers}],
			),
			patch.object(
				test_previous_online,
				"download_selected_papers",
				side_effect=download_pdfs,
			),
			patch.object(test_previous_online, "clean_pdf_bytes", side_effect=clean_paper),
			patch.object(test_previous_online, "generate_response", side_effect=generate),
			patch.object(test_previous_online, "save_similarity_results") as save_similarities,
			patch.dict(sys.modules, {"src.model": model_module}),
		):
			test_previous_online.main()

		self.assertEqual(
			events,
			[
				"transform:question one",
				"search:question one",
				"download:2301.00001",
				"grobid:2301.00001",
				"download:2301.00002",
				"grobid:2301.00002",
				"generate:question one",
				"transform:question two",
				"search:question two",
				"download:2301.00001",
				"grobid:2301.00001",
				"download:2301.00002",
				"grobid:2301.00002",
				"generate:question two",
			],
		)
		self.assertEqual(save_similarities.call_args.args[0][1]["question"], questions[1])
		self.assertEqual(
			save_similarities.call_args.args[0][0]["results"][0]["abstract"],
			"arXiv API summary",
		)
		self.assertEqual(generated_documents[0]["text"], "GROBID-cleaned full paper")


if __name__ == "__main__":
	unittest.main()
