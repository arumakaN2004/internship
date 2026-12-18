import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

from src.generate_previous import generate_previous_batch as test_previous_batch


class PreviousBatchPipelineTests(unittest.TestCase):
	def test_batches_questions_and_uses_arxiv_abstracts_and_grobid_full_text(self):
		args = Namespace(
			batch_size=4,
			checkpoint=Path("snap"),
			model_name="query-model",
			temperature=test_previous_batch.RAGConfig().temperature,
			max_new_tokens=test_previous_batch.RAGConfig().max_new_tokens,
			max_model_len=None,
			max_num_seqs=None,
			max_input_tokens=None,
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
		model_class = Mock()
		model_class.from_checkpoint.return_value = model
		model_module = ModuleType("src.model")
		model_module.AcademicEmbeddingModel = model_class
		questions = ["question one", "question two"]
		papers = [
			{
				"paper": {
					"id": f"https://arxiv.org/abs/2301.0000{index}",
					"title": f"Paper {index}",
					"abstract": f"arXiv abstract {index}",
				}
			}
			for index in (1, 2)
		]
		rankings = [
			{
				"results": [
					{
						"rank": 1,
						"arxiv_id": f"2301.0000{index}",
						"title": f"Paper {index}",
						"cosine_similarity": 0.9,
					}
				]
			}
			for index in (1, 2)
		]

		with tempfile.TemporaryDirectory() as temp_dir:
			module_file = Path(temp_dir) / "src" / "generate_previous" / "generate_previous_batch.py"
			with (
				patch.object(test_previous_batch, "__file__", str(module_file)),
				patch.object(test_previous_batch, "parse_args", return_value=args),
				patch.object(
					test_previous_batch,
					"load_queries_from_jsonl",
					return_value=questions,
				),
				patch.object(
					test_previous_batch,
					"transform_queries_with_llm",
					side_effect=["query one", "query two"],
				) as transform_query,
				patch.object(
					test_previous_batch,
					"build_and_save_default_arxiv_results",
					return_value=args.papers,
				) as search,
				patch.object(test_previous_batch, "load_papers", return_value=papers),
				patch.object(
					test_previous_batch,
					"rank_papers_by_abstract_similarity",
					return_value=rankings,
				) as rank,
				patch.object(
					test_previous_batch,
					"download_selected_papers",
					return_value=[b"%PDF-1.7 paper bytes"],
				) as download,
				patch.object(
					test_previous_batch,
					"clean_pdf_bytes",
					side_effect=["full text one", "full text two"],
				),
				patch.object(
					test_previous_batch,
					"generate_response",
					side_effect=[Mock(answer="answer one"), Mock(answer="answer two")],
				) as generate,
				patch.object(test_previous_batch, "save_similarity_results") as save,
				patch.dict(sys.modules, {"src.model": model_module}),
			):
				test_previous_batch.main()

		self.assertEqual(search.call_count, 2)
		transform_query.assert_any_call(
			"question one",
			model_name="query-model",
		)
		transform_query.assert_any_call(
			"question two",
			model_name="query-model",
		)
		self.assertTrue(
			all(call.kwargs["include_citations"] is False for call in search.call_args_list)
		)
		self.assertTrue(
			all(call.kwargs["include_corpus_ids"] is False for call in search.call_args_list)
		)
		self.assertEqual(
			rank.call_args.args[2],
			[
				{"question": query, "paper": paper["paper"]}
				for query in ("query one", "query two")
				for paper in papers
			],
		)
		self.assertEqual(download.call_count, 2)
		self.assertEqual([call.args[0] for call in generate.call_args_list], questions)
		self.assertEqual(
			[call.args[1][0]["text"] for call in generate.call_args_list],
			["full text one", "full text two"],
		)
		self.assertEqual(
			[call.kwargs["config"] for call in generate.call_args_list],
			[
				test_previous_batch.RAGConfig(
					model_name="query-model",
					max_input_tokens=None,
				)
			] * 2,
		)
		self.assertEqual(save.call_args.args[0][1]["question"], questions[1])

	def test_cli_configures_shared_model_and_generation_options(self):
		with patch.object(sys, "argv", ["generate_previous_batch.py"]):
			args = test_previous_batch.parse_args()

		self.assertEqual(args.model_name, test_previous_batch.RAGConfig().model_name)
		self.assertEqual(args.quantization, "none")

		with patch.object(
			sys,
			"argv",
			[
				"generate_previous_batch.py",
				"--model-name",
				"query-model",
				"--temperature",
				"0.3",
				"--max-new-tokens",
				"128",
			],
		):
			args = test_previous_batch.parse_args()

		self.assertEqual(args.model_name, "query-model")
		self.assertEqual(args.temperature, 0.3)
		self.assertEqual(args.max_new_tokens, 128)


if __name__ == "__main__":
	unittest.main()
