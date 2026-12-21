import sys
import unittest
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import src.generate_snippets as generate_snippets


class SnippetQueryTransformTests(unittest.TestCase):
	def test_parser_accepts_overwrite_output(self):
		with patch.object(
			sys,
			"argv",
			["generate_snippets.py", "--overwrite-output"],
		):
			args = generate_snippets.parse_args()

		self.assertTrue(args.overwrite_output)

	def test_parser_accepts_resume_output(self):
		with patch.object(
			sys,
			"argv",
			["generate_snippets.py", "--resume-output"],
		):
			args = generate_snippets.parse_args()

		self.assertTrue(args.resume_output)

	def test_parser_accepts_saved_transformed_queries(self):
		with patch.object(
			sys,
			"argv",
			[
				"generate_snippets.py",
				"--skip-query-transform",
				"--transformed-queries",
				"saved_queries.jsonl",
			],
		):
			args = generate_snippets.parse_args()

		self.assertTrue(args.skip_query_transform)
		self.assertEqual(args.transformed_queries, Path("saved_queries.jsonl"))

	def _run_until_search(
		self,
		saved_queries: list[dict],
		transform_query: Mock,
		save_query: Mock,
	):
		args = Namespace(
			batch_size=1,
			checkpoint=Path("snap"),
			questions=Path("questions.jsonl"),
			quantization="none",
			ranking_top_k=1,
			generation_top_k=1,
			skip_query_transform=True,
			transformed_queries=Path("saved_queries.jsonl"),
			model_name="query-model",
			max_new_tokens=16,
			temperature=0.0,
			max_model_len=None,
			max_num_seqs=None,
			gpu_memory_utilization=None,
			papers=Path("papers.jsonl"),
			arxiv_max_results=10,
		)
		model = Mock(embedding_dim=2, checkpoint_epoch=1)
		model_class = Mock()
		model_class.from_checkpoint.return_value = model
		model_module = ModuleType("src.model")
		model_module.AcademicEmbeddingModel = model_class
		search_stop = RuntimeError("stop after search call")

		with (
			patch.object(generate_snippets, "parse_args", return_value=args),
			patch.object(
				generate_snippets,
				"load_queries_from_jsonl",
				return_value=["question"],
			),
			patch.object(
				generate_snippets,
				"load_transformed_queries_from_jsonl",
				return_value=saved_queries,
			),
			patch.object(
				generate_snippets,
				"transform_queries_in_subprocess",
				side_effect=lambda queries, **kwargs: [
					transform_query(query, **kwargs) for query in queries
				],
			),
			patch.object(
				generate_snippets,
				"save_transformed_query",
				save_query,
			),
			patch.object(
				generate_snippets,
				"build_and_save_default_arxiv_results",
				side_effect=search_stop,
			) as search,
			patch.dict(sys.modules, {"src.model": model_module}),
		):
			with self.assertRaisesRegex(RuntimeError, "stop after search call"):
				generate_snippets.main()

		return search

	def test_reuses_matching_saved_query(self):
		transform_query = Mock()
		save_query = Mock()
		search = self._run_until_search(
			[
				{
					"question": "question",
					"question_index": 1,
					"transformed_query": "saved transformed query",
				}
			],
			transform_query,
			save_query,
		)

		transform_query.assert_not_called()
		save_query.assert_not_called()
		self.assertEqual(
			search.call_args.kwargs["transformed_query"],
			"saved transformed query",
		)

	def test_regenerates_and_saves_outdated_query(self):
		transform_query = Mock(return_value="fresh query")
		save_query = Mock()
		search = self._run_until_search(
			[
				{
					"question": "old question",
					"question_index": 1,
					"transformed_query": "stale query",
				}
			],
			transform_query,
			save_query,
		)

		transform_query.assert_called_once_with(
			"question",
			model_name="query-model",
			max_new_tokens=16,
			temperature=0.0,
			max_model_len=None,
			max_num_seqs=None,
			gpu_memory_utilization=None,
		)
		save_query.assert_called_once_with(
			Path("saved_queries.jsonl"),
			"question",
			1,
			"fresh query",
		)
		self.assertEqual(search.call_args.kwargs["transformed_query"], "fresh query")


if __name__ == "__main__":
	unittest.main()
