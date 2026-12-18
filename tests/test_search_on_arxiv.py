import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.dataloader.search_papers import (
	build_and_save_arxiv_corpus_ids,
	build_and_save_default_arxiv_results,
	main,
	search_transformed_queries_on_arxiv,
)


class SearchOnArxivTests(unittest.TestCase):
	@patch(
		"src.dataloader.search_papers.get_corpus_id_from_arxiv",
		return_value=[12345, 67890],
	)
	@patch("src.dataloader.search_papers._search_arxiv")
	def test_saves_query_with_each_resolved_corpus_id(self, search_arxiv, get_corpus_ids):
		search_arxiv.return_value = [
			{"id": "https://arxiv.org/abs/2301.01234v2"},
			{"id": "https://arxiv.org/abs/2302.00001"},
		]

		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = build_and_save_arxiv_corpus_ids(
				"  research query  ",
				output_dir=temp_dir,
			)
			records = [
				json.loads(line)
				for line in Path(output_path).read_text(encoding="utf-8").splitlines()
			]

		search_arxiv.assert_called_once_with("research query", max_results=5)
		get_corpus_ids.assert_called_once_with(["2301.01234", "2302.00001"])
		self.assertEqual(
			records,
			[
				{"query": "research query", "corpusId": 12345},
				{"query": "research query", "corpusId": 67890},
			],
		)

	@patch("src.dataloader.search_papers._search_arxiv")
	def test_rejects_empty_query_before_searching(self, search_arxiv):
		with self.assertRaisesRegex(ValueError, "query must not be empty"):
			build_and_save_arxiv_corpus_ids(" \t ")
		search_arxiv.assert_not_called()

	@patch("src.dataloader.search_papers._search_arxiv")
	def test_search_api_rejects_multiple_queries(self, search_arxiv):
		with self.assertRaisesRegex(TypeError, "query must be a string"):
			search_transformed_queries_on_arxiv(
				["first query", "second query"],
				include_citations=False,
			)
		search_arxiv.assert_not_called()

	@patch("src.dataloader.search_papers.build_and_save_arxiv_corpus_ids")
	def test_cli_passes_positional_query_to_search(self, build_and_save):
		with patch.object(
			sys,
			"argv",
			[
				"search_papers.py",
				"research query",
				"--arxiv-max-results",
				"8",
			],
		):
			main()

		build_and_save.assert_called_once_with(
			query="research query",
			arxiv_max_results=8,
			output_dir=Path(__file__).resolve().parents[1] / "data",
			filename="papers.jsonl",
		)

	@patch("src.dataloader.search_papers.get_paper_info")
	@patch(
		"src.dataloader.search_papers.get_corpus_id_from_arxiv",
		return_value=[12345],
	)
	@patch("src.dataloader.search_papers._search_arxiv")
	def test_can_save_only_arxiv_search_results(
		self,
		search_arxiv,
		get_corpus_id,
		get_paper_info,
	):
		search_arxiv.return_value = [
			{
				"id": "http://arxiv.org/abs/2301.01234v1",
				"title": "A paper",
				"abstract": "An abstract",
			}
		]

		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = build_and_save_default_arxiv_results(
				"research query",
				output_dir=temp_dir,
				include_citations=False,
				original_query="a research question",
			)
			records = [
				json.loads(line)
				for line in Path(output_path).read_text(encoding="utf-8").splitlines()
			]

		search_arxiv.assert_called_once_with("research query", max_results=5)
		self.assertEqual(len(records), 1)
		self.assertEqual(records[0]["question"], "a research question")
		self.assertEqual(records[0]["paper"]["id"], "http://arxiv.org/abs/2301.01234v1")
		self.assertEqual(records[0]["paper"]["corpusId"], 12345)
		get_corpus_id.assert_called_once_with(["2301.01234"])
		get_paper_info.assert_not_called()

	@patch("src.dataloader.search_papers.get_paper_info")
	@patch(
		"src.dataloader.search_papers.get_corpus_id_from_arxiv",
		return_value=[12345],
	)
	@patch("src.dataloader.search_papers._search_arxiv")
	def test_search_results_include_citations_by_arxiv_id(
		self,
		search_arxiv,
		get_corpus_id,
		get_paper_info,
	):
		search_arxiv.return_value = [
			{
				"id": "http://arxiv.org/abs/2301.01234v2",
				"title": "A paper",
				"abstract": "An abstract",
			}
		]
		citations = [{"paperId": "cited-paper", "abstract": "Cited abstract"}]
		get_paper_info.return_value = {"citations": citations}

		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = build_and_save_default_arxiv_results(
				"research query",
				output_dir=temp_dir,
				original_query="a research question",
			)
			records = [
				json.loads(line)
				for line in Path(output_path).read_text(encoding="utf-8").splitlines()
			]

		get_paper_info.assert_called_once_with(
			12345,
			fields=["citations.corpusId", "citations.abstract"],
		)
		self.assertEqual(len(records), 2)
		self.assertEqual(records[0]["transformed_query"], "research query")
		self.assertEqual(records[0]["question"], "a research question")
		self.assertEqual(records[0]["paper"]["citations"], citations)
		self.assertEqual(records[0]["paper"]["abstract"], "An abstract")
		self.assertEqual(records[1]["transformed_query"], "research query")
		self.assertEqual(records[1]["question"], "a research question")
		self.assertEqual(records[1]["paper"], citations[0])
		get_corpus_id.assert_called_once_with(["2301.01234"])

	@patch("src.dataloader.search_papers._search_arxiv")
	def test_saved_papers_retain_their_originating_question(self, search_arxiv):
		search_arxiv.side_effect = [
			[{"id": "https://arxiv.org/abs/2301.00001", "title": "Paper A", "abstract": "A"}],
		]

		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = build_and_save_default_arxiv_results(
				"query-a",
				output_dir=temp_dir,
				include_citations=False,
				original_query="question a",
			)
			records = [
				json.loads(line)
				for line in Path(output_path).read_text(encoding="utf-8").splitlines()
			]

		self.assertEqual(
			[(record["question"], record["paper"]["title"]) for record in records],
			[("question a", "Paper A")],
		)
		self.assertEqual(search_arxiv.call_count, 1)


if __name__ == "__main__":
	unittest.main()
