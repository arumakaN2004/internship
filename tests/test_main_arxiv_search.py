import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import main


class ArxivKeywordSearchTests(unittest.TestCase):
	def test_searches_keywords_and_prints_paper_details(self):
		papers = [
			{
				"id": "https://arxiv.org/abs/2301.01234",
				"title": "A research paper",
				"published": "2023-01-03T00:00:00Z",
				"authors": ["Author One", "Author Two"],
				"abstract": "A short abstract.",
			}
		]
		with (
			patch.object(
				sys,
				"argv",
				["main.py", "retrieval augmented generation", "--max-results", "3"],
			),
			patch.object(
				main,
				"search_transformed_queries_on_arxiv",
				return_value={
					"transformed_query": "retrieval augmented generation",
					"arxiv_results": {
						"retrieval augmented generation": papers,
					},
				},
			) as search,
			redirect_stdout(StringIO()) as output,
		):
			main.main()

		search.assert_called_once_with(
			"retrieval augmented generation",
			arxiv_max_results=3,
			include_citations=False,
			include_corpus_ids=False,
		)
		self.assertIn("A research paper", output.getvalue())
		self.assertIn("https://arxiv.org/abs/2301.01234", output.getvalue())
		self.assertIn("Author One, Author Two", output.getvalue())

	def test_rejects_non_positive_max_results_before_searching(self):
		with (
			patch.object(sys, "argv", ["main.py", "AI", "--max-results", "0"]),
			patch.object(main, "search_transformed_queries_on_arxiv") as search,
			redirect_stdout(StringIO()),
			redirect_stderr(StringIO()) as stderr,
		):
			with self.assertRaises(SystemExit):
				main.main()

		self.assertIn("--max-results must be at least 1", stderr.getvalue())
		search.assert_not_called()


if __name__ == "__main__":
	unittest.main()
