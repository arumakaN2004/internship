import unittest
from unittest.mock import patch

from src.generate_snippets.generate_snippets import _retrieve_selected_snippets


class SnippetRetrievalTests(unittest.TestCase):
	@patch("src.generate_snippets.generate_snippets.search_paper_snippets")
	def test_searches_selected_papers_and_builds_generation_documents(
		self,
		search_snippets,
	):
		search_snippets.return_value = [
			{
				"paper": {"corpusId": 456},
				"snippet": {"text": "Second ranked excerpt"},
			},
			{
				"paper": {"corpusId": 123},
				"snippet": {"text": "First paper excerpt"},
			},
			{"paper": {"corpusId": 123}, "snippet": {"text": "  "}},
		]
		papers = [
			{"paper": {"id": "https://arxiv.org/abs/2301.00001", "corpusId": 123}},
			{"paper": {"id": "https://arxiv.org/abs/2301.00002", "corpusId": 456}},
		]
		selected_papers = [
			{"arxiv_id": "2301.00001", "title": "First paper"},
			{"arxiv_id": "2301.00002", "title": "Second paper"},
		]

		documents = _retrieve_selected_snippets(
			papers,
			selected_papers,
			"transformed query",
			verbose=True,
		)

		search_snippets.assert_called_once_with(
			[123, 456],
			"transformed query",
			max_retries=30,
			verbose=True,
		)
		self.assertEqual(
			documents,
			[
				{"text": "Second ranked excerpt", "source": "Second paper"},
				{"text": "First paper excerpt", "source": "First paper"},
			],
		)

	@patch("src.generate_snippets.generate_snippets.search_paper_snippets")
	def test_rejects_selected_papers_without_a_corpus_id(self, search_snippets):
		with self.assertRaisesRegex(ValueError, "missing a valid Semantic Scholar CorpusId"):
			_retrieve_selected_snippets(
				[],
				[{"arxiv_id": "2301.00001", "title": "Missing CorpusId"}],
				"transformed query",
			)

		search_snippets.assert_not_called()


if __name__ == "__main__":
	unittest.main()
