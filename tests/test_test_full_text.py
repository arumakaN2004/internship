import unittest
from pathlib import Path
from unittest.mock import patch

from src.generate_full_text.generate_full_text_online import (
	_retrieve_search_result_abstracts,
	_retrieve_selected_full_texts,
	parse_args,
)


class ArgumentParsingTests(unittest.TestCase):
	def test_default_paths_are_relative_to_the_project_root(self):
		project_root = Path(__file__).resolve().parents[1]
		with patch("sys.argv", ["generate_full_text_online"]):
			args = parse_args()

		self.assertEqual(args.checkpoint, project_root / "snap")
		self.assertEqual(args.questions, project_root / "data" / "questions.jsonl")
		self.assertEqual(args.papers, project_root / "data" / "papers.jsonl")


class AbstractRetrievalTests(unittest.TestCase):
	@patch("src.generate_full_text.generate_full_text_online.get_abstract")
	def test_uses_corpus_ids_to_fetch_abstracts(self, get_abstract):
		get_abstract.return_value = ["Semantic Scholar abstract", None]
		papers = [
			{
				"paper": {
					"id": "https://arxiv.org/abs/2301.00001",
					"corpusId": 123,
					"abstract": "arXiv abstract",
				}
			},
			{"paper": {"paperId": "non-arxiv-citation"}},
			{
				"paper": {
					"id": "https://arxiv.org/abs/2301.00002",
					"corpusId": 456,
					"abstract": "another arXiv abstract",
				}
			},
		]

		abstracts = _retrieve_search_result_abstracts(papers)

		get_abstract.assert_called_once_with(
			[123, 456],
			verbose=False,
			batch_size=300,
			max_retries=30,
		)
		self.assertEqual(abstracts, ["Semantic Scholar abstract", None, None])

	@patch("src.generate_full_text.generate_full_text_online.get_abstract")
	def test_rejects_arxiv_papers_without_a_corpus_id(self, get_abstract):
		with self.assertRaisesRegex(ValueError, "missing a valid corpusId"):
			_retrieve_search_result_abstracts(
				[{"paper": {"id": "https://arxiv.org/abs/2301.00001"}}],
			)

		get_abstract.assert_not_called()


class FullTextRetrievalTests(unittest.TestCase):
	@patch("src.generate_full_text.generate_full_text_online.get_papers_full_text")
	def test_fetches_full_text_for_selected_papers_by_corpus_id(self, get_full_text):
		get_full_text.return_value = {
			"123": "Selected paper text",
			"456": "Unselected paper text",
		}
		papers = [
			{
				"paper": {
					"id": "https://arxiv.org/abs/2301.00001",
					"corpusId": 123,
				}
			},
			{
				"paper": {
					"id": "https://arxiv.org/abs/2301.00002",
					"corpusId": 456,
				}
			},
		]
		selected_papers = [
			{
				"arxiv_id": "2301.00001",
				"title": "Selected paper",
			}
		]

		documents = _retrieve_selected_full_texts(
			papers,
			selected_papers,
			verbose=True,
		)

		get_full_text.assert_called_once_with(
			[123],
			max_retries=30,
			verbose=True,
		)
		self.assertEqual(
			documents,
			[
				{
					"text": "Selected paper text",
					"source": "Selected paper",
					"source_type": "arxiv_api_search_result",
				}
			],
		)

	@patch("src.generate_full_text.generate_full_text_online.get_papers_full_text")
	def test_rejects_selected_papers_without_a_corpus_id(self, get_full_text):
		with self.assertRaisesRegex(ValueError, "missing a valid Semantic Scholar CorpusId"):
			_retrieve_selected_full_texts(
				[],
				[{"arxiv_id": "2301.00001", "title": "Missing CorpusId"}],
			)

		get_full_text.assert_not_called()


if __name__ == "__main__":
	unittest.main()
