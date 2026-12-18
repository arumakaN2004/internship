import unittest
from unittest.mock import call, patch

from src import generate_snippets


class ReferenceSnippetRetrievalTests(unittest.TestCase):
	@patch("pathlib.Path.mkdir")
	@patch.object(generate_snippets, "get_papers_full_text")
	@patch.object(generate_snippets, "search_paper_snippets")
	def test_retrieves_reference_snippets_using_transformed_queries(
		self,
		search_paper_snippets,
		get_papers_full_text,
		_,
	):
		search_paper_snippets.side_effect = [
			[
				{"paper": {"corpusId": 30}, "snippet": {"text": " Relevant passage "}},
				{"paper": {"corpusId": 40}, "snippet": {"text": "  "}},
				{"paper": {"corpusId": 999}, "snippet": {"text": "Unselected paper"}},
			],
			[{"paper": {"corpusId": 50}, "snippet": {"text": "Another passage"}}],
		]
		searches = [
			{
				"transformed_query": "same query",
				"ranking": {
					"results": [
						{"source_type": "reference", "corpus_id": 30, "title": "First source"}
					]
				},
			},
			{
				"transformed_query": "same query",
				"ranking": {
					"results": [
						{"source_type": "reference", "corpus_id": 40, "title": "Second source"}
					]
				},
			},
			{
				"transformed_query": "other query",
				"ranking": {
					"results": [
						{"source_type": "reference", "corpus_id": 50, "title": "Third source"}
					]
				},
			},
		]

		documents = generate_snippets._retrieve_batch_full_texts(searches)

		self.assertEqual(
			search_paper_snippets.call_args_list,
			[
				call([30, 40], "same query", max_retries=30, verbose=False),
				call([50], "other query", max_retries=30, verbose=False),
			],
		)
		get_papers_full_text.assert_not_called()
		self.assertEqual(
			documents,
			[
				[
					{
						"text": "Relevant passage",
						"source": "First source",
						"source_type": "citation_reference",
					}
				],
				[],
				[
					{
						"text": "Another passage",
						"source": "Third source",
						"source_type": "citation_reference",
					}
				],
			],
		)


if __name__ == "__main__":
	unittest.main()
