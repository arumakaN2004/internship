import unittest
from unittest.mock import patch

from src.generate_snippets import generate_snippets_batch as batch_pipeline


class BatchSnippetHelpersTests(unittest.TestCase):
	@patch.object(batch_pipeline, "get_abstract", return_value=["Fetched abstract"])
	def test_fetches_missing_abstracts_once_for_all_searches(self, get_abstract):
		searches = [
			{
				"papers": [
					{"paper": {"id": "https://arxiv.org/abs/2301.00001", "corpusId": 123}},
					{
						"paper": {
							"id": "https://arxiv.org/abs/2301.00002",
							"corpusId": 456,
							"abstract": "Existing abstract",
						}
					},
				]
			},
			{
				"papers": [
					{"paper": {"id": "https://arxiv.org/abs/2301.00003", "corpusId": 123}}
				]
			},
		]

		batch_pipeline._ensure_batch_paper_abstracts(searches)

		get_abstract.assert_called_once_with(
			[123],
			verbose=False,
			batch_size=300,
			max_retries=30,
		)
		self.assertEqual(
			searches[0]["papers"][0]["paper"]["abstract"],
			"Fetched abstract",
		)
		self.assertEqual(
			searches[1]["papers"][0]["paper"]["abstract"],
			"Fetched abstract",
		)
		self.assertEqual(
			searches[0]["papers"][1]["paper"]["abstract"],
			"Existing abstract",
		)

	@patch.object(batch_pipeline, "get_papers_info")
	@patch.object(batch_pipeline, "get_reference_corpus_ids", return_value=[[30], [30, 40]])
	def test_retrieves_reference_metadata_once_for_all_searches(
		self,
		get_reference_corpus_ids,
		get_papers_info,
	):
		get_papers_info.return_value = [
			{"title": "Reference 30", "abstract": "Abstract 30"},
			{"title": "Reference 40", "abstract": "Abstract 40"},
		]
		searches = [
			{
				"papers": [{"paper": {"id": "https://arxiv.org/abs/2301.00001", "corpusId": 10}}],
				"ranking": {"results": [{"arxiv_id": "2301.00001"}]},
			},
			{
				"papers": [{"paper": {"id": "https://arxiv.org/abs/2301.00002", "corpusId": 20}}],
				"ranking": {"results": [{"arxiv_id": "2301.00002"}]},
			},
		]

		references = batch_pipeline._retrieve_batch_reference_papers(searches, verbose=True)

		get_reference_corpus_ids.assert_called_once_with(
			[10, 20],
			max_retries=30,
			verbose=True,
			batch_size=300,
		)
		get_papers_info.assert_called_once_with(
			[30, 40],
			fields=["title", "abstract"],
			max_retries=30,
			verbose=True,
			batch_size=300,
		)
		self.assertEqual(
			[[paper["corpusId"] for paper in search] for search in references],
			[[30], [30, 40]],
		)

	@patch("pathlib.Path.mkdir")
	@patch.object(
		batch_pipeline,
		"search_paper_snippets",
		return_value=[
			{"paper": {"corpusId": 30}, "snippet": {"text": "Snippet 30"}},
			{"paper": {"corpusId": 40}, "snippet": {"text": "Snippet 40"}},
		],
	)
	def test_deduplicates_snippet_searches_for_identical_queries(
		self,
		search_paper_snippets,
		_,
	):
		searches = [
			{
				"transformed_query": "same query",
				"ranking": {
					"results": [
						{
							"source_type": "reference",
							"paper_id": "CorpusId:30",
							"corpus_id": 30,
							"title": "First source",
						}
					]
				},
			},
			{
				"transformed_query": "same query",
				"ranking": {
					"results": [
						{
							"source_type": "reference",
							"paper_id": "CorpusId:40",
							"corpus_id": 40,
							"title": "Second source",
						}
					]
				},
			},
		]

		documents = batch_pipeline._retrieve_batch_documents(searches)

		search_paper_snippets.assert_called_once_with(
			[30, 40],
			"same query",
			max_retries=30,
			verbose=False,
		)
		self.assertEqual(
			documents,
			[
				[
					{
						"text": "Snippet 30",
						"source": "First source",
						"source_type": "citation_reference",
					}
				],
				[
					{
						"text": "Snippet 40",
						"source": "Second source",
						"source_type": "citation_reference",
					}
				],
			],
		)


if __name__ == "__main__":
	unittest.main()
