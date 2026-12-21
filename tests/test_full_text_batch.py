from contextlib import redirect_stdout
from io import StringIO
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

from src.generate_full_text import generate_full_text_batch as batch_pipeline


class BatchFullTextRetrievalTests(unittest.TestCase):
	@patch.object(batch_pipeline, "get_papers_full_text", return_value={"123": "Paper body."})
	def test_logs_retrieved_corpus_id_for_arxiv_paper(self, _get_papers_full_text):
		papers = [
			{
				"paper": {
					"id": "https://arxiv.org/abs/2301.00001",
					"corpusId": 123,
				}
			}
		]
		splitter = Mock()
		splitter.split_text.return_value = ["Paper chunk."]
		output = StringIO()

		with redirect_stdout(output):
			result = batch_pipeline.fetch_and_chunk_papers(papers, splitter)

		self.assertIn(
			"Retrieved Semantic Scholar CorpusId:123 for arXiv:2301.00001.",
			output.getvalue(),
		)
		self.assertEqual(result[0]["corpus_id"], 123)

	@patch.object(batch_pipeline, "get_papers_info")
	@patch.object(batch_pipeline, "get_reference_corpus_ids")
	def test_retrieves_reference_abstracts_only_for_initial_top_k(
		self,
		get_reference_corpus_ids,
		get_papers_info,
	):
		get_reference_corpus_ids.return_value = [[456, 789]]
		get_papers_info.return_value = [
			{"title": "Cited paper one", "abstract": "First cited abstract"},
			{"title": "Cited paper two", "abstract": "Second cited abstract"},
		]
		searches = [
			{
				"ranking": {
					"results": [
						{"arxiv_id": "2301.00001", "title": "Top result"},
					]
				},
				"papers": [
					{
						"paper": {
							"id": "https://arxiv.org/abs/2301.00001",
							"corpusId": 123,
						}
					}
				],
			}
		]

		references = batch_pipeline._retrieve_batch_reference_papers(searches, verbose=True)

		get_reference_corpus_ids.assert_called_once_with(
			[123],
			max_retries=30,
			verbose=True,
			batch_size=300,
		)
		get_papers_info.assert_called_once_with(
			[456, 789],
			fields=["title", "abstract"],
			max_retries=30,
			verbose=True,
			batch_size=300,
		)
		self.assertEqual(
			references,
			[
				[
					{
						"id": "CorpusId:456",
						"corpusId": 456,
						"title": "Cited paper one",
						"abstract": "First cited abstract",
					},
					{
						"id": "CorpusId:789",
						"corpusId": 789,
						"title": "Cited paper two",
						"abstract": "Second cited abstract",
					},
				]
			],
		)

	@patch.object(batch_pipeline, "_retrieve_batch_reference_papers")
	def test_reranks_initial_results_with_reference_abstracts(self, retrieve_references):
		retrieve_references.return_value = [
			[
				{
					"id": "CorpusId:456",
					"corpusId": 456,
					"title": "Relevant reference",
					"abstract": "relevant abstract",
				},
				{
					"id": "CorpusId:789",
					"corpusId": 789,
					"title": "Unrelated reference",
					"abstract": "unrelated abstract",
				},
			]
		]
		model = Mock()
		model.embedding_dim = 2
		model.encode_queries.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
		model.encode_passages.side_effect = lambda texts, **kwargs: np.array(
			[[1.0, 0.0] if text == "relevant abstract" else [0.0, 1.0] for text in texts],
			dtype=np.float32,
		)
		searches = [
			{
				"transformed_query": "query",
				"ranking": {
					"results": [
						{
							"arxiv_id": "2301.00001",
							"title": "Initial result",
							"abstract": "initial abstract",
							"cosine_similarity": 0.5,
						}
					]
				},
			}
		]

		batch_pipeline._rerank_searches_with_references(
			searches,
			model,
			top_k=2,
			batch_size=4,
		)

		results = searches[0]["ranking"]["results"]
		self.assertEqual(
			[paper["title"] for paper in results],
			["Relevant reference", "Initial result"],
		)
		self.assertEqual([paper["rank"] for paper in results], [1, 2])
		self.assertEqual(results[0]["source_type"], "reference")
		self.assertEqual(results[0]["corpus_id"], 456)
		self.assertAlmostEqual(results[0]["cosine_similarity"], 1.0)
		self.assertEqual(results[1]["source_type"], "arxiv")
		self.assertAlmostEqual(results[1]["cosine_similarity"], 0.5)

	@patch("pathlib.Path.mkdir")
	@patch.object(batch_pipeline, "clean_pdf_bytes", return_value="arXiv full text")
	@patch.object(batch_pipeline, "download_selected_papers", return_value=[b"%PDF"])
	@patch.object(batch_pipeline, "get_papers_full_text", return_value={"456": "S2ORC full text"})
	def test_uses_grobid_for_arxiv_and_s2orc_for_references(
		self,
		get_full_text,
		download_papers,
		clean_pdf,
		_,
	):
		searches = [
			{
				"ranking": {
					"results": [
						{
							"source_type": "arxiv",
							"arxiv_id": "2301.00001",
							"title": "arXiv paper",
						},
						{
							"source_type": "reference",
							"paper_id": "CorpusId:456",
							"corpus_id": 456,
							"title": "Cited paper",
						},
					]
				}
			}
		]

		documents = batch_pipeline._retrieve_batch_full_texts(searches)

		get_full_text.assert_called_once_with([456], max_retries=30, verbose=False)
		download_papers.assert_called_once_with(["https://arxiv.org/abs/2301.00001"])
		clean_pdf.assert_called_once()
		self.assertEqual(
			documents,
			[
				[
					{
						"text": "arXiv full text",
						"source": "arXiv paper",
						"source_type": "arxiv_api_search_result",
					},
					{
						"text": "S2ORC full text",
						"source": "Cited paper",
						"source_type": "citation_reference",
					},
				]
			],
		)


class BatchFullTextPipelineTests(unittest.TestCase):
	def test_searches_arxiv_with_semantic_scholar_ids_but_without_citations(self):
		args = Namespace(
			batch_size=4,
			checkpoint=Path("snap"),
			generation_output=Path("answers.jsonl"),
			max_input_tokens=None,
			model_name="query-model",
			arxiv_max_results=1,
			papers=Path("papers.jsonl"),
			questions=Path("questions.jsonl"),
			similarity_output=Path("similarities.jsonl"),
			ranking_top_k=3,
			generation_top_k=2,
			quantization="none",
			verbose=False,
		)
		model = Mock(embedding_dim=2, checkpoint_epoch=1)
		model_class = Mock()
		model_class.from_checkpoint.return_value = model
		model_module = ModuleType("src.model")
		model_module.AcademicEmbeddingModel = model_class
		arxiv_paper = {
			"paper": {
				"id": "https://arxiv.org/abs/2301.00001",
				"title": "arXiv result",
				"abstract": "Abstract from arXiv API",
				"corpusId": 123,
			}
		}

		def search(**kwargs):
			self.assertTrue(kwargs["include_corpus_ids"])
			self.assertFalse(kwargs["include_citations"])
			return args.papers

		def rank_papers(_, queries, records, top_k, batch_size):
			self.assertEqual(records[0]["paper"]["abstract"], "Abstract from arXiv API")
			self.assertEqual(queries, ["transformed query"])
			self.assertEqual(top_k, args.ranking_top_k)
			return [
				{
					"question": "transformed query",
					"results": [
						{
							"arxiv_id": "2301.00001",
							"title": "arXiv result",
							"abstract": "Abstract from arXiv API",
							"cosine_similarity": 0.8,
						}
					],
				}
			]

		def mark_reranked(searches, *_args, **_kwargs):
			for search in searches:
				for rank, paper in enumerate(search["ranking"]["results"], start=1):
					paper["rank"] = rank
					paper["source_type"] = "arxiv"

		with (
			patch.object(batch_pipeline, "parse_args", return_value=args),
			patch.object(batch_pipeline, "load_queries_from_jsonl", return_value=["question"]),
			patch.object(
				batch_pipeline,
				"transform_queries_in_subprocess",
				return_value=["transformed query"],
			),
			patch.object(
				batch_pipeline,
				"build_and_save_default_arxiv_results",
				side_effect=search,
			),
			patch.object(batch_pipeline, "load_papers", return_value=[arxiv_paper]),
			patch.object(
				batch_pipeline,
				"rank_papers_by_abstract_similarity",
				side_effect=rank_papers,
			),
			patch.object(
				batch_pipeline,
				"_rerank_searches_with_references",
				side_effect=mark_reranked,
			) as rerank,
			patch.object(
				batch_pipeline,
				"_retrieve_batch_full_texts",
				return_value=[[{"text": "full text", "source": "arXiv result"}]],
			),
			patch.object(
				batch_pipeline,
				"prepare_generation_chunks",
				return_value=[{"text": "prepared chunk"}],
			) as prepare_chunks,
			patch.object(batch_pipeline, "generate_answers_in_subprocess") as generate,
			patch.object(batch_pipeline, "save_similarity_results") as save_similarities,
			patch.dict(sys.modules, {"src.model": model_module}),
		):
			batch_pipeline.main()

		rerank.assert_called_once()
		self.assertEqual(prepare_chunks.call_args.kwargs["top_k"], args.generation_top_k)
		generate.assert_called_once()
		self.assertEqual(
			save_similarities.call_args.args[0][0]["results"][0]["source_type"],
			"arxiv",
		)


if __name__ == "__main__":
	unittest.main()
