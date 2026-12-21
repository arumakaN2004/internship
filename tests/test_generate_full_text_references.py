import unittest
from contextlib import redirect_stdout
from io import StringIO
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

from src import generate_full_text, generate_snippets
from src.dataloader.search_papers import resolve_start_question_index


class FullTextReferenceTests(unittest.TestCase):
	def test_logs_s2ag_reference_retrieval_stages(self):
		searches = [
			{
				"papers": [
					{
						"paper": {
							"id": "https://arxiv.org/abs/2301.00001",
							"corpusId": 123,
						}
					}
				],
				"ranking": {"results": [{"arxiv_id": "2301.00001"}]},
			}
		]
		with (
			patch.object(
				generate_full_text,
				"get_reference_corpus_ids",
				return_value=[[456]],
			),
			patch.object(
				generate_full_text,
				"get_papers_info",
				return_value=[{"title": "Cited paper", "abstract": "Cited abstract"}],
			),
		):
			output = StringIO()
			with redirect_stdout(output):
				generate_full_text._retrieve_batch_reference_papers(searches)

		self.assertIn("Retrieving cited-paper CorpusIds from S2AG for 1", output.getvalue())
		self.assertIn("Found 1 unique cited-paper CorpusId(s)", output.getvalue())
		self.assertIn("Retrieving abstracts for 1 cited paper(s) from S2AG", output.getvalue())
		self.assertIn("Retrieved abstracts for 1 of 1 cited paper(s)", output.getvalue())

	def test_reference_ids_and_abstracts_can_be_retrieved_in_separate_stages(self):
		for pipeline in (generate_full_text, generate_snippets):
			with self.subTest(pipeline=pipeline.__name__):
				with patch.object(
					pipeline,
					"get_reference_corpus_ids",
					return_value=[[456, 789]],
				) as get_reference_corpus_ids:
					reference_ids = pipeline._retrieve_reference_corpus_ids(
						[123],
						verbose=True,
					)

				get_reference_corpus_ids.assert_called_once_with(
					[123],
					max_retries=30,
					verbose=True,
					batch_size=300,
				)
				self.assertEqual(reference_ids, [[456, 789]])

				with patch.object(
					pipeline,
					"get_papers_info",
					return_value=[
						{"title": "Cited paper one", "abstract": "First abstract"},
						{"title": "Cited paper two", "abstract": "Second abstract"},
					],
				) as get_papers_info:
					reference_abstracts = pipeline._retrieve_reference_abstracts(
						[456, 789],
						verbose=True,
					)

				get_papers_info.assert_called_once_with(
					[456, 789],
					fields=["title", "abstract"],
					max_retries=30,
					verbose=True,
					batch_size=300,
				)
				self.assertEqual(
					[reference_abstracts[corpus_id]["abstract"] for corpus_id in [456, 789]],
					["First abstract", "Second abstract"],
				)

	def test_loads_saved_search_results_for_matching_question(self):
		papers = [
			{
				"question": "first question",
				"transformed_query": "first transformed query",
				"paper": {"id": "https://arxiv.org/abs/2301.00001"},
			},
			{
				"question": "second question",
				"transformed_query": "second transformed query",
				"paper": {"id": "https://arxiv.org/abs/2301.00002"},
			},
		]

		transformed_query, question_papers = generate_full_text.load_saved_search_results(
			papers,
			"first question",
			1,
		)

		self.assertEqual(transformed_query, "first transformed query")
		self.assertEqual(question_papers, [papers[0]])

	def test_rejects_missing_saved_search_results(self):
		with self.assertRaisesRegex(ValueError, "Re-run search without --skip-search"):
			generate_full_text.load_saved_search_results([], "missing question", 1)

	def test_pipeline_uses_saved_search_results_when_search_is_skipped(self):
		args = Namespace(
			batch_size=1,
			checkpoint=Path("snap"),
			generation_output=Path("answers.jsonl"),
			max_input_tokens=None,
			model_name="query-model",
			arxiv_max_results=100,
			max_new_tokens=16,
			temperature=0.0,
			max_model_len=None,
			max_num_seqs=None,
			gpu_memory_utilization=None,
			papers=Path("papers.jsonl"),
			questions=Path("questions.jsonl"),
			ranking_top_k=2,
			generation_top_k=1,
			similarity_output=Path("similarities.jsonl"),
			quantization="none",
			verbose=False,
			skip_search=True,
		)
		model = Mock(embedding_dim=2, checkpoint_epoch=1)
		model_class = Mock()
		model_class.from_checkpoint.return_value = model
		model_module = ModuleType("src.model")
		model_module.AcademicEmbeddingModel = model_class
		saved_paper = {
			"question": "question",
			"transformed_query": "transformed query",
			"paper": {
				"id": "https://arxiv.org/abs/2301.00001",
				"title": "arXiv result",
				"abstract": "Abstract from arXiv API",
				"corpusId": 123,
			},
		}

		def mark_reranked(searches, *_args, **_kwargs):
			for search in searches:
				for rank, paper in enumerate(search["ranking"]["results"], start=1):
					paper["rank"] = rank
					paper["source_type"] = "arxiv"

		with (
			patch.object(generate_full_text, "parse_args", return_value=args),
			patch.object(generate_full_text, "load_queries_from_jsonl", return_value=["question"]),
			patch.object(generate_full_text, "load_papers", return_value=[saved_paper]),
			patch.object(
				generate_full_text,
				"transform_queries_in_subprocess",
			) as transform_query,
			patch.object(
				generate_full_text,
				"build_and_save_default_arxiv_results",
			) as search,
			patch.object(
				generate_full_text,
				"rank_papers_by_abstract_similarity",
				return_value=[
					{
						"question": "transformed query",
						"results": [
							{
								"arxiv_id": "2301.00001",
								"title": "arXiv result",
								"cosine_similarity": 0.8,
							}
						],
					}
				],
			),
			patch.object(
				generate_full_text,
				"_rerank_searches_with_references",
				side_effect=mark_reranked,
			),
			patch.object(
				generate_full_text,
				"_retrieve_batch_full_texts",
				return_value=[[{"text": "full text", "source": "arXiv result"}]],
			),
			patch.object(
				generate_full_text,
				"prepare_generation_chunks",
				return_value=[{"text": "prepared chunk"}],
			),
			patch.object(generate_full_text, "generate_answers_in_subprocess"),
			patch.object(generate_full_text, "save_similarity_results"),
			patch.dict(sys.modules, {"src.model": model_module}),
		):
			generate_full_text.main()

		transform_query.assert_not_called()
		search.assert_not_called()

	def test_pipeline_searches_with_saved_query_when_transform_is_skipped(self):
		args = Namespace(
			batch_size=1,
			checkpoint=Path("snap"),
			questions=Path("questions.jsonl"),
			quantization="none",
			ranking_top_k=1,
			generation_top_k=1,
			skip_search=False,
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
			patch.object(generate_full_text, "parse_args", return_value=args),
			patch.object(generate_full_text, "load_queries_from_jsonl", return_value=["question"]),
			patch.object(
				generate_full_text,
				"load_transformed_queries_from_jsonl",
				return_value=[
					{
						"question": "question",
						"question_index": 1,
						"transformed_query": "saved transformed query",
					}
				],
			),
			patch.object(
				generate_full_text,
				"transform_queries_in_subprocess",
			) as transform_query,
			patch.object(
				generate_full_text,
				"build_and_save_default_arxiv_results",
				side_effect=search_stop,
			) as search,
			patch.dict(sys.modules, {"src.model": model_module}),
		):
			with self.assertRaisesRegex(RuntimeError, "stop after search call"):
				generate_full_text.main()

		transform_query.assert_not_called()
		self.assertEqual(
			search.call_args.kwargs["transformed_query"],
			"saved transformed query",
		)

	def test_pipeline_regenerates_saved_query_for_a_different_question(self):
		args = Namespace(
			batch_size=1,
			checkpoint=Path("snap"),
			questions=Path("questions.jsonl"),
			quantization="none",
			ranking_top_k=1,
			generation_top_k=1,
			skip_search=False,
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
			patch.object(generate_full_text, "parse_args", return_value=args),
			patch.object(generate_full_text, "load_queries_from_jsonl", return_value=["current question"]),
			patch.object(
				generate_full_text,
				"load_transformed_queries_from_jsonl",
				return_value=[
					{
						"question": "stale question",
						"question_index": 1,
						"transformed_query": "stale query",
					}
				],
			),
			patch.object(
				generate_full_text,
				"transform_queries_in_subprocess",
				return_value=["fresh query"],
			) as transform_query,
			patch.object(
				generate_full_text,
				"save_transformed_query",
			) as save_query,
			patch.object(
				generate_full_text,
				"build_and_save_default_arxiv_results",
				side_effect=search_stop,
			) as search,
			patch.dict(sys.modules, {"src.model": model_module}),
		):
			with self.assertRaisesRegex(RuntimeError, "stop after search call"):
				generate_full_text.main()

		transform_query.assert_called_once_with(
			["current question"],
			model_name="query-model",
			max_new_tokens=16,
			temperature=0.0,
			max_model_len=None,
			max_num_seqs=None,
			gpu_memory_utilization=None,
		)
		save_query.assert_called_once_with(
			Path("saved_queries.jsonl"),
			"current question",
			1,
			"fresh query",
		)
		self.assertEqual(
			search.call_args.kwargs["transformed_query"],
			"fresh query",
		)

	def test_resolves_start_question_by_number_or_unique_text(self):
		questions = ["first question", "second question", "third question"]

		self.assertEqual(resolve_start_question_index(questions, "2"), 1)
		self.assertEqual(resolve_start_question_index(questions, "third"), 2)

		with self.assertRaisesRegex(ValueError, "between 1 and 3"):
			resolve_start_question_index(questions, "4")

	def test_pipeline_ranks_with_arxiv_api_abstracts_before_reference_expansion(self):
		args = Namespace(
			batch_size=1,
			checkpoint=Path("snap"),
			generation_output=Path("answers.jsonl"),
			max_input_tokens=None,
			model_name="query-model",
			arxiv_max_results=100,
			max_new_tokens=16,
			temperature=0.0,
			max_model_len=None,
			max_num_seqs=None,
			gpu_memory_utilization=None,
			papers=Path("papers.jsonl"),
			questions=Path("questions.jsonl"),
			ranking_top_k=2,
			generation_top_k=1,
			similarity_output=Path("similarities.jsonl"),
			quantization="none",
			verbose=False,
		)
		model = Mock(embedding_dim=2, checkpoint_epoch=1)
		model_class = Mock()
		model_class.from_checkpoint.return_value = model
		model_module = ModuleType("src.model")
		model_module.AcademicEmbeddingModel = model_class
		search_paper = {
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
			self.assertEqual(top_k, 100)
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
			patch.object(generate_full_text, "parse_args", return_value=args),
			patch.object(generate_full_text, "load_queries_from_jsonl", return_value=["question"]),
			patch.object(
				generate_full_text,
				"transform_queries_in_subprocess",
				return_value=["transformed query"],
			),
			patch.object(
				generate_full_text,
				"build_and_save_default_arxiv_results",
				side_effect=search,
			),
			patch.object(generate_full_text, "load_papers", return_value=[search_paper]),
			patch.object(
				generate_full_text,
				"rank_papers_by_abstract_similarity",
				side_effect=rank_papers,
			),
			patch.object(
				generate_full_text,
				"_rerank_searches_with_references",
				side_effect=mark_reranked,
			),
			patch.object(
				generate_full_text,
				"_retrieve_batch_full_texts",
				return_value=[[{"text": "full text", "source": "arXiv result"}]],
			),
			patch.object(
				generate_full_text,
				"prepare_generation_chunks",
				return_value=[{"text": "prepared chunk"}],
			),
			patch.object(generate_full_text, "generate_answers_in_subprocess"),
			patch.object(generate_full_text, "save_similarity_results"),
			patch.dict(sys.modules, {"src.model": model_module}),
		):
			generate_full_text.main()

	def test_fetches_reference_ids_and_abstracts_for_ranked_arxiv_results(self):
		searches = [
			{
				"ranking": {
					"results": [{"arxiv_id": "2301.00001", "title": "Ranked paper"}]
				},
				"papers": [
					{
						"paper": {
							"id": "https://arxiv.org/abs/2301.00001",
							"corpusId": 123,
						}
					},
					{
						"paper": {
							"id": "https://arxiv.org/abs/2301.00002",
							"corpusId": 777,
						}
					},
				],
			}
		]
		with (
			patch.object(
				generate_full_text,
				"get_reference_corpus_ids",
				return_value=[[456, 789]],
			) as get_reference_ids,
			patch.object(
				generate_full_text,
				"get_papers_info",
				return_value=[
					{"title": "Cited paper one", "abstract": "First cited abstract"},
					{"title": "Cited paper two", "abstract": "Second cited abstract"},
				],
			) as get_papers_info,
		):
			references = generate_full_text._retrieve_batch_reference_papers(
				searches,
				verbose=True,
			)

		get_reference_ids.assert_called_once_with(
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
			[paper["corpusId"] for paper in references[0]],
			[456, 789],
		)

	def test_reranks_references_with_initial_arxiv_results(self):
		searches = [
			{
				"transformed_query": "research query",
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
		references = [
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

		with patch.object(
			generate_full_text,
			"_retrieve_batch_reference_papers",
			return_value=references,
		):
			generate_full_text._rerank_searches_with_references(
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

	def test_shared_reference_similarity_is_calculated_per_query(self):
		searches = [
			{
				"transformed_query": "first query",
				"ranking": {
					"results": [
						{
							"arxiv_id": "2301.00001",
							"title": "First arXiv result",
							"abstract": "first abstract",
							"cosine_similarity": 0.8,
						}
					]
				},
			},
			{
				"transformed_query": "second query",
				"ranking": {
					"results": [
						{
							"arxiv_id": "2301.00002",
							"title": "Second arXiv result",
							"abstract": "second abstract",
							"cosine_similarity": 0.8,
						}
					]
				},
			},
		]
		shared_reference = {
			"id": "CorpusId:456",
			"corpusId": 456,
			"title": "Shared reference",
			"abstract": "reference abstract",
		}
		model = Mock()
		model.embedding_dim = 2
		model.encode_queries.return_value = np.array(
			[[1.0, 0.0], [0.0, 1.0]],
			dtype=np.float32,
		)
		model.encode_passages.return_value = np.array([[1.0, 0.0]], dtype=np.float32)

		with patch.object(
			generate_full_text,
			"_retrieve_batch_reference_papers",
			return_value=[[shared_reference], [shared_reference]],
		):
			generate_full_text._rerank_searches_with_references(
				searches,
				model,
				top_k=1,
				batch_size=4,
			)

		self.assertEqual(
			searches[0]["ranking"]["results"][0]["source_type"],
			"reference",
		)
		self.assertEqual(
			searches[1]["ranking"]["results"][0]["source_type"],
			"arxiv",
		)

	def test_retrieves_arxiv_text_with_grobid_and_reference_text_with_s2orc(self):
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
		with (
			patch("pathlib.Path.mkdir"),
			patch.object(generate_full_text, "download_selected_papers", return_value=[b"%PDF"]),
			patch.object(
				generate_full_text,
				"clean_pdf_bytes_batch",
				return_value=iter(["arXiv full text"]),
			),
			patch.object(
				generate_full_text,
				"get_papers_full_text",
				return_value={"456": "S2ORC full text"},
			) as get_full_text,
		):
			documents = generate_full_text._retrieve_batch_full_texts(searches)

		get_full_text.assert_called_once_with([456], max_retries=30, verbose=False)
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


if __name__ == "__main__":
	unittest.main()
