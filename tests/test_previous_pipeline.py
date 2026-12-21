import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

import src.generate_previous as test_previous
from src.generate_previous import (
	embed_and_save,
	fetch_and_chunk_papers,
	load_saved_search_results,
	rank_papers_by_abstract_similarity,
	save_transformed_query,
	save_similarity_results,
)


class PreviousPipelineTests(unittest.TestCase):
	def test_save_transformed_query_updates_one_question_record(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = Path(temp_dir) / "transformed_queries.jsonl"
			save_transformed_query(
				output_path,
				"Question A",
				1,
				"first query",
			)
			save_transformed_query(
				output_path,
				"Question B",
				2,
				"second query",
			)
			save_transformed_query(
				output_path,
				"Question A",
				1,
				"updated first query",
			)

			records = [
				json.loads(line)
				for line in output_path.read_text(encoding="utf-8").splitlines()
				if line
			]

		self.assertEqual(
			records,
			[
				{
					"question": "Question A",
					"question_index": 1,
					"transformed_query": "updated first query",
				},
				{
					"question": "Question B",
					"question_index": 2,
					"transformed_query": "second query",
				},
			],
		)

	def test_main_uses_saved_results_without_transforming_or_searching(self):
		args = Namespace(
			batch_size=2,
			checkpoint=Path("snap"),
			quantization="none",
			questions=Path("questions.jsonl"),
			papers=Path("papers.jsonl"),
			top_k=1,
			verbose=False,
			skip_search=True,
			model_name=test_previous.RAGConfig().model_name,
			temperature=test_previous.RAGConfig().temperature,
			max_new_tokens=test_previous.RAGConfig().max_new_tokens,
			max_model_len=None,
			max_num_seqs=None,
			max_input_tokens=None,
			generation_output=Path("answers.jsonl"),
			similarity_output=Path("similarities.jsonl"),
		)
		embedding_model = Mock(embedding_dim=3, checkpoint_epoch=1)
		model_module = ModuleType("src.model")

		class FakeAcademicEmbeddingModel:
			@staticmethod
			def from_checkpoint(*args, **kwargs):
				return embedding_model

		model_module.AcademicEmbeddingModel = FakeAcademicEmbeddingModel
		saved_papers = [
			{
				"question": "first question",
				"question_index": 1,
				"transformed_query": "first query",
				"paper": {
					"id": "https://arxiv.org/abs/2301.01234",
					"corpusId": 123,
					"title": "First paper",
				},
			},
			{
				"question": "second question",
				"question_index": 2,
				"transformed_query": "second query",
				"paper": {
					"id": "https://arxiv.org/abs/2302.01234",
					"corpusId": 456,
					"title": "Second paper",
				},
			},
		]
		rankings = [
			{
				"results": [
					{
						"rank": 1,
						"arxiv_id": "2301.01234",
						"title": "First paper",
						"cosine_similarity": 0.9,
					}
				]
			},
			{
				"results": [
					{
						"rank": 1,
						"arxiv_id": "2302.01234",
						"title": "Second paper",
						"cosine_similarity": 0.8,
					}
				]
			},
		]

		with (
			patch.object(test_previous, "parse_args", return_value=args),
			patch.object(
				test_previous,
				"load_queries_from_jsonl",
				return_value=["first question", "second question"],
			),
			patch.object(test_previous, "load_papers", return_value=saved_papers) as load_papers,
			patch.object(test_previous, "transform_queries_in_subprocess") as transform,
			patch.object(test_previous, "build_and_save_default_arxiv_results") as search,
			patch.object(test_previous, "get_abstract", return_value=["a", "b"]),
			patch.object(
				test_previous,
				"rank_papers_by_abstract_similarity",
				return_value=rankings,
			),
			patch.object(
				test_previous,
				"_retrieve_paper_full_texts",
				return_value={
					"2301.01234": "first full text",
					"2302.01234": "second full text",
				},
			),
			patch.object(
				test_previous,
				"prepare_generation_chunks",
				return_value=[{"text": "prepared chunk"}],
			),
			patch.object(test_previous, "generate_answers_in_subprocess") as generate,
			patch.object(test_previous, "save_similarity_results") as save_similarity,
			patch.dict(sys.modules, {"src.model": model_module}),
		):
			test_previous.main()

		load_papers.assert_called_once_with(args.papers)
		transform.assert_not_called()
		search.assert_not_called()
		self.assertEqual(save_similarity.call_count, 2)
		generate.assert_called_once()

	def test_main_regenerates_saved_query_for_a_different_question(self):
		args = Namespace(
			batch_size=1,
			checkpoint=Path("snap"),
			quantization="none",
			questions=Path("questions.jsonl"),
			papers=Path("papers.jsonl"),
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
			arxiv_max_results=10,
		)
		model = Mock(embedding_dim=2, checkpoint_epoch=1)
		model_class = Mock()
		model_class.from_checkpoint.return_value = model
		model_module = ModuleType("src.model")
		model_module.AcademicEmbeddingModel = model_class
		search_stop = RuntimeError("stop after search call")

		with (
			patch.object(test_previous, "parse_args", return_value=args),
			patch.object(
				test_previous,
				"load_queries_from_jsonl",
				return_value=["current question"],
			),
			patch.object(
				test_previous,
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
				test_previous,
				"transform_queries_in_subprocess",
				return_value=["fresh query"],
			) as transform_query,
			patch.object(test_previous, "save_transformed_query") as save_query,
			patch.object(
				test_previous,
				"build_and_save_default_arxiv_results",
				side_effect=search_stop,
			) as search,
			patch.dict(sys.modules, {"src.model": model_module}),
		):
			with self.assertRaisesRegex(RuntimeError, "stop after search call"):
				test_previous.main()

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
		search.assert_called_once()
		self.assertEqual(search.call_args.kwargs["transformed_query"], "fresh query")

	def test_loads_saved_results_for_the_requested_question(self):
		papers = [
			{
				"question": "first question",
				"question_index": 1,
				"transformed_query": "first query",
				"paper": {"id": "https://arxiv.org/abs/2301.01234"},
			},
			{
				"question": "first question",
				"question_index": 2,
				"transformed_query": "second query",
				"paper": {"id": "https://arxiv.org/abs/2302.01234"},
			},
		]

		transformed_query, results = load_saved_search_results(
			papers,
			"first question",
			2,
		)

		self.assertEqual(transformed_query, "second query")
		self.assertEqual(results, [papers[1]])

	def test_rejects_missing_saved_results_for_a_question(self):
		with self.assertRaisesRegex(
			ValueError,
			"no saved arXiv records match this question",
		):
			load_saved_search_results([], "missing question")

	def _legacy_test_main_rejects_multiple_questions(self):
		args = Namespace(
			batch_size=1,
			top_k=1,
			questions=Path("questions.jsonl"),
			skip_search=False,
		)
		with (
			patch.object(test_previous, "parse_args", return_value=args),
			patch.object(
				test_previous,
				"load_queries_from_jsonl",
				return_value=["first question", "second question"],
			),
			patch.object(test_previous, "transform_queries_in_subprocess") as transform,
		):
			with self.assertRaisesRegex(ValueError, "Exactly one question"):
				test_previous.main()

		transform.assert_not_called()

	@patch(
		"src.generate_previous._retrieve_paper_full_texts",
		return_value={"2301.01234": "Paper text"},
	)
	def test_fetches_full_text_using_arxiv_pdf_and_grobid(self, retrieve_text):
		papers = [
			{"paper": {"id": "https://arxiv.org/abs/2301.01234", "corpusId": 123}},
			{"paper": {"id": "https://arxiv.org/abs/2302.00001"}},
		]
		splitter = Mock()
		splitter.split_text.return_value = ["Paper chunk."]

		result = fetch_and_chunk_papers(papers, splitter)

		retrieve_text.assert_called_once_with(
			[
				{"arxiv_id": "2301.01234", "title": ""},
				{"arxiv_id": "2302.00001", "title": ""},
			],
			test_previous.GrobidConfig(),
			verbose=False,
		)
		self.assertEqual([paper["arxiv_id"] for paper in result], ["2301.01234"])

	def _legacy_test_main_ranks_papers_before_fetching_full_text(self):
		events = []
		papers_path = Path("papers.jsonl")
		args = Namespace(
			batch_size=4,
			checkpoint=Path("snap"),
			model_name="query-model",
			arxiv_max_results=3,
			questions=Path("questions.jsonl"),
			papers=Path("papers.jsonl"),
			embedded_chunks=Path("embedded_chunks.jsonl"),
			generation_output=Path("generated_answers.jsonl"),
			top_k=5,
			similarity_output=Path("similarities.jsonl"),
			quantization="none",
			skip_search=False,
			verbose=False,
		)

		class FakeSplitterConfig:
			def __init__(self, batch_size):
				self.batch_size = batch_size

		class FakeAcademicEmbeddingModel:
			checkpoint_epoch = 2
			embedding_dim = 3

			@staticmethod
			def from_checkpoint(checkpoint, quantization, device):
				events.append("load_model")
				self.assertEqual(device, "cpu")
				return embedding_model

			@staticmethod
			def encode_queries(queries, *, batch_size=None):
				return np.array(
					[[1.0, 0.0, 0.0]],
					dtype=np.float32,
				)

		embedding_model = FakeAcademicEmbeddingModel()
		chunked_papers = [
			{
				"arxiv_id": "paper-a",
				"paper": {"title": "Paper A"},
				"full_text": "The complete paper text.",
				"chunks": ["text-a"],
			}
		]
		preprocessing_module = ModuleType("src.dataloader.data_preprocessing")
		preprocessing_module.SemanticNodeSplitter = Mock(return_value="splitter")
		preprocessing_module.SplitterConfig = FakeSplitterConfig
		preprocessing_module.TransformerSentenceEmbedder = Mock(return_value=object())
		model_module = ModuleType("src.model")
		model_module.AcademicEmbeddingModel = FakeAcademicEmbeddingModel

		def save_search_results(**kwargs):
			events.append("search")
			self.assertFalse(kwargs["include_citations"])
			self.assertEqual(kwargs["transformed_query"], "formatted-a")
			self.assertEqual(kwargs["original_query"], "question-a")
			return papers_path

		with (
			patch.object(test_previous, "parse_args", return_value=args),
			patch.object(
				test_previous,
				"load_queries_from_jsonl",
				return_value=["question-a"],
			),
			patch.object(
				test_previous,
				"transform_queries_with_llm",
				return_value="formatted-a",
			) as transform,
			patch.object(test_previous, "build_and_save_default_arxiv_results", side_effect=save_search_results),
			patch.object(test_previous, "load_papers", return_value=[{"paper": {}}]),
			patch.object(
				test_previous,
				"rank_papers_by_abstract_similarity",
				side_effect=lambda *args, **kwargs: events.append("rank")
				or [
					{
						"question": "question-a",
						"results": [
							{
								"rank": 1,
								"arxiv_id": "paper-a",
								"title": "Paper A",
								"cosine_similarity": 0.9,
							}
						],
					},
				],
			) as rank,
			patch.object(
				test_previous,
				"save_similarity_results",
				side_effect=lambda *args: events.append("save_similarities"),
			),
			patch.object(
				test_previous,
				"fetch_and_chunk_papers",
				side_effect=lambda papers, splitter, verbose, arxiv_ids: events.append(
					("chunk_full_text", arxiv_ids)
				)
				or chunked_papers,
			),
			patch.object(
				test_previous,
				"embed_and_save",
				side_effect=lambda *args, **kwargs: events.append("embed_chunks"),
			) as embed_chunks,
			patch.object(
				test_previous,
				"generate_response",
				side_effect=lambda *args, **kwargs: events.append("generate")
				or Mock(answer="Generated answer."),
			) as generate,
			patch.dict(
				sys.modules,
				{
					"src.dataloader.data_preprocessing": preprocessing_module,
					"src.model": model_module,
				},
			),
		):
			test_previous.main()

		self.assertEqual(
			events,
			[
				"search",
				"load_model",
				"rank",
				"save_similarities",
				("chunk_full_text", {"paper-a"}),
				"embed_chunks",
				"generate",
			],
		)
		transform.assert_called_once_with(
			"question-a",
			model_name="query-model",
			max_new_tokens=32,
			temperature=0.0,
		)
		embed_chunks.assert_called_once_with(
			embedding_model,
			chunked_papers,
			args.embedded_chunks,
			batch_size=args.batch_size,
		)
		rank.assert_called_once()
		self.assertEqual(
			rank.call_args.args,
			(
				embedding_model,
				["question-a"],
				[{"paper": {}}],
				args.top_k,
				args.batch_size,
			),
		)
		np.testing.assert_array_equal(
			rank.call_args.kwargs["question_embeddings"],
			[[1.0, 0.0, 0.0]],
		)
		self.assertEqual(generate.call_count, 1)
		self.assertEqual(
			[call.args[:2] for call in generate.call_args_list],
			[
				(
					"question-a",
					[{"text": "The complete paper text.", "source": "Paper A"}],
				)
			],
		)
		for call in generate.call_args_list:
			self.assertEqual(call.args[2], embedding_model)
			self.assertEqual(
				call.kwargs,
				{
					"config": test_previous.RAGConfig(),
					"top_k": args.top_k,
					"batch_size": args.batch_size,
					"output_path": args.generation_output,
				},
			)

	@patch("src.generate_previous._retrieve_paper_full_texts")
	def test_downloads_and_chunks_unique_arxiv_papers(
		self,
		retrieve_text,
	):
		papers = [
			{
				"transformed_query": "first query",
				"paper": {
					"id": "https://arxiv.org/abs/2301.01234v2",
					"title": "A paper",
					"corpusId": 123,
				},
			},
			{
				"transformed_query": "second query",
				"paper": {
					"id": "https://arxiv.org/abs/2301.01234v1",
					"title": "A paper",
					"corpusId": 123,
				},
			},
			{
				"transformed_query": "unselected query",
				"paper": {
					"id": "https://arxiv.org/abs/2302.00001",
					"title": "Unselected paper",
					"corpusId": 456,
				},
			},
			{"paper": {"paperId": "citation-without-arxiv-id"}},
		]
		retrieve_text.return_value = {"2301.01234": "The full paper text."}
		splitter = Mock()
		splitter.split_text.return_value = ["First semantic chunk.", "Second chunk."]

		result = fetch_and_chunk_papers(
			papers,
			splitter,
			arxiv_ids={"2301.01234"},
		)

		retrieve_text.assert_called_once_with(
			[{"arxiv_id": "2301.01234", "title": "A paper"}],
			test_previous.GrobidConfig(),
			verbose=False,
		)
		splitter.split_text.assert_called_once_with("The full paper text.")
		self.assertEqual(len(result), 1)
		self.assertEqual(result[0]["arxiv_id"], "2301.01234")
		self.assertEqual(result[0]["transformed_queries"], ["first query", "second query"])
		self.assertEqual(result[0]["chunks"], ["First semantic chunk.", "Second chunk."])

	def test_embeds_chunks_and_writes_per_chunk_embeddings(self):
		model = Mock()
		model.embedding_dim = 2
		model.encode_passages.return_value = np.array(
			[[0.1, 0.2], [0.3, 0.4]],
			dtype=np.float32,
		)
		papers = [
			{
				"arxiv_id": "2301.01234",
				"paper": {"title": "A paper"},
				"full_text": "The full paper text.",
				"chunks": ["First chunk.", "Second chunk."],
			}
		]

		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = Path(temp_dir) / "embedded_chunks.jsonl"
			paper_count, chunk_count = embed_and_save(
				model,
				papers,
				output_path,
				batch_size=8,
			)
			record = json.loads(output_path.read_text(encoding="utf-8").strip())

		model.encode_passages.assert_called_once_with(
			["First chunk.", "Second chunk."],
			batch_size=8,
		)
		self.assertEqual((paper_count, chunk_count), (1, 2))
		self.assertEqual(
			[(chunk["chunk_index"], chunk["text"]) for chunk in record["chunks"]],
			[(0, "First chunk."), (1, "Second chunk.")],
		)
		np.testing.assert_allclose(
			[chunk["embedding"] for chunk in record["chunks"]],
			[[0.1, 0.2], [0.3, 0.4]],
		)

	def test_ranks_each_question_only_against_its_search_result_abstracts(self):
		model = Mock()
		model.embedding_dim = 2
		model.encode_passages.return_value = np.array(
			[[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]],
			dtype=np.float32,
		)
		model.encode_queries.return_value = np.array(
			[[1.0, 0.0], [0.0, 1.0]],
			dtype=np.float32,
		)
		papers = [
			{
				"question": "Question A",
				"paper": {
					"id": "https://arxiv.org/abs/2301.01234",
					"title": "First paper",
					"abstract": "First abstract",
				},
			},
			{
				"question": "Question A",
				"paper": {
					"id": "https://arxiv.org/abs/2302.00001",
					"title": "Second paper",
					"abstract": "Second abstract",
				},
			},
			{
				"question": "Question B",
				"paper": {
					"id": "https://arxiv.org/abs/2303.00001",
					"title": "Third paper",
					"abstract": "Third abstract",
				},
			},
		]

		results = rank_papers_by_abstract_similarity(
			model,
			["Question A", "Question B"],
			papers,
			top_k=2,
			batch_size=8,
		)

		model.encode_passages.assert_called_once_with(
			["First abstract", "Second abstract", "Third abstract"],
			batch_size=8,
		)
		model.encode_queries.assert_called_once_with(
			["Question A", "Question B"],
			batch_size=8,
		)
		self.assertEqual(
			[paper["arxiv_id"] for paper in results[0]["results"]],
			["2301.01234", "2302.00001"],
		)
		self.assertEqual(
			[paper["abstract"] for paper in results[0]["results"]],
			["First abstract", "Second abstract"],
		)
		self.assertAlmostEqual(results[0]["results"][0]["cosine_similarity"], 1.0)
		self.assertEqual(
			[paper["arxiv_id"] for paper in results[1]["results"]],
			["2303.00001"],
		)
		self.assertAlmostEqual(
			results[1]["results"][0]["cosine_similarity"],
			0.6 / np.sqrt(0.8**2 + 0.6**2),
		)
		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = Path(temp_dir) / "top_papers.jsonl"
			save_similarity_results(results, output_path)
			saved_result = json.loads(
				output_path.read_text(encoding="utf-8").splitlines()[0]
			)
		self.assertEqual(saved_result, results[0])

	def test_chunks_abstracts_before_ranking(self):
		papers = [
			{
				"paper": {
					"id": "https://arxiv.org/abs/2301.01234v1",
					"title": "A paper",
					"abstract": "Abstract text.",
				}
			},
			{
				"paper": {
					"id": "https://arxiv.org/abs/2301.01234v2",
					"title": "A newer version",
					"abstract": "Duplicate paper abstract.",
				}
			},
		]
		splitter = Mock()
		splitter.split_text.return_value = ["Abstract chunk."]

		result = test_previous.chunk_paper_abstracts(papers, splitter)

		splitter.split_text.assert_called_once_with("Abstract text.")
		self.assertEqual(
			result,
			[
				{
					"arxiv_id": "2301.01234",
					"title": "A paper",
					"abstract_chunks": ["Abstract chunk."],
				}
			],
		)


if __name__ == "__main__":
	unittest.main()
