import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from src.generate_full_text.generate_full_text_online import (
	add_corpus_ids_and_references,
	compare_question_summary_similarities,
	embed_project_questions,
	embed_search_result_summaries,
	retrieve_arxiv_results,
	retrieve_top_k_full_texts,
)


class FullTextSearchTests(unittest.TestCase):
	def test_retrieval_rejects_multiple_queries(self) -> None:
		with (
			patch(
				"src.generate_full_text.generate_full_text_online.load_queries_from_jsonl",
				return_value=["first query", "second query"],
			),
			patch("src.generate_full_text.generate_full_text_online.transform_queries_with_llm") as transform,
		):
			with self.assertRaisesRegex(ValueError, "Exactly one query"):
				retrieve_arxiv_results()

		transform.assert_not_called()

	def test_reads_project_questions_and_saves_search_results(self) -> None:
		project_root = Path(__file__).resolve().parents[1]
		questions_path = project_root / "data" / "questions.jsonl"
		output_path = project_root / "data" / "papers.jsonl"
		with (
			patch("src.generate_full_text.generate_full_text_online.load_queries_from_jsonl", return_value=["a research question"]) as load,
			patch(
				"src.generate_full_text.generate_full_text_online.transform_queries_with_llm",
				return_value="formatted research query",
			) as transform,
			patch(
				"src.generate_full_text.generate_full_text_online.build_and_save_default_arxiv_results",
				return_value=output_path,
			) as search,
		):
			result = retrieve_arxiv_results()

		load.assert_called_once_with(questions_path)
		transform.assert_called_once_with("a research question")
		search.assert_called_once_with(
			transformed_query="formatted research query",
			output_dir=project_root / "data",
			filename="papers.jsonl",
			original_query="a research question",
			include_corpus_ids=True,
			include_citations=True,
		)
		self.assertEqual(result, output_path)

	def test_adds_corpus_ids_and_reference_corpus_ids_from_s2ag(self) -> None:
		records = [
			{
				"question": "Question one",
				"paper": {
					"id": "https://arxiv.org/abs/2301.01234v2",
					"title": "Paper one",
				},
			},
			{
				"question": "Question two",
				"paper": {
					"id": "https://arxiv.org/abs/2302.00001",
					"title": "Paper two",
				},
			},
			{"paper": {"paperId": "non-arxiv-citation"}},
		]

		with tempfile.TemporaryDirectory() as temp_dir:
			results_path = Path(temp_dir) / "papers.jsonl"
			results_path.write_text(
				"".join(json.dumps(record) + "\n" for record in records),
				encoding="utf-8",
			)
			with (
				patch(
					"src.generate_full_text.generate_full_text_online.get_corpus_id_from_arxiv",
					return_value=[101, 202],
				) as resolve_ids,
				patch(
					"src.generate_full_text.generate_full_text_online.get_reference_corpus_ids",
					side_effect=[
						[[11, 12], [21]],
					],
				) as get_reference_ids,
				patch(
					"src.generate_full_text.generate_full_text_online.get_abstract",
					return_value=[
						"S2AG abstract one",
						"S2AG abstract two",
						"Reference abstract eleven",
						"Reference abstract twelve",
						"Reference abstract twenty-one",
					],
				) as get_abstract,
			):
				output_path = add_corpus_ids_and_references(
					results_path,
					api_key="test-key",
				)

			enriched = [
				json.loads(line)
				for line in output_path.read_text(encoding="utf-8").splitlines()
			]

		self.assertEqual(output_path, Path(temp_dir) / "papers_with_references.jsonl")
		resolve_ids.assert_called_once_with(
			["2301.01234", "2302.00001"],
			api_key="test-key",
		)
		get_reference_ids.assert_called_once_with([101, 202], api_key="test-key")
		get_abstract.assert_called_once_with(
			[101, 202, 11, 12, 21],
			api_key="test-key",
		)
		self.assertEqual(enriched[0]["paper"]["corpusId"], 101)
		self.assertEqual(enriched[0]["paper"]["reference_question"], "Question one")
		self.assertEqual(enriched[0]["paper"]["reference_corpus_ids"], [11, 12])
		self.assertEqual(enriched[0]["paper"]["s2ag_abstract"], "S2AG abstract one")
		self.assertEqual(
			enriched[0]["paper"]["reference_abstracts"],
			[
				{"corpusId": 11, "abstract": "Reference abstract eleven"},
				{"corpusId": 12, "abstract": "Reference abstract twelve"},
			],
		)
		self.assertEqual(enriched[1]["paper"]["corpusId"], 202)
		self.assertEqual(enriched[1]["paper"]["reference_question"], "Question two")
		self.assertEqual(enriched[1]["paper"]["reference_corpus_ids"], [21])
		self.assertEqual(enriched[1]["paper"]["s2ag_abstract"], "S2AG abstract two")
		self.assertEqual(
			enriched[1]["paper"]["reference_abstracts"],
			[{"corpusId": 21, "abstract": "Reference abstract twenty-one"}],
		)
		self.assertEqual(enriched[2], records[2])

	def test_embeds_results_with_existing_batch_embedding_helper(self) -> None:
		project_root = Path(__file__).resolve().parents[1]
		results_path = Path("papers.jsonl")
		output_path = project_root / "data" / "embedded_abstract.jsonl"
		papers = [{"paper": {"abstract": "A paper summary"}}]
		helper_module = types.ModuleType("src.test_model")
		helper_module.load_papers = Mock(return_value=papers)
		helper_module.embed_and_save = Mock(return_value=1)
		model = object()

		with patch.dict(sys.modules, {"src.test_model": helper_module}):
			path, count = embed_search_result_summaries(
				results_path,
				model,
				batch_size=8,
			)

		helper_module.load_papers.assert_called_once_with(results_path)
		helper_module.embed_and_save.assert_called_once_with(
			embedding_model=model,
			papers=papers,
			output_path=output_path,
			batch_size=8,
		)
		self.assertEqual(path, output_path)
		self.assertEqual(count, 1)

	def test_embeds_questions_and_saves_cosine_similarity_to_each_summary(self) -> None:
		summary_records = [
			{
				"question": "Question one",
				"paper": {"abstract": "A paper summary"},
				"embedded_abstract": [1.0, 0.0],
			},
			{
				"question": "Question two",
				"paper": {"abstract": "Another paper summary"},
				"embedded_abstract": [0.0, 1.0],
			}
		]
		helper_module = types.ModuleType("src.test_model")
		helper_module.load_papers = Mock(return_value=summary_records)
		model = Mock()
		model.embedding_dim = 2
		model.encode_queries.return_value = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

		with tempfile.TemporaryDirectory() as temp_dir:
			summaries_path = Path(temp_dir) / "embedded_abstract.jsonl"
			questions_path = Path(temp_dir) / "questions.jsonl"
			with (
				patch.dict(sys.modules, {"src.test_model": helper_module}),
				patch(
					"src.generate_full_text.generate_full_text_online.load_queries_from_jsonl",
					return_value=["Question one", "Question two"],
				) as load_questions,
			):
				questions, question_embeddings = embed_project_questions(
					questions_path,
					model,
					batch_size=8,
				)
				output_path, count = compare_question_summary_similarities(
					summaries_path,
					questions,
					question_embeddings,
					model,
				)

			records = [
				json.loads(line)
				for line in output_path.read_text(encoding="utf-8").splitlines()
			]

		helper_module.load_papers.assert_called_once_with(summaries_path)
		load_questions.assert_called_once_with(questions_path)
		model.encode_queries.assert_called_once_with(
			["Question one", "Question two"],
			batch_size=8,
		)
		self.assertEqual(output_path, Path(temp_dir) / "question_summary_similarity.jsonl")
		self.assertEqual(count, 2)
		self.assertEqual(records[0]["question_embedding"], [1.0, 0.0])
		self.assertEqual(
			[summary["summary"] for summary in records[0]["summary_similarities"]],
			["A paper summary"],
		)
		self.assertAlmostEqual(records[0]["summary_similarities"][0]["cosine_similarity"], 1.0)
		self.assertEqual(
			[summary["summary"] for summary in records[1]["summary_similarities"]],
			["Another paper summary"],
		)
		self.assertAlmostEqual(records[1]["summary_similarities"][0]["cosine_similarity"], 1.0)

	def test_retrieves_full_texts_for_top_k_similar_abstracts(self) -> None:
		papers = [
			{
				"paper": {"id": "https://arxiv.org/abs/2301.01234", "title": "Best match"},
				"embedded_abstract": [1.0, 0.0],
			},
			{
				"paper": {"corpusId": 222, "title": "Second match"},
				"embedded_abstract": [0.8, 0.6],
			},
			{
				"paper": {"corpusId": 333, "title": "Lower match"},
				"embedded_abstract": [0.0, 1.0],
			},
		]
		helper_module = types.ModuleType("src.test_model")
		helper_module.load_papers = Mock(return_value=papers)
		model = Mock()
		model.embedding_dim = 2
		model.encode_queries.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
		model.encode_passages.return_value = np.array(
			[[0.1, 0.2], [0.3, 0.4]],
			dtype=np.float32,
		)

		with tempfile.TemporaryDirectory() as temp_dir:
			embedded_path = Path(temp_dir) / "embedded_abstract.jsonl"
			output_path = Path(temp_dir) / "top_papers.jsonl"
			with (
				patch.dict(sys.modules, {"src.test_model": helper_module}),
				patch(
					"src.generate_full_text.generate_full_text_online.get_corpus_id_from_arxiv",
					return_value=111,
				) as get_corpus_id,
				patch(
					"src.generate_full_text.generate_full_text_online.get_paper_full_text",
					side_effect=lambda corpus_id, api_key=None: f"text-{corpus_id}",
				) as get_full_text,
			):
				result_path, count = retrieve_top_k_full_texts(
					embedded_path,
					"research query",
					model,
					top_k=2,
					output_path=output_path,
					api_key="test-key",
				)

			records = [
				json.loads(line)
				for line in output_path.read_text(encoding="utf-8").splitlines()
			]

		self.assertEqual(result_path, output_path)
		self.assertEqual(count, 2)
		self.assertEqual([record["paper"]["title"] for record in records], ["Best match", "Second match"])
		self.assertEqual([record["rank"] for record in records], [1, 2])
		self.assertAlmostEqual(records[0]["cosine_similarity"], 1.0)
		self.assertAlmostEqual(records[1]["cosine_similarity"], 0.8)
		self.assertEqual([record["full_text"] for record in records], ["text-111", "text-222"])
		self.assertEqual(
			[[chunk["text"] for chunk in record["chunks"]] for record in records],
			[["text-111"], ["text-222"]],
		)
		self.assertEqual(
			[[chunk["chunk_index"] for chunk in record["chunks"]] for record in records],
			[[0], [0]],
		)
		np.testing.assert_allclose(
			[record["chunks"][0]["embedding"] for record in records],
			[[0.1, 0.2], [0.3, 0.4]],
		)
		get_corpus_id.assert_called_once_with("2301.01234", api_key="test-key")
		self.assertEqual(get_full_text.call_count, 2)
		get_full_text.assert_any_call(111, api_key="test-key")
		get_full_text.assert_any_call(222, api_key="test-key")
		model.encode_passages.assert_called_once_with(
			["text-111", "text-222"],
			batch_size=32,
		)

	def test_semantically_splits_full_text_and_embeds_each_chunk(self) -> None:
		papers = [
			{
				"paper": {"corpusId": 111, "title": "Semantic split"},
				"embedded_abstract": [1.0, 0.0],
			}
		]
		helper_module = types.ModuleType("src.test_model")
		helper_module.load_papers = Mock(return_value=papers)
		model = Mock()
		model.embedding_dim = 2
		model.encode_queries.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
		sentences = [f"Sentence {i}." for i in range(1, 10)]
		model.encode_passages.side_effect = [
			np.array([[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 3 + [[-1.0, 0.0]] * 3),
			np.array([[0.1, 0.2]] * 3),
		]

		with tempfile.TemporaryDirectory() as temp_dir:
			embedded_path = Path(temp_dir) / "embedded_abstract.jsonl"
			full_text = " ".join(sentences)
			with (
				patch.dict(sys.modules, {"src.test_model": helper_module}),
				patch(
					"src.generate_full_text.generate_full_text_online.get_paper_full_text",
					return_value=full_text,
				),
			):
				output_path, count = retrieve_top_k_full_texts(
					embedded_path,
					"research query",
					model,
				)

			record = json.loads(output_path.read_text(encoding="utf-8").strip())

		self.assertEqual(count, 1)
		self.assertEqual(
			[chunk["text"] for chunk in record["chunks"]],
			[" ".join(sentences[:3]), " ".join(sentences[3:6]), " ".join(sentences[6:])],
		)
		self.assertEqual([chunk["chunk_index"] for chunk in record["chunks"]], [0, 1, 2])
		np.testing.assert_allclose(
			[chunk["embedding"] for chunk in record["chunks"]],
			[[0.1, 0.2]] * 3,
		)
		self.assertEqual(model.encode_passages.call_count, 2)
		model.encode_passages.assert_any_call(sentences, batch_size=32)
		model.encode_passages.assert_any_call(
			[" ".join(sentences[:3]), " ".join(sentences[3:6]), " ".join(sentences[6:])],
			batch_size=32,
		)


if __name__ == "__main__":
	unittest.main()
