from contextlib import redirect_stdout
from io import StringIO
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

import src.generate_previous as test_previous
from src.abstract_search import rank_search_result_abstracts


class PreviousLoopTests(unittest.TestCase):
	def test_main_rejects_non_positive_batch_size(self):
		args = Namespace(batch_size=0, top_k=1)

		with patch.object(test_previous, "parse_args", return_value=args):
			with self.assertRaisesRegex(ValueError, "--batch-size"):
				test_previous.main()

	def test_ranks_semantic_scholar_abstracts_against_transformed_query(self):
		model = Mock()
		model.embedding_dim = 2
		model.encode_queries.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
		model.encode_passages.return_value = np.array(
			[[0.0, 1.0], [1.0, 0.0]],
			dtype=np.float32,
		)
		papers = [
			{"paper": {"id": "https://arxiv.org/abs/2301.00001", "title": "Lower"}},
			{"paper": {"id": "https://arxiv.org/abs/2301.00002", "title": "Higher"}},
		]

		result = rank_search_result_abstracts(
			model,
			"formatted query",
			papers,
			["lower score", "higher score"],
			top_k=1,
			batch_size=4,
		)

		model.encode_queries.assert_called_once_with(["formatted query"], batch_size=4)
		model.encode_passages.assert_called_once_with(
			["lower score", "higher score"],
			batch_size=4,
		)
		self.assertEqual(result["results"][0]["arxiv_id"], "2301.00002")
		self.assertEqual(result["results"][0]["cosine_similarity"], 1.0)

	def test_main_processes_each_question_through_retrieval_and_generation(self):
		args = Namespace(
			batch_size=4,
			checkpoint=Path("snap"),
			model_name="query-model",
			temperature=0.35,
			max_new_tokens=48,
			max_model_len=8192,
			max_num_seqs=4,
			arxiv_max_results=3,
			max_input_tokens=None,
			questions=Path("questions.jsonl"),
			papers=Path("papers.jsonl"),
			generation_output=Path("answers.jsonl"),
			ranking_top_k=2,
			generation_top_k=3,
			similarity_output=Path("similarities.jsonl"),
			quantization="none",
			verbose=True,
		)
		model = Mock()
		model.embedding_dim = 2
		model.checkpoint_epoch = 2
		model.encode_queries.side_effect = lambda queries, **kwargs: np.tile(
			[[1.0, 0.0]],
			(len(queries), 1),
		)
		model.encode_passages.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
		model_class = Mock()
		stage_events = []
		model_class.from_checkpoint.side_effect = (
			lambda *args, **kwargs: stage_events.append("embedding_loaded") or model
		)
		model_module = ModuleType("src.model")
		model_module.AcademicEmbeddingModel = model_class
		questions = ["original question one", "original question two"]
		paper = {
			"paper": {
				"id": "https://arxiv.org/abs/2301.00001",
				"title": "A paper",
				"corpusId": 123,
			}
		}

		progress_output = StringIO()
		with (
			patch.object(test_previous, "parse_args", return_value=args),
			patch.object(test_previous, "load_queries_from_jsonl", return_value=questions),
			patch.object(
				test_previous,
				"transform_queries_in_subprocess",
				side_effect=lambda *args, **kwargs: (
					stage_events.append("query_process_complete")
					or ["query one", "query two"]
				),
			) as transform,
			patch.object(
				test_previous,
				"build_and_save_default_arxiv_results",
				return_value=args.papers,
			) as search,
			patch.object(test_previous, "load_papers", return_value=[paper]),
			patch.object(
				test_previous,
				"rank_papers_by_abstract_similarity",
				wraps=test_previous.rank_papers_by_abstract_similarity,
			) as rank,
			patch.object(
				test_previous,
				"get_abstract",
				return_value=["paper abstract"],
			) as get_abstract,
			patch.object(
				test_previous,
				"_retrieve_paper_full_texts",
				return_value={"2301.00001": "full paper"},
			) as get_full_text,
			patch.object(
				test_previous,
				"prepare_generation_chunks",
				side_effect=lambda *args, **kwargs: stage_events.append(
					"document_embedding"
				)
				or [],
			) as prepare_chunks,
			patch.object(
				test_previous,
				"clear_cuda_cache",
				side_effect=lambda: stage_events.append("embedding_unloaded"),
			),
			patch.object(
				test_previous,
				"generate_answers_in_subprocess",
				side_effect=lambda *args, **kwargs: stage_events.append(
					"generation_process_started"
				),
			) as generate,
			patch.object(test_previous, "save_similarity_results") as save_similarities,
			patch.dict(sys.modules, {"src.model": model_module}),
		):
			with redirect_stdout(progress_output):
				test_previous.main()

		self.assertIn("Question 1/2: transforming query.", progress_output.getvalue())
		self.assertIn("Question 2/2: generating answer.", progress_output.getvalue())
		self.assertIn("Pipeline completed.", progress_output.getvalue())
		self.assertEqual(search.call_count, 2)
		transform.assert_called_once_with(
			questions,
			model_name="query-model",
			max_new_tokens=48,
			temperature=0.35,
			max_model_len=8192,
			max_num_seqs=4,
			gpu_memory_utilization=None,
		)
		self.assertEqual(
			[call.kwargs["transformed_query"] for call in search.call_args_list],
			["query one", "query two"],
		)
		self.assertTrue(
			all(call.kwargs["include_citations"] is False for call in search.call_args_list)
		)
		self.assertEqual(rank.call_args.args[3], args.ranking_top_k)
		get_abstract.assert_called_once_with(
			["2301.00001"],
			verbose=True,
			batch_size=300,
			max_retries=30,
		)
		get_full_text.assert_called_once_with(
			[
				{
					"rank": 1,
					"arxiv_id": "2301.00001",
					"title": "A paper",
					"abstract": "paper abstract",
					"cosine_similarity": 1.0,
				}
			],
			test_previous.GrobidConfig(),
			verbose=True,
		)
		self.assertEqual(prepare_chunks.call_count, 2)
		self.assertTrue(
			all(call.args[:2] == (question, [{"text": "full paper", "source": "A paper"}])
				for call, question in zip(prepare_chunks.call_args_list, questions, strict=True))
		)
		generate.assert_called_once()
		self.assertEqual(
			[job["question"] for job in generate.call_args.args[0]],
			questions,
		)
		self.assertEqual(
			stage_events,
			[
				"query_process_complete",
				"embedding_loaded",
				"document_embedding",
				"document_embedding",
				"embedding_unloaded",
				"generation_process_started",
			],
		)
		model_class.from_checkpoint.assert_called_once_with(
			args.checkpoint,
			device="cuda",
			quantization="none",
			batch_size=args.batch_size,
		)
		self.assertEqual(save_similarities.call_args.args[0][1]["question"], questions[1])
