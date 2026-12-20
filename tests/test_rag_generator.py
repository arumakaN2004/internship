import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np

from src import RAG_generator_API as generate_module
from src.RAG_generator_API import (
	RAGConfig,
	RAGGenerator,
	RAGResponse,
	_create_session_with_backoff,
	chunk_documents,
	generate_response,
	load_embedded_jsonl_chunks,
	load_completed_questions,
	load_jsonl_chunks,
	load_jsonl_documents,
	get_pending_question_indices,
	prepare_generation_output,
	retrieve_top_k_chunks,
	save_response,
)


class RAGGeneratorTests(unittest.TestCase):
	def test_pending_question_indices_preserve_original_positions(self):
		self.assertEqual(
			get_pending_question_indices(
				["first", "second", "third", "fourth"],
				0,
				{"first", "third"},
			),
			[1, 3],
		)

	def test_augments_original_prompt_with_text_and_labeled_chunks(self):
		prompt = RAGGenerator.build_augmented_prompt(
			"Explain the finding.",
			[
				"The first finding.",
				{"node_id": "paper-2-node-1", "text": "The second finding."},
				{"doc_id": "empty", "text": "   "},
			],
		)

		self.assertIn("## Response Rules", RAGGenerator._SYSTEM_PROMPT)
		self.assertIn("## Context", prompt)
		self.assertIn("## Question\nExplain the finding.", prompt)
		self.assertIn("[Chunk 1]\nThe first finding.", prompt)
		self.assertIn("[paper-2-node-1]\nThe second finding.", prompt)
		self.assertNotIn("empty", prompt)

	def test_rejects_empty_prompt_and_invalid_chunk(self):
		with self.assertRaisesRegex(ValueError, "original_prompt"):
			RAGGenerator.build_augmented_prompt("  ", [])
		with self.assertRaisesRegex(ValueError, "text"):
			RAGGenerator.build_augmented_prompt("Question", [{"source": "paper"}])

	def test_includes_source_type_in_prompt_context(self):
		prompt = RAGGenerator.build_augmented_prompt(
			"Explain the finding.",
			[
				{
					"source": "arXiv paper",
					"source_type": "arxiv_api_search_result",
					"text": "The search result evidence.",
				},
				{
					"source": "Cited paper",
					"source_type": "citation_reference",
					"text": "The cited evidence.",
				},
			],
		)

		self.assertIn(
			"[source_type=arxiv_api_search_result; source=arXiv paper]",
			prompt,
		)
		self.assertIn(
			"[source_type=citation_reference; source=Cited paper]",
			prompt,
		)

	def test_sends_augmented_prompt_to_chat_completions_api(self):
		response = Mock()
		response.json.return_value = {
			"choices": [{"message": {"content": "The finding is supported."}}]
		}
		session = Mock()
		session.post.return_value = response
		with patch(
			"src.RAG_generator_API._create_session_with_backoff",
			return_value=session,
		) as create_session:
			generator = RAGGenerator(RAGConfig(api_key="test-key", max_retries=3))
			result = generator.generate("Summarize.", ["Useful evidence."])

		create_session.assert_called_once_with(
			max_retries=3,
			backoff_base=2.0,
			backoff_max=60.0,
		)
		session.post.assert_called_once()
		request_args = session.post.call_args
		self.assertEqual(
			request_args.args[0],
			"https://api.openai.com/v1/chat/completions",
		)
		self.assertEqual(
			request_args.kwargs["headers"]["Authorization"],
			"Bearer test-key",
		)
		self.assertEqual(request_args.kwargs["timeout"], 120.0)
		payload = request_args.kwargs["json"]
		self.assertEqual(payload["messages"][1]["content"], result.augmented_prompt)
		self.assertIn("Useful evidence.", result.augmented_prompt)
		self.assertEqual(result.answer, "The finding is supported.")
		self.assertEqual(result.chunks, ("[Chunk 1]\nUseful evidence.",))

	def test_creates_session_with_configured_retry_backoff(self):
		session = _create_session_with_backoff(
			max_retries=4,
			backoff_base=1.5,
			backoff_max=12,
		)
		try:
			retry = session.get_adapter("https://api.openai.com").max_retries
			self.assertEqual(retry.total, 3)
			self.assertEqual(retry.backoff_factor, 1.5)
			self.assertEqual(retry.backoff_max, 12)
			self.assertEqual(retry.retry_after_max, 12)
			self.assertEqual(retry.status_forcelist, (429, 500, 502, 503, 504))
			self.assertIsNone(retry.allowed_methods)
			self.assertFalse(retry.raise_on_status)
		finally:
			session.close()

	def test_rejects_invalid_retry_backoff_settings(self):
		with self.assertRaisesRegex(ValueError, "max_retries"):
			_create_session_with_backoff(max_retries=0)
		with self.assertRaisesRegex(ValueError, "Backoff delays"):
			_create_session_with_backoff(backoff_base=-1)

	def test_loads_text_from_existing_jsonl_chunk_records(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			path = Path(temp_dir) / "chunks.jsonl"
			path.write_text(
				'{"node_id":"node-1","text":"First chunk"}\n'
				'{"doc_id":"doc-2","text":"Second chunk"}\n',
				encoding="utf-8",
			)

			chunks = load_jsonl_chunks(path)

		self.assertEqual([chunk["text"] for chunk in chunks], ["First chunk", "Second chunk"])

	def test_chunks_documents_and_preserves_source_labels(self):
		embeddings_by_sentence = {
			"A.": [1.0, 0.0],
			"B.": [1.0, 0.0],
			"C.": [0.0, 1.0],
			"D.": [0.0, 1.0],
			"E.": [1.0, 0.0],
			"F.": [1.0, 0.0],
		}
		embedding_model = type("FakeEmbeddingModel", (), {})()
		embedding_model.embedding_dim = 2
		embedding_model.encode_passages = Mock(
			side_effect=lambda sentences, *, batch_size=None: np.array(
				[embeddings_by_sentence[sentence] for sentence in sentences],
				dtype=np.float32,
			)
		)
		chunks = chunk_documents(
			[
				{"title": "Paper A", "full_text": "A. B. C. D."},
				{
					"source": "Paper B",
					"source_type": "citation_reference",
					"text": "E. F.",
				},
			],
			embedding_model,
			batch_size=4,
			min_sentences_per_chunk=1,
			max_sentences_per_chunk=3,
			similarity_threshold=0.5,
		)

		self.assertEqual(
			[(chunk["source"], chunk["text"]) for chunk in chunks],
			[
				("Paper A", "A. B."),
				("Paper A", "C. D."),
				("Paper B", "E. F."),
			],
		)
		self.assertEqual(chunks[2]["source_type"], "citation_reference")
		embedding_model.encode_passages.assert_any_call(
			["A.", "B.", "C.", "D."],
			batch_size=4,
		)

	def test_loads_document_jsonl_with_text_or_full_text(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			path = Path(temp_dir) / "documents.jsonl"
			path.write_text(
				'{"source":"doc-1","text":"First document"}\n'
				'{"arxiv_id":"2301.01234","full_text":"Second document"}\n',
				encoding="utf-8",
			)

			documents = load_jsonl_documents(path)

		self.assertEqual(
			[document.get("text") or document["full_text"] for document in documents],
			["First document", "Second document"],
		)

	def test_loads_embedded_full_text_chunks_with_paper_source(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			path = Path(temp_dir) / "embedded_chunks.jsonl"
			path.write_text(
				json.dumps(
					{
						"arxiv_id": "2301.01234",
						"paper": {"title": "A paper"},
						"chunks": [
							{"chunk_index": 3, "text": "Relevant evidence.", "embedding": [1, 0]}
						],
					}
				)
				+ "\n",
				encoding="utf-8",
			)

			chunks = load_embedded_jsonl_chunks(path)

		self.assertEqual(
			chunks,
			[
				{
					"text": "Relevant evidence.",
					"embedding": [1, 0],
					"source": "A paper",
					"chunk_index": 3,
					"arxiv_id": "2301.01234",
				}
			],
		)

	def test_retrieves_top_chunks_by_query_cosine_similarity(self):
		class FakeEmbeddingModel:
			embedding_dim = 2

			@staticmethod
			def encode_queries(queries, *, batch_size=None):
				return np.array([[1.0, 0.0]], dtype=np.float32)

		chunks = [
			{"text": "Less relevant", "embedding": [0.6, 0.8], "source": "paper-a"},
			{"text": "Most relevant", "embedding": [1.0, 0.0], "source": "paper-b"},
			{"text": "Also relevant", "embedding": [0.9, 0.1], "source": "paper-c"},
		]

		results = retrieve_top_k_chunks(
			"A research question",
			chunks,
			FakeEmbeddingModel(),
			top_k=2,
			batch_size=4,
		)

		self.assertEqual([chunk["text"] for chunk in results], ["Most relevant", "Also relevant"])
		self.assertAlmostEqual(results[0]["cosine_similarity"], 1.0)
		self.assertAlmostEqual(results[1]["cosine_similarity"], 0.9 / np.sqrt(0.82))
		self.assertNotIn("embedding", results[0])

	def test_retrieves_top_chunks_with_precomputed_query_embedding(self):
		chunks = [
			{"text": "Less relevant", "embedding": [0.6, 0.8]},
			{"text": "Most relevant", "embedding": [1.0, 0.0]},
		]

		results = retrieve_top_k_chunks(
			np.array([1.0, 0.0]),
			chunks,
			top_k=1,
		)

		self.assertEqual([chunk["text"] for chunk in results], ["Most relevant"])

	def test_rejects_embedded_chunks_with_wrong_dimensions(self):
		class FakeEmbeddingModel:
			embedding_dim = 2

		with self.assertRaisesRegex(ValueError, "dimension"):
			retrieve_top_k_chunks(
				"Question",
				[{"text": "Evidence", "embedding": [1.0]}],
				FakeEmbeddingModel(),
			)

	def test_rejects_precomputed_query_embedding_with_wrong_dimensions(self):
		with self.assertRaisesRegex(ValueError, "chunk embedding dimension"):
			retrieve_top_k_chunks(
				[1.0],
				[{"text": "Evidence", "embedding": [1.0, 0.0]}],
			)

	def test_appends_question_answer_and_retrieved_contexts_to_jsonl_file(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = Path(temp_dir) / "generate_result" / "answers.jsonl"
			save_response(
				"First question",
				RAGResponse("First answer", "", ("First retrieved context.",)),
				output_path,
			)
			save_response(
				"Second question",
				RAGResponse("Second answer", "", ("Second retrieved context.",)),
				output_path,
			)
			records = [
				json.loads(line)
				for line in output_path.read_text(encoding="utf-8").splitlines()
			]

		self.assertEqual(
			records,
			[
				{
					"question": "First question",
					"answer": "First answer",
					"retrieved_contexts": ["First retrieved context."],
				},
				{
					"question": "Second question",
					"answer": "Second answer",
					"retrieved_contexts": ["Second retrieved context."],
				},
			],
		)

	def test_prepare_generation_output_truncates_only_when_requested(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = Path(temp_dir) / "answers.jsonl"
			output_path.write_text("previous result\n", encoding="utf-8")

			prepare_generation_output(output_path, overwrite=False)
			self.assertEqual(output_path.read_text(encoding="utf-8"), "previous result\n")

			prepare_generation_output(output_path, overwrite=True)
			self.assertEqual(output_path.read_text(encoding="utf-8"), "")

	def test_prepare_generation_output_protects_input_paths(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = Path(temp_dir) / "questions.jsonl"
			output_path.write_text("input data\n", encoding="utf-8")

			with self.assertRaisesRegex(ValueError, "must not overwrite an input file"):
				prepare_generation_output(
					output_path,
					overwrite=True,
					input_paths=(output_path,),
				)

			self.assertEqual(output_path.read_text(encoding="utf-8"), "input data\n")

	def test_load_completed_questions_reads_saved_answers(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = Path(temp_dir) / "answers.jsonl"
			output_path.write_text(
				'{"question":"Question one","answer":"Answer one"}\n'
				'{"question":"Question two","answer":"Answer two"}\n',
				encoding="utf-8",
			)

			completed = load_completed_questions(output_path)

		self.assertEqual(completed, {"Question one", "Question two"})

	def test_load_completed_questions_rejects_malformed_output(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = Path(temp_dir) / "answers.jsonl"
			output_path.write_text("not json\n", encoding="utf-8")

			with self.assertRaisesRegex(ValueError, "Invalid JSON at line 1"):
				load_completed_questions(output_path)

	def test_load_completed_questions_protects_input_paths(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = Path(temp_dir) / "questions.jsonl"
			output_path.write_text("{}", encoding="utf-8")

			with self.assertRaisesRegex(ValueError, "must not overwrite an input file"):
				load_completed_questions(output_path, input_paths=(output_path,))

	def test_generate_response_retrieves_generates_and_saves(self):
		documents = [{"text": "Full document", "source": "paper-a"}]

		class FakeEmbeddingModel:
			embedding_dim = 2

			@staticmethod
			def encode_passages(passages, *, batch_size=None):
				return np.array([[1.0, 0.0]], dtype=np.float32)

		embedding_model = FakeEmbeddingModel()
		selected_chunks = [{"text": "Relevant evidence.", "source": "paper-a"}]
		expected_response = RAGResponse("Generated answer.", "Augmented prompt", ())

		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = Path(temp_dir) / "answers.jsonl"
			with (
				patch("src.RAG_generator_API.retrieve_top_k_chunks", return_value=selected_chunks) as retrieve,
				patch("src.RAG_generator_API.RAGGenerator") as generator_factory,
			):
				generator_factory.return_value.generate.return_value = expected_response
				response = generate_response(
					"Question",
					documents,
					embedding_model,
					config=RAGConfig(api_key="test-key"),
					top_k=2,
					batch_size=4,
					output_path=output_path,
				)

			records = [
				json.loads(line)
				for line in output_path.read_text(encoding="utf-8").splitlines()
			]

		retrieve.assert_called_once_with(
			"Question",
			[
				{
					"text": "Full document",
					"source": "paper-a",
					"chunk_index": 0,
					"embedding": [1.0, 0.0],
				}
			],
			embedding_model,
			top_k=2,
			batch_size=4,
		)
		generator_factory.return_value.generate.assert_called_once_with(
			"Question",
			selected_chunks,
		)
		self.assertIs(response, expected_response)
		self.assertEqual(
			records,
			[
				{
					"question": "Question",
					"answer": "Generated answer.",
					"retrieved_contexts": [],
				}
			],
		)

	def test_generate_response_embeds_one_query_and_document_chunks(self):
		embedding_model = type("FakeEmbeddingModel", (), {})()
		embedding_model.embedding_dim = 2
		embedding_model.encode_passages = Mock(
			return_value=np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
		)
		embedding_model.encode_queries = Mock(
			return_value=np.array([[1.0, 0.0]], dtype=np.float32)
		)
		expected_response = RAGResponse("Generated answer.", "Augmented prompt", ())
		with patch("src.RAG_generator_API.RAGGenerator") as generator_factory:
			generator_factory.return_value.generate.return_value = expected_response
			response = generate_response(
				"Question text",
				["first document", "second document"],
				embedding_model,
				top_k=1,
			)

		embedding_model.encode_passages.assert_called_once_with(
			["first document", "second document"],
			batch_size=32,
		)
		embedding_model.encode_queries.assert_called_once_with(
			["Question text"],
			batch_size=32,
		)
		generator_factory.return_value.generate.assert_called_once_with(
			"Question text",
			[
				{
					"text": "second document",
					"source": "Document 2",
					"chunk_index": 0,
					"cosine_similarity": 1.0,
				}
			],
		)
		self.assertEqual(response, expected_response)

	def test_main_generates_answer_from_documents(self):
		response = RAGResponse("Generated answer.", "Augmented prompt", ())
		embedding_model = object()

		class FakeAcademicEmbeddingModel:
			@staticmethod
			def from_checkpoint(checkpoint, *, quantization, batch_size):
				return embedding_model

		model_module = ModuleType("src.model")
		model_module.AcademicEmbeddingModel = FakeAcademicEmbeddingModel
		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = Path(temp_dir) / "generate_result" / "answers.jsonl"
			args = Namespace(
				prompt="Question",
				prompt_file=None,
				documents=Path("documents.jsonl"),
				checkpoint=Path("snap"),
				top_k=2,
				batch_size=4,
				min_sentences_per_chunk=2,
				max_sentences_per_chunk=6,
				similarity_threshold=0.3,
				quantization="none",
				model_name="test-model",
				base_url="https://example.test/v1",
				api_key="test-key",
				temperature=0.2,
				max_new_tokens=128,
				request_timeout=10,
				max_retries=3,
				backoff_base=2.0,
				backoff_max=60.0,
				output=output_path,
			)
			with (
				patch.object(generate_module, "parse_args", return_value=args),
				patch.object(generate_module, "load_jsonl_documents", return_value=[]) as load_documents,
				patch.object(generate_module, "generate_response", return_value=response) as generate,
				patch.dict(sys.modules, {"src.model": model_module}),
				patch("builtins.print"),
			):
				generate_module.main()

		load_documents.assert_called_once_with(args.documents)
		generate.assert_called_once_with(
			"Question",
			[],
			embedding_model,
			config=RAGConfig(
				model_name="test-model",
				base_url="https://example.test/v1",
				api_key="test-key",
				temperature=0.2,
				max_new_tokens=128,
				request_timeout=10,
				max_retries=3,
				backoff_base=2.0,
				backoff_max=60.0,
			),
			top_k=2,
			batch_size=4,
			min_sentences_per_chunk=2,
			max_sentences_per_chunk=6,
			similarity_threshold=0.3,
			output_path=output_path,
		)


if __name__ == "__main__":
	unittest.main()
