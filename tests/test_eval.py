import asyncio
import json
import os
import signal
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from src.eval import (
	_LLMTokenUsage,
	_create_ragas_embeddings,
	_create_ragas_llm,
	_evaluate_embedding_phase,
	_evaluate_llm_phase,
	_input_files,
	_local_processor_description,
	_managed_local_vllm_server,
	_release_local_embedding_model,
	_record_context_source_counts,
	_run,
	_server_address,
	_tokenizer_encoding,
	_track_llm_token_usage,
	_response_text,
	_print_incomplete_llm_output,
	_dynamic_llm_max_output_tokens,
	parse_args,
)


class RagasClientTests(unittest.TestCase):
	def test_context_source_counts_recognize_tagged_text_and_objects(self):
		counts = _record_context_source_counts(
			{
				"retrieved_contexts": [
					"[source_type=arxiv_api_search_result; source=Paper A]\nText",
					"[source_type=citation_reference; source=Paper B]\nText",
					{"text": "Untyped context", "source": "Paper C"},
				]
			},
			"answers.jsonl:1",
		)

		self.assertEqual(
			counts,
			{"arxiv_api": 1, "citation_reference": 1, "unclassified": 1},
		)

	def test_llm_input_estimate_uses_the_model_tokenizer(self):
		_tokenizer_encoding.cache_clear()
		self.addCleanup(_tokenizer_encoding.cache_clear)
		usage = _LLMTokenUsage()
		encoding = SimpleNamespace(encode=lambda text: text.split())

		with patch("tiktoken.encoding_for_model", return_value=encoding) as tokenizer:
			token_count = usage.estimate_input(
				{
					"model": "openai/gpt-4o-mini",
					"messages": [{"role": "user", "content": "Count these words"}],
				}
			)

		tokenizer.assert_called_once_with("gpt-4o-mini")
		self.assertEqual(token_count, 10)

	def test_openrouter_llm_uses_openrouter_endpoint_and_attribution_headers(self):
		with (
			patch("openai.AsyncOpenAI") as client_factory,
			patch("ragas.llms.llm_factory") as llm_factory,
			patch.dict(
				os.environ,
				{
					"OPENROUTER_HTTP_REFERER": "https://example.test",
					"OPENROUTER_APP_TITLE": "myRAG",
				},
			),
		):
			_create_ragas_llm(
				api_key="openrouter-key",
				base_url=None,
				llm_model="openai/gpt-4o-mini",
				max_retries=5,
			)

		client_factory.assert_called_once_with(
			api_key="openrouter-key",
			base_url="https://openrouter.ai/api/v1",
			max_retries=5,
			default_headers={
				"HTTP-Referer": "https://example.test",
				"X-Title": "myRAG",
			},
		)
		llm_factory.assert_called_once_with(
			"openai/gpt-4o-mini",
			client=client_factory.return_value,
		)

	def test_openrouter_embedding_factory_uses_openrouter_endpoint(self):
		with (
			patch("openai.AsyncOpenAI") as client_factory,
			patch("ragas.embeddings.base.embedding_factory") as embedding_factory,
			patch.dict(os.environ, {}, clear=True),
		):
			_create_ragas_embeddings(
				api_key="openrouter-key",
				base_url=None,
				embedding_model="openai/text-embedding-3-small",
				max_retries=4,
			)

		client_factory.assert_called_once_with(
			api_key="openrouter-key",
			base_url="https://openrouter.ai/api/v1",
			max_retries=4,
		)
		embedding_factory.assert_called_once_with(
			"openai",
			model="openai/text-embedding-3-small",
			client=client_factory.return_value,
		)

	def test_local_llm_factory_uses_the_managed_server_url(self):
		with (
			patch("openai.AsyncOpenAI") as client_factory,
			patch("ragas.llms.llm_factory") as llm_factory,
		):
			_create_ragas_llm(
				api_key=None,
				base_url="http://127.0.0.1:8001/v1",
				llm_model="local-model",
				provider="local",
			)

		client_factory.assert_called_once_with(
			api_key="EMPTY",
			base_url="http://127.0.0.1:8001/v1",
			max_retries=2,
		)
		llm_factory.assert_called_once_with(
			"local-model",
			client=client_factory.return_value,
		)

	def test_llm_client_uses_a_larger_default_output_token_limit(self):
		original_create = AsyncMock(return_value=object())
		completions = SimpleNamespace(create=original_create)
		client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
		with (
			patch("openai.AsyncOpenAI", return_value=client),
			patch("ragas.llms.llm_factory"),
		):
			_create_ragas_llm(
				api_key=None,
				base_url="http://127.0.0.1:8001/v1",
				llm_model="local-model",
				provider="local",
			)

		async def call_completion():
			await client.chat.completions.create(model="local-model")
			await client.chat.completions.create(
				model="local-model",
				max_tokens=128,
			)

		asyncio.run(call_completion())
		self.assertEqual(
			[
				call.kwargs["max_tokens"]
				for call in original_create.await_args_list
			],
			[4096, 128],
		)

	def test_dynamic_output_limit_uses_estimated_input_tokens(self):
		encoding = SimpleNamespace(encode=lambda text: text.split())
		request = {
			"model": "openai/gpt-4o-mini",
			"messages": [{"role": "user", "content": "one two three"}],
		}

		with patch("tiktoken.encoding_for_model", return_value=encoding):
			output_limit = _dynamic_llm_max_output_tokens(request, max_model_len=4096)

		self.assertEqual(output_limit, 3574)

	def test_llm_client_accumulates_input_and_output_tokens(self):
		responses = [
			SimpleNamespace(
				usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3)
			),
			SimpleNamespace(usage={"input_tokens": 4, "output_tokens": 2}),
		]
		completions = SimpleNamespace(create=AsyncMock(side_effect=responses))
		client = SimpleNamespace(
			chat=SimpleNamespace(completions=completions),
			base_url="http://localhost/v1",
		)
		usage = _LLMTokenUsage()
		_track_llm_token_usage(client, usage)

		async def call_completions():
			first = await client.chat.completions.create(model="test")
			second = await client.chat.completions.create(model="test")
			return first, second

		first, second = asyncio.run(call_completions())

		self.assertIs(first, responses[0])
		self.assertIs(second, responses[1])
		self.assertEqual((usage.input_tokens, usage.output_tokens), (11, 5))
		self.assertEqual(usage.response_count, 2)
		self.assertEqual(usage.usage_response_count, 2)

	def test_llm_input_estimate_is_logged_before_request(self):
		events = []

		async def create_completion(**_kwargs):
			events.append("request")
			return SimpleNamespace(
				usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2)
			)

		completions = SimpleNamespace(create=AsyncMock(side_effect=create_completion))
		client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
		usage = _LLMTokenUsage()
		usage.estimate_input = MagicMock(
			side_effect=lambda _request: events.append("estimate") or 9
		)
		_track_llm_token_usage(client, usage)
		output = StringIO()

		async def call_completion():
			await client.chat.completions.create(
				model="test",
				messages=[{"role": "user", "content": "hello"}],
			)

		with redirect_stdout(output):
			asyncio.run(call_completion())

		self.assertEqual(events, ["estimate", "request"])
		self.assertIn("estimated_input_tokens=9", output.getvalue())
		self.assertEqual(usage.estimated_input_tokens, 9)
		self.assertEqual((usage.input_tokens, usage.output_tokens), (5, 2))

	def test_incomplete_llm_output_is_printed(self):
		completion = SimpleNamespace(
			choices=[
				SimpleNamespace(
					finish_reason="length",
					message=SimpleNamespace(content='{"partial":'),
				)
			]
		)
		exception = SimpleNamespace(last_completion=completion)
		output = StringIO()

		with redirect_stdout(output):
			_print_incomplete_llm_output(
				exception,
				"answers.jsonl:32",
				"faithfulness",
			)

		self.assertIn(
			"[LLM OUTPUT ERROR] location=answers.jsonl:32 metric=faithfulness",
			output.getvalue(),
		)
		self.assertIn("finish_reason=length", output.getvalue())
		self.assertIn('{"partial":', output.getvalue())

	def test_local_embedding_factory_is_created_separately(self):
		with patch("ragas.embeddings.base.embedding_factory") as embedding_factory:
			_create_ragas_embeddings(
				api_key=None,
				base_url=None,
				embedding_model="local-embeddings",
				provider="local",
			)

		embedding_factory.assert_called_once_with(
			"huggingface",
			model="local-embeddings",
		)

	def test_openrouter_provider_requires_an_api_key(self):
		with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
			_create_ragas_llm(
				api_key=None,
				base_url=None,
				llm_model="openai/gpt-4o-mini",
			)

	def test_default_provider_is_openrouter(self):
		with patch("sys.argv", ["eval.py"]):
			args = parse_args()

		self.assertEqual(args.provider, "openrouter")
		self.assertIsNone(args.base_url)
		self.assertEqual(args.max_retries, 2)

	def test_max_retries_argument_is_parsed(self):
		with patch("sys.argv", ["eval.py", "--max-retries", "0"]):
			args = parse_args()

		self.assertEqual(args.max_retries, 0)

	def test_max_num_seqs_argument_is_parsed(self):
		with patch("sys.argv", ["eval.py", "--max-num-seqs", "4"]):
			args = parse_args()

		self.assertEqual(args.max_num_seqs, 4)

	def test_faithfulness_statement_batch_size_argument_is_parsed(self):
		with patch(
			"sys.argv",
			["eval.py", "--faithfulness-statement-batch-size", "4"],
		):
			args = parse_args()

		self.assertEqual(args.faithfulness_statement_batch_size, 4)

	def test_faithfulness_statement_batch_size_must_be_positive(self):
		with (
			patch(
				"sys.argv",
				["eval.py", "--faithfulness-statement-batch-size", "0"],
			),
			patch("sys.stderr", new_callable=StringIO),
		):
			with self.assertRaises(SystemExit):
				parse_args()

	def test_non_positive_max_num_seqs_is_rejected(self):
		with (
			patch("sys.argv", ["eval.py", "--max-num-seqs", "0"]),
			patch("sys.stderr", new_callable=StringIO),
		):
			with self.assertRaises(SystemExit):
				parse_args()

	def test_negative_max_retries_is_rejected(self):
		with (
			patch("sys.argv", ["eval.py", "--max-retries", "-1"]),
			patch("sys.stderr", new_callable=StringIO),
		):
			with self.assertRaises(SystemExit):
				parse_args()

	def test_local_provider_does_not_read_openrouter_api_key_from_environment(self):
		with (
			patch("sys.argv", ["eval.py", "--provider", "local"]),
			patch.dict("os.environ", {"OPENROUTER_API_KEY": "secret"}),
		):
			args = parse_args()

		self.assertIsNone(args.api_key)

	def test_gpu_option_is_parsed(self):
		with patch("sys.argv", ["eval.py", "--gpu", "2", "--provider", "local"]):
			args = parse_args()

		self.assertEqual(args.gpu, "2")

	def test_local_processor_description_includes_device_name_and_selection(self):
		with (
			patch("torch.cuda.is_available", return_value=True),
			patch("torch.cuda.get_device_name", return_value="Test GPU"),
		):
			processor = _local_processor_description("2")

		self.assertEqual(processor, "--gpu 2; cuda:0 (Test GPU)")

	def test_local_embedding_model_is_removed_and_cuda_cache_is_cleared(self):
		embeddings = SimpleNamespace(model_instance=object())

		with (
			patch("torch.cuda.is_available", return_value=True),
			patch("torch.cuda.empty_cache") as empty_cache,
		):
			_release_local_embedding_model(embeddings)

		self.assertFalse(hasattr(embeddings, "model_instance"))
		empty_cache.assert_called_once_with()


class LocalServerTests(unittest.TestCase):
	def test_server_address_only_accepts_loopback_urls(self):
		self.assertEqual(
			_server_address("http://localhost:9000/v1", "127.0.0.1", 8000),
			("localhost", 9000, "http://localhost:9000/v1"),
		)
		with self.assertRaisesRegex(ValueError, "loopback"):
			_server_address("http://example.com:9000/v1", "127.0.0.1", 8000)

	def test_managed_server_stops_only_its_spawned_process(self):
		process = MagicMock()
		process.pid = 12345
		process.poll.return_value = None
		with (
			patch("src.eval._port_is_available", return_value=True),
			patch("src.eval.shutil.which", return_value="/venv/bin/vllm"),
			patch("src.eval.subprocess.Popen", return_value=process) as popen,
			patch("src.eval.urlopen") as open_url,
			patch("src.eval.os.killpg") as kill_group,
			patch("src.eval._process_group_exists", side_effect=[True, False]),
			patch("src.eval.time.sleep"),
		):
			open_url.return_value.__enter__.return_value.status = 200
			with _managed_local_vllm_server(
				"local-model",
				"127.0.0.1",
				8000,
				startup_timeout=1,
				max_num_seqs=4,
			) as endpoint:
				self.assertEqual(endpoint, "http://127.0.0.1:8000/v1")

		self.assertEqual(popen.call_args.args[0][1:3], ["serve", "local-model"])
		self.assertEqual(
			popen.call_args.args[0][-2:],
			["--max-num-seqs", "4"],
		)
		kill_group.assert_called_once_with(process.pid, signal.SIGTERM)
		process.wait.assert_called_once_with(timeout=20)

	def test_managed_server_refuses_to_take_an_existing_port(self):
		with (
			patch("src.eval._port_is_available", return_value=False),
			patch("src.eval.subprocess.Popen") as popen,
		):
			with self.assertRaisesRegex(RuntimeError, "already in use"):
				with _managed_local_vllm_server(
					"local-model",
					"127.0.0.1",
					8000,
					startup_timeout=1,
				):
					pass

		popen.assert_not_called()


class EvaluationPhaseTests(unittest.IsolatedAsyncioTestCase):
	async def test_llm_phase_persists_generated_questions_and_llm_scores(self):
		with tempfile.TemporaryDirectory() as temporary_directory:
			root = Path(temporary_directory)
			source_path = root / "answers.jsonl"
			source_path.write_text(
				json.dumps(
					{
						"question": "Question?",
						"answer": "Answer.",
						"contexts": ["Evidence."],
					}
				)
				+ "\n",
				encoding="utf-8",
			)
			intermediate_path = root / "llm-results.jsonl"
			llm = object()

			with (
				patch(
					"src.metric.generate_answer_relevance_questions",
					new=AsyncMock(return_value=(["Generated?"], [False])),
				) as question_generation,
				patch(
					"src.metric.calculate_faithfulness",
					new=AsyncMock(return_value=0.7),
				) as faithfulness,
				patch(
					"src.metric.calculate_context_relevance",
					new=AsyncMock(return_value=0.6),
				),
			):
				await _evaluate_llm_phase([source_path], intermediate_path, llm=llm)

			question_generation.assert_awaited_once_with("Answer.", llm=llm)
			faithfulness.assert_awaited_once_with(
				"Question?",
				"Answer.",
				["Evidence."],
				llm=llm,
				statement_batch_size=10,
			)
			item = json.loads(intermediate_path.read_text(encoding="utf-8"))
			self.assertEqual(item["generated_questions"], ["Generated?"])
			self.assertEqual(
				item["context_sources"],
				{"arxiv_api": 0, "citation_reference": 0, "unclassified": 1},
			)
			self.assertEqual(
				item["metrics"],
				{
					"faithfulness": 0.7,
					"answer_relevance": None,
					"context_relevance": 0.6,
				},
			)

	async def test_embedding_phase_writes_scores_and_summary(self):
		with tempfile.TemporaryDirectory() as temporary_directory:
			root = Path(temporary_directory)
			intermediate_path = root / "llm-results.jsonl"
			intermediate_path.write_text(
				json.dumps(
					{
						"record": {"question": "Question?", "answer": "Answer."},
						"source_file": "answers.jsonl",
						"source_line": 1,
						"metrics": {
							"faithfulness": 0.7,
							"answer_relevance": None,
							"context_relevance": 0.6,
						},
						"generated_questions": ["Generated?"],
						"noncommittal_flags": [False],
					}
				)
				+ "\n",
				encoding="utf-8",
			)
			output_path = root / "scores.jsonl"
			output = StringIO()

			with (
				redirect_stdout(output),
				patch(
					"src.eval._estimate_text_tokens",
					side_effect=[2, 3],
				) as token_count,
				patch(
					"src.metric.calculate_answer_relevance_from_questions",
					new=AsyncMock(return_value=0.8),
				) as relevance,
			):
				summary = await _evaluate_embedding_phase(
					intermediate_path,
					output_path,
					embeddings=object(),
					embedding_model="test-embedding-model",
				)

			relevance.assert_awaited_once()
			self.assertEqual(token_count.call_count, 2)
			self.assertIn(
				"[USAGE] Embedding phase model=test-embedding-model "
				"estimated_input_tokens=5 output_tokens=not_applicable",
				output.getvalue(),
			)
			output_records = [
				json.loads(line)
				for line in output_path.read_text(encoding="utf-8").splitlines()
			]
			result = output_records[0]
			self.assertEqual(result["metrics"]["answer_relevance"], 0.8)
			self.assertEqual(
				output_records[-1]["summary"]["files"]["answers.jsonl"]["metrics"]["answer_relevance"],
				{"count": 1, "mean": 0.8},
			)
			self.assertEqual(summary["answer_relevance"], {"count": 1, "mean": 0.8})
			self.assertEqual(summary["faithfulness"], {"count": 1, "mean": 0.7})

	async def test_embedding_phase_aggregates_metrics_and_sources_per_file(self):
		with tempfile.TemporaryDirectory() as temporary_directory:
			root = Path(temporary_directory)
			intermediate_path = root / "llm-results.jsonl"
			records = [
				{
					"record": {"question": "Q1", "answer": "A1"},
					"source_file": "answers.jsonl",
					"source_line": 1,
					"metrics": {
						"faithfulness": 0.5,
						"answer_relevance": None,
						"context_relevance": 0.3,
					},
					"context_sources": {
						"arxiv_api": 2,
						"citation_reference": 0,
						"unclassified": 0,
					},
					"generated_questions": [],
					"noncommittal_flags": [],
				},
				{
					"record": {"question": "Q2", "answer": "A2"},
					"source_file": "answers.jsonl",
					"source_line": 2,
					"metrics": {
						"faithfulness": 1.0,
						"answer_relevance": None,
						"context_relevance": 0.9,
					},
					"context_sources": {
						"arxiv_api": 0,
						"citation_reference": 1,
						"unclassified": 0,
					},
					"generated_questions": [],
					"noncommittal_flags": [],
				},
			]
			intermediate_path.write_text(
				"".join(json.dumps(record) + "\n" for record in records),
				encoding="utf-8",
			)

			with patch(
				"src.metric.calculate_answer_relevance_from_questions",
				new=AsyncMock(return_value=0.8),
			):
				summary = await _evaluate_embedding_phase(
					intermediate_path,
					root / "scores.jsonl",
					embeddings=object(),
					embedding_model="test-embedding-model",
				)

			file_summary = summary["files"]["answers.jsonl"]
			self.assertEqual(file_summary["metrics"]["faithfulness"]["mean"], 0.75)
			self.assertEqual(
				file_summary["context_sources"]["arxiv_api"],
				{"count": 2, "ratio": 2 / 3},
			)
			self.assertEqual(
				file_summary["context_sources"]["citation_reference"],
				{"count": 1, "ratio": 1 / 3},
			)
			output_records = [
				json.loads(line)
				for line in (root / "scores.jsonl").read_text(encoding="utf-8").splitlines()
			]
			self.assertEqual(
				output_records[0]["metrics"]["context_source_arxiv_api_ratio"],
				1.0,
			)
			self.assertEqual(
				output_records[1]["metrics"]["context_source_citation_reference_ratio"],
				1.0,
			)

	async def test_local_run_stops_llm_server_before_loading_embeddings(self):
		with tempfile.TemporaryDirectory() as temporary_directory:
			root = Path(temporary_directory)
			input_dir = root / "input"
			input_dir.mkdir()
			(input_dir / "answers.jsonl").write_text(
				json.dumps({"question": "Question?", "answer": "Answer."}) + "\n",
				encoding="utf-8",
			)
			args = SimpleNamespace(
				provider="local",
				api_key=None,
				base_url=None,
				llm_model="local-model",
				embedding_model="local-embeddings",
				gpu="2",
				input_dir=input_dir,
				output=root / "scores.jsonl",
				local_server_host="127.0.0.1",
				local_server_port=8000,
				server_startup_timeout=10,
				max_num_seqs=4,
				max_retries=5,
			)
			events: list[str] = []

			@contextmanager
			def server_context(*_args, **kwargs):
				self.assertEqual(kwargs["max_num_seqs"], 4)
				self.assertEqual(
					os.environ["CUDA_VISIBLE_DEVICES"],
					"2",
				)
				events.append("server-started")
				yield "http://127.0.0.1:8000/v1"
				events.append("server-stopped")

			async def llm_phase(*_args, **_kwargs):
				events.append("llm-phase")

			def make_embeddings(*_args, **_kwargs):
				self.assertIn("server-stopped", events)
				events.append("embeddings-loaded")
				return object()

			async def embedding_phase(*_args, **_kwargs):
				events.append("embedding-phase")
				return {
					"faithfulness": {"count": 0, "mean": None},
					"answer_relevance": {"count": 0, "mean": None},
					"context_relevance": {"count": 0, "mean": None},
					"context_sources": {
						"total": 0,
						"arxiv_api": {"count": 0, "ratio": None},
						"citation_reference": {"count": 0, "ratio": None},
						"unclassified": {"count": 0, "ratio": None},
					},
					"files": {},
				}

			output = StringIO()
			with (
				redirect_stdout(output),
				patch.dict(
					os.environ,
					{
						"CUDA_VISIBLE_DEVICES": (
							"GPU-98a4c8ca-177f-7883-477c-df3cf3e08557"
						)
					},
				),
				patch("src.eval._managed_local_vllm_server", side_effect=server_context),
				patch(
					"src.eval._create_ragas_llm",
					side_effect=lambda *_args, **_kwargs: events.append("llm-loaded")
					or object(),
				),
				patch("src.eval._evaluate_llm_phase", new=llm_phase),
				patch(
					"src.eval._local_processor_description",
					return_value="--gpu 2; cuda:0 (Test GPU)",
				),
				patch("src.eval._create_ragas_embeddings", side_effect=make_embeddings),
				patch("src.eval._evaluate_embedding_phase", new=embedding_phase),
				patch("src.eval._clear_cuda_cache", side_effect=lambda: events.append("cache-cleared")),
				patch(
					"src.eval._release_local_embedding_model",
					side_effect=lambda _embeddings: events.append("embeddings-released"),
				),
			):
				await _run(args)

			self.assertIn(
				"[INFO] LLM processor: vLLM model=local-model on "
				"--gpu 2; cuda:0 (Test GPU)",
				output.getvalue(),
			)
			self.assertIn(
				"[INFO] LLM model details: provider=local, model=local-model, "
				"endpoint=http://127.0.0.1:8000/v1, max_retries=5, "
				"max_output_tokens=4096, max_model_len=32768",
				output.getvalue(),
			)
			self.assertIn(
				"[USAGE] LLM phase model=local-model responses=0 "
				"responses_with_usage=0 estimated_requests=0 "
				"estimated_input_tokens=0 input_tokens=unavailable "
				"output_tokens=unavailable",
				output.getvalue(),
			)
			self.assertIn(
				"[INFO] Embedding processor: local Hugging Face model="
				"local-embeddings on --gpu 2; cuda:0 (Test GPU)",
				output.getvalue(),
			)
			self.assertEqual(
				events,
				[
					"server-started",
					"llm-loaded",
					"llm-phase",
					"server-stopped",
					"cache-cleared",
					"embeddings-loaded",
					"embedding-phase",
					"embeddings-released",
				],
			)

	async def test_refuses_to_overwrite_an_input_qa_file(self):
		with tempfile.TemporaryDirectory() as temporary_directory:
			input_dir = Path(temporary_directory)
			source_path = input_dir / "answers.jsonl"
			original = json.dumps({"question": "Question?", "answer": "Answer."}) + "\n"
			source_path.write_text(original, encoding="utf-8")

			with self.assertRaisesRegex(ValueError, "must not overwrite"):
				_input_files(input_dir, source_path)

			self.assertEqual(source_path.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
	unittest.main()
