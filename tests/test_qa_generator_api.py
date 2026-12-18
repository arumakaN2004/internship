import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.QA_generator_API import QAGenerationConfig, QAGenerator, parse_args, process_nodes


class QAGeneratorAPIArgsTests(unittest.TestCase):
	def test_openai_remains_the_default_provider(self):
		with patch.dict(os.environ, {"OPENAI_API_KEY": "openai_test_key"}, clear=True):
			generator = QAGenerator(QAGenerationConfig())

		self.assertEqual(
			generator.endpoint,
			"https://api.openai.com/v1/chat/completions",
		)

	def test_reads_retry_backoff_defaults_from_environment(self):
		with (
			patch.dict(
				os.environ,
				{
					"OPENAI_MAX_RETRIES": "5",
					"OPENAI_BACKOFF_BASE": "1.5",
					"OPENAI_BACKOFF_MAX": "12",
				},
			),
			patch.object(sys, "argv", ["QA_generator_API.py"]),
		):
			args = parse_args()

		self.assertEqual(args.max_retries, 5)
		self.assertEqual(args.backoff_base, 1.5)
		self.assertEqual(args.backoff_max, 12.0)

	def test_command_line_overrides_retry_backoff_environment(self):
		with (
			patch.dict(
				os.environ,
				{
					"OPENAI_MAX_RETRIES": "5",
					"OPENAI_BACKOFF_BASE": "1.5",
					"OPENAI_BACKOFF_MAX": "12",
				},
			),
			patch.object(
				sys,
				"argv",
				[
					"QA_generator_API.py",
					"--max-retries",
					"7",
					"--backoff-base",
					"3",
					"--backoff-max",
					"30",
				],
			),
		):
			args = parse_args()

		self.assertEqual(args.max_retries, 7)
		self.assertEqual(args.backoff_base, 3.0)
		self.assertEqual(args.backoff_max, 30.0)

	def test_huggingface_provider_uses_hf_token_and_router_compatible_payload(self):
		with patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}, clear=True):
			generator = QAGenerator(
				QAGenerationConfig(
					model_name="org/model:provider",
					provider="huggingface",
				)
			)

		self.assertEqual(
			generator.endpoint,
			"https://router.huggingface.co/v1/chat/completions",
		)
		response = MagicMock()
		response.__enter__.return_value.read.return_value = json.dumps(
			{"choices": [{"message": {"content": '{"items": []}'}}]}
		).encode()
		with patch(
			"src.QA_generator_API.urllib.request.urlopen",
			return_value=response,
		) as urlopen:
			generator._chat_completion("prompt")

		request = urlopen.call_args.args[0]
		payload = json.loads(request.data)
		self.assertEqual(request.get_header("Authorization"), "Bearer hf_test_token")
		self.assertEqual(payload["model"], "org/model:provider")
		self.assertNotIn("response_format", payload)
		self.assertNotIn("seed", payload)

	def test_huggingface_provider_accepts_custom_base_url_and_cli_selection(self):
		with patch.dict(os.environ, {"HF_TOKEN": "hf_test_token"}, clear=True):
			generator = QAGenerator(
				QAGenerationConfig(
					provider="huggingface",
					base_url="https://example.test/v1/",
				)
			)
		self.assertEqual(generator.endpoint, "https://example.test/v1/chat/completions")

		with patch.object(
			sys,
			"argv",
			["QA_generator_API.py", "--provider", "huggingface", "--base-url", "https://example.test/v1"],
		):
			args = parse_args()
		self.assertEqual(args.provider, "huggingface")
		self.assertEqual(args.base_url, "https://example.test/v1")

	def test_openrouter_provider_uses_api_key_and_compatible_payload(self):
		openrouter_env = {
			"OPENROUTER_API_KEY": "openrouter_test_key",
			"OPENROUTER_HTTP_REFERER": "https://example.test",
			"OPENROUTER_APP_TITLE": "myRAG",
		}
		with patch.dict(os.environ, openrouter_env, clear=True):
			generator = QAGenerator(
				QAGenerationConfig(
					model_name="openai/gpt-4o-mini",
					provider="openrouter",
				)
			)
			self.assertEqual(
				generator.endpoint,
				"https://openrouter.ai/api/v1/chat/completions",
			)
			response = MagicMock()
			response.__enter__.return_value.read.return_value = json.dumps(
				{"choices": [{"message": {"content": '{"items": []}'}}]}
			).encode()
			with patch(
				"src.QA_generator_API.urllib.request.urlopen",
				return_value=response,
			) as urlopen:
				generator._chat_completion("prompt")

			request = urlopen.call_args.args[0]
			payload = json.loads(request.data)
			self.assertEqual(request.get_header("Authorization"), "Bearer openrouter_test_key")
			self.assertEqual(request.get_header("Http-referer"), "https://example.test")
			self.assertEqual(request.get_header("X-title"), "myRAG")
			self.assertEqual(payload["model"], "openai/gpt-4o-mini")
			self.assertNotIn("response_format", payload)
			self.assertNotIn("seed", payload)

	def test_openrouter_provider_accepts_custom_base_url_and_cli_selection(self):
		with patch.dict(
			os.environ,
			{"OPENROUTER_API_KEY": "openrouter_test_key"},
			clear=True,
		):
			generator = QAGenerator(
				QAGenerationConfig(
					provider="openrouter",
					base_url="https://example.test/api/v1/",
				)
			)
		self.assertEqual(generator.endpoint, "https://example.test/api/v1/chat/completions")

		with patch.object(
			sys,
			"argv",
			["QA_generator_API.py", "--provider", "openrouter", "--base-url", "https://example.test/api/v1"],
		):
			args = parse_args()
		self.assertEqual(args.provider, "openrouter")
		self.assertEqual(args.base_url, "https://example.test/api/v1")

	def test_chat_completion_rejects_null_content(self):
		with patch.dict(os.environ, {"OPENAI_API_KEY": "openai_test_key"}, clear=True):
			generator = QAGenerator(QAGenerationConfig())

		response = MagicMock()
		response.__enter__.return_value.read.return_value = json.dumps(
			{
				"choices": [
					{
						"message": {"content": None, "refusal": None},
						"finish_reason": "stop",
					}
				]
			}
		).encode()
		with patch(
			"src.QA_generator_API.urllib.request.urlopen",
			return_value=response,
		):
			with self.assertRaisesRegex(RuntimeError, "content must be text"):
				generator._chat_completion("prompt")


class QAGeneratorAPIProgressTests(unittest.TestCase):
	def test_progress_reports_cumulative_generated_qa_count(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			input_path = Path(temp_dir) / "nodes.jsonl"
			output_path = Path(temp_dir) / "qa.jsonl"
			input_path.write_text(
				'{"node_id": "node-1", "text": "First context"}\n'
				'{"node_id": "node-2", "text": "Second context"}\n',
				encoding="utf-8",
			)
			with patch.dict(os.environ, {"OPENAI_API_KEY": "openai_test_key"}):
				generator = QAGenerator(
					QAGenerationConfig(batch_size=1, log_every=0)
				)
			with patch.object(
				generator,
				"generate_for_contexts",
				side_effect=[
					[[{"question": "Q1", "answer": "A1"}]],
					[[{"question": "Q2", "answer": "A2"}]],
				],
			), contextlib.redirect_stdout(io.StringIO()) as stdout:
				count = process_nodes(input_path, output_path, generator)

		self.assertEqual(count, 2)
		self.assertIn("generated QA pairs=1", stdout.getvalue())
		self.assertIn("generated QA pairs=2", stdout.getvalue())


if __name__ == "__main__":
	unittest.main()
