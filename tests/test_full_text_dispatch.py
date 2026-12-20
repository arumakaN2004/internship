import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import src.generate_full_text as generate_full_text
from src.RAG_generator import RAGConfig


class FullTextDispatchTests(unittest.TestCase):
	def test_parser_defaults_model_and_sampling_options_to_rag_config(self):
		with patch.object(sys, "argv", ["generate_full_text.py"]):
			args = generate_full_text.parse_args()

		config = RAGConfig()
		self.assertEqual(args.model_name, config.model_name)
		self.assertEqual(args.temperature, config.temperature)
		self.assertEqual(args.max_new_tokens, config.max_new_tokens)
		self.assertFalse(args.overwrite_output)

	def test_parser_accepts_overwrite_output(self):
		with patch.object(
			sys,
			"argv",
			["generate_full_text.py", "--overwrite-output"],
		):
			args = generate_full_text.parse_args()

		self.assertTrue(args.overwrite_output)

	def test_parser_accepts_resume_output(self):
		with patch.object(
			sys,
			"argv",
			["generate_full_text.py", "--resume-output"],
		):
			args = generate_full_text.parse_args()

		self.assertTrue(args.resume_output)

	def test_parser_accepts_shared_vllm_configuration(self):
		with patch.object(
			sys,
			"argv",
			[
				"generate_full_text.py",
				"--model-name",
				"custom-model",
				"--temperature",
				"0.3",
				"--max-new-tokens",
				"64",
				"--max-model-len",
				"4096",
				"--max-num-seqs",
				"4",
				"--gpu-memory-utilization",
				"0.7",
			],
		):
			args = generate_full_text.parse_args()

		self.assertEqual(args.model_name, "custom-model")
		self.assertEqual(args.temperature, 0.3)
		self.assertEqual(args.max_new_tokens, 64)
		self.assertEqual(args.max_model_len, 4096)
		self.assertEqual(args.max_num_seqs, 4)
		self.assertEqual(args.gpu_memory_utilization, 0.7)

	def test_parser_accepts_query_and_search_skip_options(self):
		with patch.object(
			sys,
			"argv",
			[
				"generate_full_text.py",
				"--skip-query-transform",
				"--skip-search",
				"--transformed-queries",
				"saved_queries.jsonl",
			],
		):
			args = generate_full_text.parse_args()

		self.assertTrue(args.skip_query_transform)
		self.assertTrue(args.skip_search)
		self.assertEqual(args.transformed_queries, Path("saved_queries.jsonl"))

	def test_dispatch_runs_this_modules_main_and_preserves_arguments(self):
		with (
			patch.object(sys, "argv", ["generate_full_text.py"]),
			patch("src.generate_full_text.main") as main,
		):
			generate_full_text.dispatch(["--verbose"])

			main.assert_called_once_with()
			self.assertEqual(sys.argv, ["generate_full_text.py", "--verbose"])

	def test_batch_size_is_handled_by_this_modules_main(self):
		with (
			patch.object(sys, "argv", ["generate_full_text.py"]),
			patch("src.generate_full_text.main") as main,
		):
			generate_full_text.dispatch(["--batch-size", "2", "--verbose"])

			main.assert_called_once_with()
			self.assertEqual(
				sys.argv,
				["generate_full_text.py", "--batch-size", "2", "--verbose"],
			)

	def test_configures_gpu_before_running_main(self):
		with (
			patch.object(sys, "argv", ["generate_full_text.py"]),
			patch.dict(os.environ, {}, clear=True),
			patch("src.generate_full_text.main") as main,
		):
			generate_full_text.dispatch(["--gpu=1", "--verbose"])

			main.assert_called_once_with()
			self.assertEqual(
				sys.argv,
				["generate_full_text.py", "--verbose"],
			)
			self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "1")

	def test_preserves_an_explicit_model_name(self):
		with (
			patch.object(sys, "argv", ["generate_full_text.py"]),
			patch("src.generate_full_text.main") as main,
		):
			generate_full_text.dispatch(["--model-name", "custom-model"])

			main.assert_called_once_with()
			self.assertEqual(
				sys.argv,
				["generate_full_text.py", "--model-name", "custom-model"],
			)


if __name__ == "__main__":
	unittest.main()
