import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import src.generate_previous as test_previous


class PreviousDispatchTests(unittest.TestCase):
	def test_runs_in_file_main_and_forwards_arguments(self):
		with (
			patch.object(sys, "argv", ["generate_previous.py"]),
			patch.object(test_previous, "main") as main,
		):
			test_previous.dispatch(["--verbose"])

			main.assert_called_once_with()
			self.assertEqual(sys.argv, ["generate_previous.py", "--verbose"])

	def test_batch_size_still_runs_in_file_main(self):
		with (
			patch.object(sys, "argv", ["generate_previous.py"]),
			patch.object(test_previous, "main") as main,
		):
			test_previous.dispatch(["--batch-size", "2", "--verbose"])

			main.assert_called_once_with()
			self.assertEqual(
				sys.argv,
				["generate_previous.py", "--batch-size", "2", "--verbose"],
			)

	def test_uses_existing_argv_when_arguments_are_not_provided(self):
		with (
			patch.object(sys, "argv", ["generate_previous.py", "--verbose"]),
			patch.object(test_previous, "main") as main,
		):
			test_previous.dispatch()

			main.assert_called_once_with()
			self.assertEqual(sys.argv, ["generate_previous.py", "--verbose"])

	def test_configures_gpu_before_running_main(self):
		with (
			patch.object(sys, "argv", ["generate_previous.py"]),
			patch.dict(os.environ, {}, clear=True),
			patch.object(test_previous, "main") as main,
		):
			test_previous.dispatch(["--gpu", "2", "--verbose"])

			main.assert_called_once_with()
			self.assertEqual(sys.argv, ["generate_previous.py", "--verbose"])
			self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2")

	def test_parse_args_accepts_skip_search(self):
		with patch.object(sys, "argv", ["generate_previous.py", "--skip-search"]):
			args = test_previous.parse_args()

		self.assertTrue(args.skip_search)

	def test_parse_args_accepts_saved_transformed_queries(self):
		with patch.object(
			sys,
			"argv",
			[
				"generate_previous.py",
				"--skip-query-transform",
				"--transformed-queries",
				"saved_queries.jsonl",
			],
		):
			args = test_previous.parse_args()

		self.assertTrue(args.skip_query_transform)
		self.assertEqual(args.transformed_queries, Path("saved_queries.jsonl"))

	def test_parse_args_accepts_resume_output(self):
		with patch.object(
			sys,
			"argv",
			["generate_previous.py", "--resume-output"],
		):
			args = test_previous.parse_args()

		self.assertTrue(args.resume_output)

	def test_parse_args_rejects_resume_and_overwrite_together(self):
		with (
			patch.object(
				sys,
				"argv",
				[
					"generate_previous.py",
					"--resume-output",
					"--overwrite-output",
				],
			),
			self.assertRaises(SystemExit),
		):
			test_previous.parse_args()


if __name__ == "__main__":
	unittest.main()
