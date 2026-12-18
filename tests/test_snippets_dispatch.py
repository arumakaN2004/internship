import os
import sys
import unittest
from unittest.mock import Mock, patch

import src.generate_snippets as generate_snippets
from src.vllm_model import DEFAULT_MODEL_NAME


class SnippetDispatchTests(unittest.TestCase):
	def test_defaults_to_online_pipeline_and_forwards_arguments(self):
		with (
			patch.object(sys, "argv", ["generate_snippets.py"]),
			patch("src.generate_snippets._load_pipeline_module") as loader,
		):
			online_main = Mock()
			batch_main = Mock()
			loader.side_effect = lambda name: type("Pipeline", (), {"main": online_main if name.endswith("online") else batch_main})
			generate_snippets.dispatch(["--verbose"])

			online_main.assert_called_once_with()
			batch_main.assert_not_called()
			self.assertEqual(
				sys.argv,
				["generate_snippets.py", "--verbose", "--model-name", DEFAULT_MODEL_NAME],
			)

	def test_batch_size_selects_batch_pipeline(self):
		with (
			patch.object(sys, "argv", ["generate_snippets.py"]),
			patch("src.generate_snippets._load_pipeline_module") as loader,
		):
			online_main = Mock()
			batch_main = Mock()
			loader.side_effect = lambda name: type("Pipeline", (), {"main": online_main if name.endswith("online") else batch_main})
			generate_snippets.dispatch(["--batch-size", "2", "--verbose"])

			batch_main.assert_called_once_with()
			online_main.assert_not_called()
			self.assertEqual(
				sys.argv,
				[
					"generate_snippets.py",
					"--batch-size",
					"2",
					"--verbose",
					"--model-name",
					DEFAULT_MODEL_NAME,
				],
			)

	def test_configures_gpu_before_loading_pipeline(self):
		with (
			patch.object(sys, "argv", ["generate_snippets.py"]),
			patch.dict(os.environ, {}, clear=True),
			patch("src.generate_snippets._load_pipeline_module") as loader,
		):
			pipeline_main = Mock()
			loader.return_value = type("Pipeline", (), {"main": pipeline_main})
			generate_snippets.dispatch(["--gpu", "3", "--verbose"])

			pipeline_main.assert_called_once_with()
			self.assertEqual(
				sys.argv,
				["generate_snippets.py", "--verbose", "--model-name", DEFAULT_MODEL_NAME],
			)
			self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")

	def test_preserves_an_explicit_model_name(self):
		with (
			patch.object(sys, "argv", ["generate_snippets.py"]),
			patch("src.generate_snippets._load_pipeline_module") as loader,
		):
			loader.return_value = type("Pipeline", (), {"main": Mock()})
			generate_snippets.dispatch(["--model-name", "custom-model"])

			self.assertEqual(sys.argv, ["generate_snippets.py", "--model-name", "custom-model"])


if __name__ == "__main__":
	unittest.main()
