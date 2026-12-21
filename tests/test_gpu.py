import os
import unittest
from unittest.mock import patch

from src.gpu import configure_gpu_argument, describe_device


class GpuArgumentTests(unittest.TestCase):
	def test_configures_gpu_and_removes_argument(self):
		with patch.dict(os.environ, {}, clear=True):
			arguments = configure_gpu_argument(["--gpu", "2", "--batch-size", "4"])

			self.assertEqual(arguments, ["--batch-size", "4"])
			self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2")

	def test_accepts_equals_form(self):
		with patch.dict(os.environ, {}, clear=True):
			arguments = configure_gpu_argument(["--gpu=01", "--verbose"])

			self.assertEqual(arguments, ["--verbose"])
			self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "1")

	def test_rejects_missing_or_invalid_gpu_number(self):
		for arguments in (["--gpu"], ["--gpu", "-1"], ["--gpu=invalid"]):
			with self.subTest(arguments=arguments):
				with self.assertRaisesRegex(ValueError, "--gpu"):
					configure_gpu_argument(arguments)

	def test_describes_selected_cuda_device(self):
		with (
			patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}, clear=True),
			patch("torch.cuda.is_available", return_value=True),
			patch("torch.cuda.current_device", return_value=0),
			patch("torch.cuda.get_device_name", return_value="Test GPU"),
		):
			self.assertEqual(
				describe_device(),
				"cuda:0 (Test GPU) [CUDA_VISIBLE_DEVICES=2]",
			)

	def test_describes_cpu_when_cuda_is_unavailable(self):
		with (
			patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}, clear=True),
			patch("torch.cuda.is_available", return_value=False),
		):
			self.assertEqual(
				describe_device(),
				"CPU (CUDA unavailable; CUDA_VISIBLE_DEVICES=2)",
			)


if __name__ == "__main__":
	unittest.main()
