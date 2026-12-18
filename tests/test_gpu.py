import os
import unittest
from unittest.mock import patch

from src.gpu import configure_gpu_argument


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


if __name__ == "__main__":
	unittest.main()
