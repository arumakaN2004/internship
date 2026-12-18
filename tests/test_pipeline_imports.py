import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class PipelineImportTests(unittest.TestCase):
	def test_pipeline_scripts_can_run_from_outside_the_project(self):
		project_root = Path(__file__).resolve().parents[1]
		scripts = (
			"src/generate_full_text.py",
			"src/generate_full_text/generate_full_text_online.py",
			"src/generate_full_text/generate_full_text_batch.py",
			"src/generate_previous/generate_previous_batch.py",
			"src/generate_previous/generate_previous_online.py",
			"src/generate_previous.py",
			"src/generate_snippets.py",
			"src/generate_snippets/generate_snippets_online.py",
			"src/generate_snippets/generate_snippets_batch.py",
		)

		with tempfile.TemporaryDirectory() as working_directory:
			for script in scripts:
				with self.subTest(script=script):
					result = subprocess.run(
						[sys.executable, str(project_root / script), "--help"],
						cwd=working_directory,
						capture_output=True,
						text=True,
						timeout=60,
					)

					self.assertEqual(
						result.returncode,
						0,
						msg=f"{script} failed:\n{result.stderr}",
					)


if __name__ == "__main__":
	unittest.main()
