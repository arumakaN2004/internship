import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from src import generate_full_text, generate_previous, generate_snippets
from src.abstract_search import load_similarity_results


class ResumeOutputTests(unittest.TestCase):
	def test_load_similarity_results_reads_jsonl_and_rejects_malformed_records(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = Path(temp_dir) / "similarity.jsonl"
			output_path.write_text('{"question":"saved"}\n', encoding="utf-8")

			self.assertEqual(
				load_similarity_results(output_path),
				[{"question": "saved"}],
			)

			output_path.write_text("{invalid json}\n", encoding="utf-8")
			with self.assertRaisesRegex(ValueError, r"similarity\.jsonl:1"):
				load_similarity_results(output_path)

	def test_pipelines_skip_all_questions_already_in_generation_output(self):
		pipelines = (
			generate_previous,
			generate_full_text,
			generate_snippets,
		)
		for pipeline in pipelines:
			with (
				self.subTest(pipeline=pipeline.__name__),
				tempfile.TemporaryDirectory() as temp_dir,
			):
				root = Path(temp_dir)
				questions_path = root / "questions.jsonl"
				papers_path = root / "papers.jsonl"
				output_path = root / "answers.jsonl"
				questions_path.write_text("", encoding="utf-8")
				papers_path.write_text("", encoding="utf-8")
				output_path.write_text(
					json.dumps(
						{"question": "already answered", "answer": "saved answer"}
					)
					+ "\n",
					encoding="utf-8",
				)
				args = Namespace(
					batch_size=1,
					ranking_top_k=1,
					generation_top_k=1,
					checkpoint=root / "checkpoint",
					quantization="none",
					questions=questions_path,
					papers=papers_path,
					generation_output=output_path,
					resume_output=True,
					overwrite_output=False,
					start_question=None,
					model_name="model",
					max_model_len=None,
					max_num_seqs=None,
				)

				with (
					patch.object(pipeline, "parse_args", return_value=args),
					patch.object(
						pipeline,
						"load_queries_from_jsonl",
						return_value=["already answered"],
					),
					patch.object(pipeline, "generate_response") as generate,
				):
					pipeline.main()

				generate.assert_not_called()
				self.assertEqual(
					output_path.read_text(encoding="utf-8"),
					json.dumps(
						{"question": "already answered", "answer": "saved answer"}
					)
					+ "\n",
				)


if __name__ == "__main__":
	unittest.main()
