import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.eval import evaluate_result_directory


class EvaluateResultDirectoryTests(unittest.IsolatedAsyncioTestCase):
	async def test_scores_answer_only_records_and_leaves_context_metrics_empty(self):
		with tempfile.TemporaryDirectory() as temporary_directory:
			root = Path(temporary_directory)
			input_dir = root / "generate_result"
			input_dir.mkdir()
			source_path = input_dir / "answers.jsonl"
			source_path.write_text(
				json.dumps({"question": "Question?", "answer": "Answer."}) + "\n",
				encoding="utf-8",
			)
			output_path = input_dir / "metrics.jsonl"

			with (
				patch("src.eval.calculate_answer_relevance", new=AsyncMock(return_value=0.8)) as answer_metric,
				patch("src.eval.calculate_faithfulness", new=AsyncMock()) as faithfulness_metric,
				patch("src.eval.calculate_context_relevance", new=AsyncMock()) as context_metric,
			):
				summary = await evaluate_result_directory(
					input_dir,
					output_path,
					llm=object(),
					embeddings=object(),
				)

			answer_metric.assert_awaited_once()
			faithfulness_metric.assert_not_awaited()
			context_metric.assert_not_awaited()
			result = json.loads(output_path.read_text(encoding="utf-8"))
			self.assertEqual(
				result["metrics"],
				{
					"faithfulness": None,
					"answer_relevance": 0.8,
					"context_relevance": None,
				},
			)
			self.assertEqual(summary["answer_relevance"], {"count": 1, "mean": 0.8})
			self.assertEqual(summary["faithfulness"], {"count": 0, "mean": None})

	async def test_scores_context_metrics_when_context_is_present(self):
		with tempfile.TemporaryDirectory() as temporary_directory:
			root = Path(temporary_directory)
			input_dir = root / "generate_result"
			input_dir.mkdir()
			llm = object()
			(input_dir / "answers.jsonl").write_text(
				json.dumps(
					{
						"question": "Question?",
						"answer": "Answer.",
						"retrieved_contexts": ["Supporting evidence."],
					}
				)
				+ "\n",
				encoding="utf-8",
			)

			with (
				patch("src.eval.calculate_answer_relevance", new=AsyncMock(return_value=0.8)),
				patch("src.eval.calculate_faithfulness", new=AsyncMock(return_value=0.7)) as faithfulness_metric,
				patch("src.eval.calculate_context_relevance", new=AsyncMock(return_value=0.6)) as context_metric,
			):
				summary = await evaluate_result_directory(
					input_dir,
					root / "scores.jsonl",
					llm=llm,
					embeddings=object(),
				)

			faithfulness_metric.assert_awaited_once_with(
				"Question?",
				"Answer.",
				["Supporting evidence."],
				llm=llm,
			)
			context_metric.assert_awaited_once()
			self.assertEqual(summary["faithfulness"], {"count": 1, "mean": 0.7})
			self.assertEqual(summary["context_relevance"], {"count": 1, "mean": 0.6})

	async def test_refuses_to_overwrite_an_input_qa_file(self):
		with tempfile.TemporaryDirectory() as temporary_directory:
			input_dir = Path(temporary_directory) / "generate_result"
			input_dir.mkdir()
			source_path = input_dir / "answers.jsonl"
			original = json.dumps({"question": "Question?", "answer": "Answer."}) + "\n"
			source_path.write_text(original, encoding="utf-8")

			with self.assertRaisesRegex(ValueError, "must not overwrite"):
				await evaluate_result_directory(
					input_dir,
					source_path,
					llm=object(),
					embeddings=object(),
				)

			self.assertEqual(source_path.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
	unittest.main()
