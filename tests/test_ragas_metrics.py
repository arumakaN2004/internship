import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from src.metric import (
	calculate_answer_relevance,
	calculate_context_relevance,
	calculate_faithfulness,
)


class RagasMetricTests(unittest.IsolatedAsyncioTestCase):
	async def test_calculate_faithfulness_returns_score_and_forwards_inputs(self):
		llm = object()
		scorer = SimpleNamespace(
			_create_statements=AsyncMock(return_value=["statement one", "statement two"]),
			_create_verdicts=AsyncMock(
				return_value=SimpleNamespace(
					statements=[
						SimpleNamespace(verdict=1),
						SimpleNamespace(verdict=0),
					]
				)
			),
		)

		with patch("src.metric.Faithfulness", return_value=scorer) as metric:
			score = await calculate_faithfulness(
				"question",
				"response",
				("context one", "context two"),
				llm=llm,
				statement_batch_size=10,
			)

		metric.assert_called_once_with(llm=llm)
		scorer._create_statements.assert_awaited_once_with("question", "response")
		scorer._create_verdicts.assert_awaited_once_with(
			["statement one", "statement two"],
			"context one\ncontext two",
		)
		self.assertEqual(score, 0.5)

	async def test_calculate_faithfulness_evaluates_statements_in_batches(self):
		llm = object()
		scorer = SimpleNamespace(
			_create_statements=AsyncMock(
				return_value=["s1", "s2", "s3", "s4", "s5"]
			),
			_create_verdicts=AsyncMock(
				side_effect=[
					SimpleNamespace(
						statements=[
							SimpleNamespace(verdict=1),
							SimpleNamespace(verdict=1),
						]
					),
					SimpleNamespace(
						statements=[
							SimpleNamespace(verdict=0),
							SimpleNamespace(verdict=1),
						]
					),
					SimpleNamespace(
						statements=[SimpleNamespace(verdict=0)]
					),
				]
			),
		)

		with patch("src.metric.Faithfulness", return_value=scorer):
			score = await calculate_faithfulness(
				"question",
				"response",
				("context",),
				llm=llm,
				statement_batch_size=2,
			)

		self.assertEqual(scorer._create_verdicts.await_count, 3)
		self.assertAlmostEqual(score, 0.6)

	async def test_calculate_answer_relevance_returns_score_and_forwards_inputs(self):
		llm = object()
		embeddings = object()

		with (
			patch(
				"src.metric.generate_answer_relevance_questions",
				new=AsyncMock(return_value=(["generated question"], [False])),
			) as question_generation,
			patch(
				"src.metric.calculate_answer_relevance_from_questions",
				new=AsyncMock(return_value=0.9),
			) as embedding_score,
		):
			score = await calculate_answer_relevance(
				"question",
				"response",
				llm=llm,
				embeddings=embeddings,
			)

		question_generation.assert_awaited_once_with("response", llm=llm)
		embedding_score.assert_awaited_once_with(
			"question",
			["generated question"],
			[False],
			embeddings=embeddings,
		)
		self.assertEqual(score, 0.9)

	async def test_answer_relevance_embedding_stage_matches_cosine_mean(self):
		from src.metric import calculate_answer_relevance_from_questions

		embeddings = SimpleNamespace(
			aembed_text=AsyncMock(return_value=[1.0, 0.0]),
			aembed_texts=AsyncMock(return_value=[[1.0, 0.0], [0.0, 1.0]]),
		)
		score = await calculate_answer_relevance_from_questions(
			"question",
			["same", "orthogonal"],
			[False, False],
			embeddings=embeddings,
		)

		self.assertAlmostEqual(score, 0.5)

	async def test_calculate_context_relevance_returns_score_and_forwards_inputs(self):
		llm = object()
		scorer = SimpleNamespace(ascore=AsyncMock(return_value=SimpleNamespace(value=0.5)))

		with patch("src.metric.ContextRelevance", return_value=scorer) as metric:
			score = await calculate_context_relevance(
				"question",
				("context one",),
				llm=llm,
			)

		metric.assert_called_once_with(llm=llm)
		scorer.ascore.assert_awaited_once_with(
			user_input="question",
			retrieved_contexts=["context one"],
		)
		self.assertEqual(score, 0.5)


if __name__ == "__main__":
	unittest.main()
