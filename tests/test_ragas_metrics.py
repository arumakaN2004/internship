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
		scorer = SimpleNamespace(ascore=AsyncMock(return_value=SimpleNamespace(value=0.75)))

		with patch("src.metric.Faithfulness", return_value=scorer) as metric:
			score = await calculate_faithfulness(
				"question",
				"response",
				("context one", "context two"),
				llm=llm,
			)

		metric.assert_called_once_with(llm=llm)
		scorer.ascore.assert_awaited_once_with(
			user_input="question",
			response="response",
			retrieved_contexts=["context one", "context two"],
		)
		self.assertEqual(score, 0.75)

	async def test_calculate_answer_relevance_returns_score_and_forwards_inputs(self):
		llm = object()
		embeddings = object()
		scorer = SimpleNamespace(ascore=AsyncMock(return_value=SimpleNamespace(value=0.9)))

		with patch("src.metric.AnswerRelevancy", return_value=scorer) as metric:
			score = await calculate_answer_relevance(
				"question",
				"response",
				llm=llm,
				embeddings=embeddings,
			)

		metric.assert_called_once_with(llm=llm, embeddings=embeddings)
		scorer.ascore.assert_awaited_once_with(
			user_input="question",
			response="response",
		)
		self.assertEqual(score, 0.9)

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
