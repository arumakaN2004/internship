import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from src import RAG_generator as generator_module
from src.RAG_generator import DEFAULT_MODEL_NAME, RAGConfig, RAGGenerator
from src.dataloader.search_papers import transform_queries_with_llm


class LocalRAGGeneratorTests(unittest.TestCase):
	def setUp(self) -> None:
		generator_module._load_vllm_model.cache_clear()
		self.vllm = ModuleType("vllm")
		self.vllm.LLM = Mock()
		self.vllm.SamplingParams = Mock()

	def test_defaults_to_the_configured_local_model(self) -> None:
		self.assertEqual(RAGConfig().model_name, DEFAULT_MODEL_NAME)

	def test_uses_the_api_generator_system_prompt(self) -> None:
		from src.RAG_generator_API import RAGGenerator as APIGenerator

		self.assertEqual(RAGGenerator._SYSTEM_PROMPT, APIGenerator._SYSTEM_PROMPT)

	def test_augmented_prompt_has_clear_context_and_question_sections(self) -> None:
		prompt = RAGGenerator.build_augmented_prompt(
			"Explain the finding.",
			["The finding is supported by the data."],
		)

		self.assertIn("## Context\n[Chunk 1]\nThe finding is supported by the data.", prompt)
		self.assertIn("## Question\nExplain the finding.", prompt)

	def test_loads_model_and_sampling_params_using_vllm(self) -> None:
		with patch.dict(sys.modules, {"vllm": self.vllm}):
			generator = RAGGenerator(
				RAGConfig(
					model_name="test-model",
					temperature=0.4,
					max_new_tokens=64,
					max_model_len=8192,
					max_num_seqs=4,
					gpu_memory_utilization=0.7,
				)
			)

		self.vllm.LLM.assert_called_once_with(
			model="test-model",
			max_model_len=8192,
			max_num_seqs=4,
			gpu_memory_utilization=0.7,
		)
		self.vllm.LLM.return_value.get_tokenizer.assert_called_once_with()
		self.vllm.SamplingParams.assert_called_once_with(
			temperature=0.4,
			max_tokens=64,
		)
		self.assertIs(generator.model, self.vllm.LLM.return_value)

	def test_query_transformation_and_answer_generation_share_model(self) -> None:
		self.vllm.LLM.return_value.generate.return_value = [
			SimpleNamespace(outputs=[SimpleNamespace(text="search terms")])
		]

		with patch.dict(sys.modules, {"vllm": self.vllm}):
			query = transform_queries_with_llm(
				"Detailed question",
				model_name="shared-model",
				max_model_len=4096,
				max_num_seqs=4,
			)
			generator = RAGGenerator(
				RAGConfig(
					model_name="shared-model",
					max_model_len=4096,
					max_num_seqs=4,
				)
			)

		self.assertEqual(query, "search terms")
		self.assertIs(generator.model, self.vllm.LLM.return_value)
		self.vllm.LLM.assert_called_once_with(
			model="shared-model",
			max_model_len=4096,
			max_num_seqs=4,
		)

	def test_default_query_and_rag_models_share_the_same_instance(self) -> None:
		self.vllm.LLM.return_value.generate.return_value = [
			SimpleNamespace(outputs=[SimpleNamespace(text="search terms")])
		]

		with patch.dict(sys.modules, {"vllm": self.vllm}):
			query = transform_queries_with_llm("Detailed question")
			generator = RAGGenerator()

		self.assertEqual(query, "search terms")
		self.assertEqual(RAGConfig().model_name, DEFAULT_MODEL_NAME)
		self.assertIs(generator.model, self.vllm.LLM.return_value)
		self.vllm.LLM.assert_called_once_with(model=DEFAULT_MODEL_NAME)

	def test_generates_from_chat_template_and_truncates_prompt_tokens(self) -> None:
		generator = object.__new__(RAGGenerator)
		generator.config = RAGConfig(
			temperature=0,
			max_new_tokens=24,
			max_input_tokens=2,
		)
		generator.tokenizer = Mock()
		generator.tokenizer.chat_template = "chat template"
		generator.tokenizer.apply_chat_template.return_value = "formatted prompt"
		generator.tokenizer.encode.return_value = [10, 11, 12]
		generator.model = Mock()
		generator.model.generate.return_value = [
			SimpleNamespace(outputs=[SimpleNamespace(text="Local answer")])
		]
		generator.sampling_params = object()

		output = StringIO()
		with redirect_stdout(output):
			result = generator.generate("Question", ["Evidence"])

		generator.model.generate.assert_called_once_with(
			[{"prompt_token_ids": [10, 11]}],
			generator.sampling_params,
			use_tqdm=False,
		)
		generator.tokenizer.encode.assert_called_once_with("formatted prompt")
		self.assertEqual(result.answer, "Local answer")
		self.assertIn("Evidence", result.augmented_prompt)
		self.assertEqual(output.getvalue(), "LLM input prompt: 2 tokens\n")

	def test_raises_when_vllm_returns_no_output(self) -> None:
		generator = object.__new__(RAGGenerator)
		generator.config = RAGConfig()
		generator.tokenizer = Mock()
		generator.tokenizer.chat_template = None
		generator.tokenizer.encode.return_value = [10]
		generator.model = Mock()
		generator.model.generate.return_value = []
		generator.sampling_params = object()

		with redirect_stdout(StringIO()), self.assertRaisesRegex(
			RuntimeError,
			"empty answer",
		):
			generator.generate("Question", [])

	def test_rejects_non_positive_max_input_tokens(self) -> None:
		with self.assertRaisesRegex(ValueError, "max_input_tokens must be at least 1"):
			RAGGenerator(RAGConfig(max_input_tokens=0))

	def test_rejects_non_positive_max_model_len(self) -> None:
		with self.assertRaisesRegex(ValueError, "max_model_len must be at least 1"):
			RAGGenerator(RAGConfig(max_model_len=0))

	def test_rejects_non_positive_max_num_seqs(self) -> None:
		with self.assertRaisesRegex(ValueError, "max_num_seqs must be at least 1"):
			RAGGenerator(RAGConfig(max_num_seqs=0))

	def test_rejects_gpu_memory_utilization_outside_vllm_range(self) -> None:
		for value in (0, 1.01):
			with self.subTest(value=value), self.assertRaisesRegex(
				ValueError,
				"gpu_memory_utilization must be greater than 0 and at most 1",
			):
				RAGGenerator(RAGConfig(gpu_memory_utilization=value))


if __name__ == "__main__":
	unittest.main()
