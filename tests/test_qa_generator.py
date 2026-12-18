import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


fake_vllm = types.ModuleType("vllm")
fake_vllm.LLM = Mock()
fake_vllm.SamplingParams = Mock()
with patch.dict(sys.modules, {"vllm": fake_vllm}):
	qa_generator_module = importlib.import_module("src.QA_generator")


class QAGeneratorQuantizationTests(unittest.TestCase):
	def setUp(self):
		fake_vllm.LLM.reset_mock()
		fake_vllm.SamplingParams.reset_mock()
		self.cuda_available = patch.object(
			qa_generator_module.torch.cuda,
			"is_available",
			return_value=False,
		)
		self.cuda_available.start()
		self.addCleanup(self.cuda_available.stop)

	def test_awq_quantization_is_passed_to_vllm(self):
		config = qa_generator_module.QAGenerationConfig(quantization="awq")

		qa_generator_module.QAGenerator(config)

		self.assertEqual(
			fake_vllm.LLM.call_args.kwargs["quantization"],
			"awq",
		)

	def test_quantization_is_omitted_by_default(self):
		config = qa_generator_module.QAGenerationConfig()

		qa_generator_module.QAGenerator(config)

		self.assertNotIn("quantization", fake_vllm.LLM.call_args.kwargs)

	def test_cli_accepts_quantization_method(self):
		with patch.object(
			sys,
			"argv",
			["QA_generator.py", "--quantization", "awq"],
		):
			args = qa_generator_module.parse_args()

		self.assertEqual(args.quantization, "awq")


class QAGeneratorInputLimitTests(unittest.TestCase):
	def make_generator(self, max_input_length):
		generator = qa_generator_module.QAGenerator.__new__(
			qa_generator_module.QAGenerator
		)
		generator.cfg = qa_generator_module.QAGenerationConfig(
			max_input_length=max_input_length,
		)
		generator.tokenizer = Mock()
		generator.tokenizer.encode.side_effect = lambda prompt: list(range(len(prompt)))
		generator.model = Mock()
		generator.model.generate.return_value = [
			types.SimpleNamespace(
				outputs=[
					types.SimpleNamespace(
						text='{"items": [{"question": "Q", "answer": "A"}]}'
					)
				]
			)
		]
		generator.sampling_params = Mock()
		generator.last_prompt = ""
		generator.last_response = ""
		generator._generation_count = 0
		return generator

	def test_batch_skips_over_limit_prompt_and_preserves_result_indexes(self):
		max_input_length = len(
			qa_generator_module.QAGenerator.build_prompt("short", num_questions=1)
		)
		generator = self.make_generator(max_input_length)

		results = generator.generate_for_contexts(["short", "long " * 100, ""])

		generated_prompts = generator.model.generate.call_args.args[0]
		self.assertEqual(len(generated_prompts), 1)
		self.assertTrue(results[0])
		self.assertEqual(results[1:], [[], []])

	def test_single_context_skips_over_limit_prompt(self):
		generator = self.make_generator(max_input_length=1)

		self.assertEqual(generator.generate_for_context("too long"), [])
		generator.model.generate.assert_not_called()

	def test_cli_accepts_max_input_length(self):
		with patch.object(
			sys,
			"argv",
			["QA_generator.py", "--max-input-length", "256"],
		):
			args = qa_generator_module.parse_args()

		self.assertEqual(args.max_input_length, 256)


class QAGeneratorStartChunkTests(unittest.TestCase):
	def test_processing_and_count_start_at_zero_based_chunk(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			input_path = Path(temp_dir) / "nodes.jsonl"
			output_path = Path(temp_dir) / "qa.jsonl"
			input_records = [
				{"node_id": f"node-{index}", "text": f"context-{index}"}
				for index in range(3)
			]
			input_path.write_text(
				"".join(json.dumps(record) + "\n" for record in input_records),
				encoding="utf-8",
			)

			planned_count = qa_generator_module.count_planned_pairs(
				input_path,
				output_path,
				num_questions=1,
				start_chunk=1,
			)
			generator = Mock()
			generator.cfg.num_questions = 1
			generator.generate_for_contexts.side_effect = lambda contexts: [
				[{"question": context, "answer": "answer"}]
				for context in contexts
			]

			generated_count = qa_generator_module.process_nodes(
				input_path,
				output_path,
				generator,
				batch_size=2,
				start_chunk=1,
			)

			output_records = [
				json.loads(line)
				for line in output_path.read_text(encoding="utf-8").splitlines()
			]
			self.assertEqual(planned_count, 2)
			self.assertEqual(generated_count, 2)
			self.assertEqual(
				[record["node_id"] for record in output_records],
				["node-1", "node-2"],
			)

	def test_cli_accepts_start_chunk(self):
		with patch.object(
			sys,
			"argv",
			["QA_generator.py", "--start-chunk", "12"],
		):
			args = qa_generator_module.parse_args()

		self.assertEqual(args.start_chunk, 12)


if __name__ == "__main__":
	unittest.main()
