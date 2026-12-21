import json
import sys
import unittest
from pathlib import Path
from unittest.mock import call, patch

from src.RAG_generator import RAGConfig, RAGResponse
from src.generation_workers import (
	_run_generate_stage,
	transform_queries_in_subprocess,
)


class GenerationWorkerTests(unittest.TestCase):
	def test_transforms_all_queries_in_one_gpu_worker_process(self):
		def run_worker(arguments, *, cwd, check):
			request_path = Path(arguments[arguments.index("--request") + 1])
			response_path = Path(arguments[arguments.index("--response") + 1])
			request = json.loads(request_path.read_text(encoding="utf-8"))
			self.assertEqual(
				request["queries"],
				["first question", "second question"],
			)
			self.assertEqual(arguments[arguments.index("--stage") + 1], "transform")
			response_path.write_text(
				json.dumps([f"formatted: {query}" for query in request["queries"]]),
				encoding="utf-8",
			)
			self.assertEqual(cwd, Path(__file__).resolve().parents[1])
			self.assertTrue(check)

		with patch("src.generation_workers.subprocess.run", side_effect=run_worker) as run:
			result = transform_queries_in_subprocess(
				["first question", "second question"],
				model_name="test-model",
				max_new_tokens=16,
				temperature=0.0,
				max_model_len=None,
				max_num_seqs=None,
				gpu_memory_utilization=None,
			)

		self.assertEqual(
			result,
			["formatted: first question", "formatted: second question"],
		)
		run.assert_called_once()
		self.assertEqual(
			run.call_args.args[0][:3],
			[sys.executable, "-m", "src.generation_workers"],
		)

	def test_generates_all_answers_with_one_llm_instance(self):
		config = RAGConfig(model_name="test-model", max_new_tokens=16)
		jobs = [
			{
				"question": "first question",
				"chunks": [{"text": "first context"}],
				"completion_message": "first complete",
			},
			{
				"question": "second question",
				"chunks": [{"text": "second context"}],
				"completion_message": "second complete",
			},
		]
		response = RAGResponse("answer", "", ())

		with (
			patch("src.RAG_generator.RAGGenerator") as generator_class,
			patch("src.RAG_generator_API.save_response") as save_response,
		):
			generator_class.return_value.generate.return_value = response
			result = _run_generate_stage(
				{
					"config": {
						"model_name": config.model_name,
						"temperature": config.temperature,
						"max_new_tokens": config.max_new_tokens,
						"max_input_tokens": config.max_input_tokens,
						"max_model_len": config.max_model_len,
						"max_num_seqs": config.max_num_seqs,
						"gpu_memory_utilization": config.gpu_memory_utilization,
					},
					"jobs": jobs,
					"output_path": "/tmp/answers.jsonl",
				}
			)

		self.assertEqual(result, {"completed": True})
		generator_class.assert_called_once_with(config)
		self.assertEqual(
			generator_class.return_value.generate.call_args_list,
			[
				call("first question", [{"text": "first context"}]),
				call("second question", [{"text": "second context"}]),
			],
		)
		self.assertEqual(save_response.call_count, 2)


if __name__ == "__main__":
	unittest.main()
