import sys
import tempfile
from threading import Barrier
import unittest
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch
import src.generate_previous as generate_previous


class GeneratePreviousPdfTests(unittest.TestCase):
	def test_processes_grobid_papers_concurrently_in_configured_batches(self):
		papers = [
			{"arxiv_id": "2301.01234", "title": "First paper"},
			{"arxiv_id": "2301.01235", "title": "Second paper"},
		]
		both_started = Barrier(2)

		def process_pdf(pdf_bytes, filename, *_paths):
			both_started.wait(timeout=3)
			return f"{Path(filename).stem} body"

		with tempfile.TemporaryDirectory() as directory:
			module_file = Path(directory) / "src" / "generate_previous.py"
			with (
				patch.object(generate_previous, "__file__", str(module_file)),
				patch.object(
					generate_previous,
					"download_selected_papers",
					side_effect=[[b"%PDF-1.7 first"], [b"%PDF-1.7 second"]],
				),
				patch.object(
					generate_previous,
					"clean_pdf_bytes",
					side_effect=process_pdf,
				),
			):
				result = generate_previous._retrieve_paper_full_texts(
					papers,
					generate_previous.GrobidConfig(batch_size=2),
				)

		self.assertEqual(
			result,
			{
				"2301.01234": "2301.01234 body",
				"2301.01235": "2301.01235 body",
			},
		)

	def test_downloads_selected_arxiv_pdf_and_extracts_text_with_grobid(self):
		papers = [
			{"arxiv_id": "2301.01234", "title": "A paper"},
		]
		config = generate_previous.GrobidConfig(base_url="http://localhost:8070")
		with tempfile.TemporaryDirectory() as directory:
			module_file = Path(directory) / "src" / "generate_previous.py"
			with (
				patch.object(generate_previous, "__file__", str(module_file)),
				patch.object(
					generate_previous,
					"download_selected_papers",
					return_value=[b"%PDF-1.7 paper"],
				) as download,
				patch.object(
					generate_previous,
					"clean_pdf_bytes",
					return_value="Extracted paper body.",
				) as clean_pdf,
			):
				result = generate_previous._retrieve_paper_full_texts(
					papers,
					config,
					verbose=True,
				)

			output_dir = Path(directory) / "data" / "selected_papers"

		download.assert_called_once_with(["https://arxiv.org/abs/2301.01234"])
		clean_pdf.assert_called_once_with(
			b"%PDF-1.7 paper",
			"2301.01234.pdf",
			output_dir / "tei" / "2301.01234.tei.xml",
			output_dir / "text" / "2301.01234.txt",
			config,
		)
		self.assertEqual(result, {"2301.01234": "Extracted paper body."})

	def test_reuses_saved_extracted_text_without_downloading_or_running_grobid(self):
		papers = [
			{"arxiv_id": "2301.01234", "title": "A paper"},
		]
		with tempfile.TemporaryDirectory() as directory:
			module_file = Path(directory) / "src" / "generate_previous.py"
			text_path = Path(directory) / "data" / "selected_papers" / "text" / "2301.01234.txt"
			text_path.parent.mkdir(parents=True)
			text_path.write_text("Previously extracted paper body.", encoding="utf-8")
			with (
				patch.object(generate_previous, "__file__", str(module_file)),
				patch.object(generate_previous, "download_selected_papers") as download,
				patch.object(generate_previous, "clean_pdf_bytes") as clean_pdf,
			):
				result = generate_previous._retrieve_paper_full_texts(
					papers,
					generate_previous.GrobidConfig(),
				)

		download.assert_not_called()
		clean_pdf.assert_not_called()
		self.assertEqual(result, {"2301.01234": "Previously extracted paper body."})

	def test_skips_empty_grobid_result_and_keeps_later_papers(self):
		papers = [
			{"arxiv_id": "2301.01234", "title": "First paper"},
			{"arxiv_id": "2301.01235", "title": "Second paper"},
		]
		with tempfile.TemporaryDirectory() as directory:
			module_file = Path(directory) / "src" / "generate_previous.py"
			with (
				patch.object(generate_previous, "__file__", str(module_file)),
				patch.object(
					generate_previous,
					"download_selected_papers",
					side_effect=[[b"%PDF-1.7 first"], [b"%PDF-1.7 second"]],
				) as download,
				patch.object(
					generate_previous,
					"clean_pdf_bytes",
					side_effect=[
						"",
						"Second paper body.",
					],
				) as clean_pdf,
			):
				result = generate_previous._retrieve_paper_full_texts(
					papers,
					generate_previous.GrobidConfig(),
				)

		self.assertEqual(
			[call.args[0] for call in download.call_args_list],
			[
				["https://arxiv.org/abs/2301.01234"],
				["https://arxiv.org/abs/2301.01235"],
			],
		)
		self.assertEqual(clean_pdf.call_count, 2)
		self.assertEqual(result, {"2301.01235": "Second paper body."})

	def test_skips_empty_grobid_result_and_keeps_later_papers_after_timeout(self):
		papers = [
			{"arxiv_id": "2301.01234", "title": "First paper"},
			{"arxiv_id": "2301.01235", "title": "Second paper"},
		]
		with tempfile.TemporaryDirectory() as directory:
			module_file = Path(directory) / "src" / "generate_previous.py"
			with (
				patch.object(generate_previous, "__file__", str(module_file)),
				patch.object(
					generate_previous,
					"download_selected_papers",
					side_effect=[[b"%PDF-1.7 first"], [b"%PDF-1.7 second"]],
				),
				patch.object(
					generate_previous,
					"clean_pdf_bytes",
					side_effect=[
						"",
						"Second paper body.",
					],
				) as clean_pdf,
			):
				result = generate_previous._retrieve_paper_full_texts(
					papers,
					generate_previous.GrobidConfig(),
				)

		self.assertEqual(clean_pdf.call_count, 2)
		self.assertEqual(result, {"2301.01235": "Second paper body."})

	def test_main_uses_grobid_text_without_requiring_semantic_scholar_corpus_id(self):
		args = Namespace(
			batch_size=1,
			checkpoint=Path("snap"),
			quantization="none",
			questions=Path("questions.jsonl"),
			papers=Path("papers.jsonl"),
			top_k=1,
			verbose=False,
			skip_search=False,
			model_name="query-model",
			max_new_tokens=48,
			temperature=0.35,
			max_model_len=8192,
			max_num_seqs=4,
			gpu_memory_utilization=0.65,
			arxiv_max_results=1,
			max_input_tokens=None,
			grobid_url="http://localhost:8070",
			grobid_timeout=180,
			grobid_retries=3,
			generation_output=Path("answers.jsonl"),
			similarity_output=Path("similarities.jsonl"),
		)
		model = Mock(embedding_dim=2, checkpoint_epoch=1)
		model_module = ModuleType("src.model")
		model_module.AcademicEmbeddingModel = Mock()
		model_module.AcademicEmbeddingModel.from_checkpoint.return_value = model
		paper = {
			"paper": {
				"id": "https://arxiv.org/abs/2301.01234",
				"title": "A paper",
			}
		}
		ranking = {
			"results": [
				{
					"rank": 1,
					"arxiv_id": "2301.01234",
					"title": "A paper",
					"cosine_similarity": 0.9,
				}
			]
		}

		with (
			patch.object(generate_previous, "parse_args", return_value=args),
			patch.object(
				generate_previous,
				"load_queries_from_jsonl",
				return_value=["question"],
			),
			patch.object(
				generate_previous,
				"transform_queries_with_llm",
				return_value="query",
			) as transform_query,
			patch.object(
				generate_previous,
				"build_and_save_default_arxiv_results",
				return_value=args.papers,
			),
			patch.object(generate_previous, "load_papers", return_value=[paper]),
			patch.object(generate_previous, "get_abstract", return_value=["abstract"]),
			patch.object(
				generate_previous,
				"rank_papers_by_abstract_similarity",
				return_value=[ranking],
			),
			patch.object(
				generate_previous,
				"_retrieve_paper_full_texts",
				return_value={"2301.01234": "GROBID body text."},
			) as retrieve_text,
			patch.object(
				generate_previous,
				"generate_response",
				return_value=Mock(answer="answer"),
			) as generate,
			patch.object(generate_previous, "save_similarity_results"),
			patch.dict(sys.modules, {"src.model": model_module}),
		):
			generate_previous.main()

		self.assertEqual(
			retrieve_text.call_args.args[0],
			[ranking["results"][0]],
		)
		self.assertEqual(
			retrieve_text.call_args.args[1],
			generate_previous.GrobidConfig(
				base_url="http://localhost:8070",
				timeout_sec=180,
				retries=3,
			),
		)
		self.assertEqual(
			generate.call_args.args[1],
			[{"text": "GROBID body text.", "source": "A paper"}],
		)
		self.assertEqual(transform_query.call_args.kwargs["model_name"], "query-model")
		self.assertEqual(transform_query.call_args.kwargs["temperature"], 0.35)
		self.assertEqual(transform_query.call_args.kwargs["max_new_tokens"], 48)
		self.assertEqual(transform_query.call_args.kwargs["max_model_len"], 8192)
		self.assertEqual(transform_query.call_args.kwargs["max_num_seqs"], 4)
		self.assertEqual(
			transform_query.call_args.kwargs["gpu_memory_utilization"],
			0.65,
		)
		self.assertEqual(
			generate.call_args.kwargs["config"],
			generate_previous.RAGConfig(
				model_name="query-model",
				temperature=0.35,
				max_new_tokens=48,
				max_model_len=8192,
				max_num_seqs=4,
				gpu_memory_utilization=0.65,
			),
		)

	def test_cli_accepts_grobid_batch_size(self):
		with patch.object(
			sys,
			"argv",
			[
				"generate_previous.py",
				"--grobid-batch-size",
				"4",
				"--overwrite-output",
			],
		):
			args = generate_previous.parse_args()

		self.assertEqual(args.grobid_batch_size, 4)
		self.assertTrue(args.overwrite_output)


if __name__ == "__main__":
	unittest.main()
