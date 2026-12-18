import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from src.dataloader import search_papers as search_papers_module
from src.dataloader.search_papers import (
	_add_citation_info,
	_add_corpus_id_info,
	_search_arxiv,
	build_arxiv_corpus_id_records,
	build_and_save_arxiv_results_from_jsonl,
	build_and_save_default_arxiv_results,
	download_selected_papers,
	main,
	search_transformed_queries_on_arxiv,
	transform_queries_with_llm,
)
from src.dataloader import transform_queries as transform_queries_cli


class QueryTransformationTests(unittest.TestCase):
	def setUp(self):
		search_papers_module._load_vllm_model.cache_clear()

	def test_removes_double_quotes_from_transformed_query(self):
		vllm = ModuleType("vllm")
		vllm.LLM = Mock()
		vllm.SamplingParams = Mock()
		tokenizer = vllm.LLM.return_value.get_tokenizer.return_value
		tokenizer.encode.return_value = [1, 2, 3]
		vllm.LLM.return_value.generate.return_value = [
			SimpleNamespace(
				outputs=[SimpleNamespace(text='"Advanced feature selection"')]
			)
		]

		with patch.dict(sys.modules, {"vllm": vllm}):
			result = transform_queries_with_llm("detailed question")

		self.assertEqual(result, "Advanced feature selection")

	def test_uses_unquantized_vllm_and_enforces_word_limit(self):
		vllm = ModuleType("vllm")
		vllm.LLM = Mock()
		vllm.SamplingParams = Mock()
		tokenizer = vllm.LLM.return_value.get_tokenizer.return_value
		tokenizer.encode.return_value = [1, 2, 3]
		vllm.LLM.return_value.generate.return_value = [
			SimpleNamespace(
				outputs=[
					SimpleNamespace(
						text="one two three four five six seven eight nine ten eleven"
					)
				]
			)
		]

		with patch.dict(sys.modules, {"vllm": vllm}):
			result = transform_queries_with_llm(
				"detailed question",
				model_name="awq-model",
				max_words=10,
				max_new_tokens=24,
				temperature=0.25,
				max_model_len=8192,
				max_num_seqs=4,
				gpu_memory_utilization=0.65,
			)

		vllm.LLM.assert_called_once_with(
			model="awq-model",
			max_model_len=8192,
			max_num_seqs=4,
			gpu_memory_utilization=0.65,
		)
		vllm.SamplingParams.assert_called_once_with(temperature=0.25, max_tokens=24)
		vllm.LLM.return_value.generate.assert_called_once_with(
			[{"prompt_token_ids": [1, 2, 3]}],
			vllm.SamplingParams.return_value,
			use_tqdm=False,
		)
		self.assertEqual(result, "one two three four five six seven eight nine ten")


class ArxivSearchTests(unittest.TestCase):
	@patch("src.dataloader.search_papers.arxiv.Client")
	@patch("src.dataloader.search_papers.arxiv.Search")
	def test_normalizes_arxiv_library_results(self, create_search, create_client):
		paper = type(
			"Paper",
			(),
			{
				"entry_id": "http://arxiv.org/abs/2301.01234v2",
				"title": " A paper ",
				"summary": " An abstract ",
				"published": datetime(2023, 1, 3, tzinfo=timezone.utc),
				"authors": [type("Author", (), {"name": "Author"})()],
			},
		)()
		create_client.return_value.results.return_value = [paper]

		papers = _search_arxiv("research query")

		self.assertEqual(
			papers,
			[
				{
					"id": "http://arxiv.org/abs/2301.01234v2",
					"title": "A paper",
					"abstract": "An abstract",
					"published": "2023-01-03T00:00:00Z",
					"authors": ["Author"],
				}
			],
		)
		create_search.assert_called_once_with(query="all:research query", max_results=5)
		create_client.assert_called_once_with(num_retries=3, delay_seconds=1.0)
		create_client.return_value.results.assert_called_once_with(
			create_search.return_value
		)

	@patch("src.dataloader.search_papers.arxiv.Client")
	@patch("src.dataloader.search_papers.arxiv.Search")
	def test_passes_retry_settings_to_arxiv_client(self, create_search, create_client):
		_search_arxiv(
			"research query",
			max_retries=4,
			backoff_base=2.0,
		)

		create_client.assert_called_once_with(num_retries=4, delay_seconds=2.0)

	def test_searches_transformed_query_jsonl_and_keeps_question_mapping(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			queries_path = Path(temp_dir) / "queries.jsonl"
			output_path = Path(temp_dir) / "papers.jsonl"
			queries_path.write_text(
				"\n".join(
					[
						json.dumps(
							{"question": "first question", "transformed_query": "shared query"}
						),
						json.dumps(
							{"question": "second question", "transformed_query": "shared query"}
						),
					]
				)
				+ "\n",
				encoding="utf-8",
			)

			with patch(
				"src.dataloader.search_papers.search_transformed_queries_on_arxiv",
				return_value={
					"arxiv_results": {
						"shared query": [
							{
								"id": "https://arxiv.org/abs/2301.01234",
								"corpusId": 123,
							}
						]
					}
				},
			) as search:
				result_path = build_and_save_arxiv_results_from_jsonl(
					queries_path,
					output_path,
					arxiv_max_results=4,
				)

			records = [
				json.loads(line)
				for line in result_path.read_text(encoding="utf-8").splitlines()
			]

		search.assert_called_once_with(
			"shared query",
			arxiv_max_results=4,
			include_citations=False,
			original_query="first question",
			include_corpus_ids=True,
		)
		self.assertEqual(
			[
				(row["question"], row["question_index"], row["transformed_query"])
				for row in records
			],
			[
				("first question", 1, "shared query"),
				("second question", 2, "shared query"),
			],
		)

	def test_search_cli_accepts_transformed_query_jsonl(self):
		with patch(
			"src.dataloader.search_papers.build_and_save_arxiv_results_from_jsonl",
			return_value=Path("papers.jsonl"),
		) as build:
			main(
				[
					"--queries",
					"queries.jsonl",
					"--output",
					"papers.jsonl",
					"--arxiv-max-results",
					"7",
				]
			)

		build.assert_called_once_with(
			Path("queries.jsonl"),
			Path("papers.jsonl"),
			arxiv_max_results=7,
		)


class QueryTransformationCliTests(unittest.TestCase):
	def test_writes_question_and_transformed_query_jsonl(self):
		with tempfile.TemporaryDirectory() as temp_dir:
			questions_path = Path(temp_dir) / "questions.jsonl"
			output_path = Path(temp_dir) / "transformed.jsonl"
			questions_path.write_text(
				json.dumps({"question": "Detailed question"}) + "\n",
				encoding="utf-8",
			)

			with patch.object(
				transform_queries_cli,
				"transform_queries_with_llm",
				return_value="concise query",
			) as transform:
				transform_queries_cli.main(
					[
						"--questions",
						str(questions_path),
						"--output",
						str(output_path),
						"--model-name",
						"test-model",
					]
				)

			transform.assert_called_once_with(
				"Detailed question",
				model_name="test-model",
				max_new_tokens=32,
				temperature=0.0,
				max_model_len=None,
				max_num_seqs=None,
			)
			self.assertEqual(
				json.loads(output_path.read_text(encoding="utf-8")),
				{
					"question": "Detailed question",
					"question_index": 1,
					"transformed_query": "concise query",
				},
			)


class ArxivCorpusIdResolutionTests(unittest.TestCase):
	@patch("src.dataloader.search_papers.get_corpus_id_from_arxiv")
	@patch("src.dataloader.search_papers._search_arxiv")
	def test_can_skip_corpus_id_resolution(self, search_arxiv, get_corpus_id):
		paper = {
			"id": "http://arxiv.org/abs/2301.01234v1",
			"title": "A paper",
			"abstract": "An abstract",
		}
		search_arxiv.return_value = [paper]

		with tempfile.TemporaryDirectory() as temp_dir:
			output_path = build_and_save_default_arxiv_results(
				"research query",
				output_dir=temp_dir,
				include_citations=False,
				include_corpus_ids=False,
			)
			records = [
				json.loads(line)
				for line in output_path.read_text(encoding="utf-8").splitlines()
			]

		self.assertEqual(len(records), 1)
		self.assertEqual(records[0]["paper"], paper)
		get_corpus_id.assert_not_called()

	@patch("src.dataloader.search_papers._search_arxiv")
	def test_citations_require_corpus_id_resolution(self, search_arxiv):
		with self.assertRaisesRegex(ValueError, "include_citations requires include_corpus_ids"):
			search_transformed_queries_on_arxiv(
				"research query",
				include_corpus_ids=False,
			)
		search_arxiv.assert_not_called()


class DownloadSelectedPapersTests(unittest.TestCase):
	@patch("src.dataloader.search_papers.requests.get")
	def test_returns_unique_pdf_bytes_without_writing_files(self, get):
		response = get.return_value.__enter__.return_value
		response.status_code = 200
		response.iter_content.return_value = [b"%PDF-1.7", b"paper bytes"]

		with tempfile.TemporaryDirectory() as temp_dir:
			module_file = (
				Path(temp_dir)
				/ "project"
				/ "src"
				/ "dataloader"
				/ "search_papers.py"
			)
			module_file.parent.mkdir(parents=True)
			with patch("src.dataloader.search_papers.__file__", str(module_file)):
				pdf_contents = download_selected_papers(
					[
						"https://arxiv.org/abs/2301.01234v2",
						"https://arxiv.org/pdf/2301.01234v2.pdf",
					]
				)

			expected_directory = (
				Path(temp_dir)
				/ "project"
				/ "data"
				/ "selected_papers"
			)
			self.assertEqual(pdf_contents, [b"%PDF-1.7paper bytes"])
			self.assertFalse(expected_directory.exists())

		get.assert_called_once_with(
			"https://arxiv.org/pdf/2301.01234v2",
			stream=True,
			timeout=(10, 120),
		)

	@patch("src.dataloader.search_papers.requests.get")
	def test_skips_404_and_returns_bytes_for_following_urls(self, get):
		not_found = MagicMock()
		not_found.status_code = 404
		not_found.__enter__.return_value = not_found
		success = MagicMock()
		success.status_code = 200
		success.__enter__.return_value = success
		success.iter_content.return_value = [b"%PDF-1.7", b"available paper"]
		get.side_effect = [not_found, success]

		pdf_contents = download_selected_papers(
			[
				"https://arxiv.org/abs/2301.00001",
				"https://arxiv.org/abs/2301.00002",
			]
		)

		self.assertEqual(pdf_contents, [b"%PDF-1.7available paper"])
		self.assertEqual(get.call_count, 2)
		not_found.raise_for_status.assert_not_called()
		success.raise_for_status.assert_called_once()

	@patch("src.dataloader.search_papers.requests.get")
	def test_rejects_non_arxiv_urls_without_requesting_them(self, get):
		with self.assertRaisesRegex(ValueError, "Invalid arXiv URL"):
			download_selected_papers(["https://example.test/abs/2301.01234"])
		get.assert_not_called()

	@patch("src.dataloader.search_papers.requests.get")
	def test_rejects_non_pdf_response(self, get):
		response = get.return_value.__enter__.return_value
		response.status_code = 200
		response.iter_content.return_value = [b"<html>not a PDF</html>"]

		with self.assertRaisesRegex(ValueError, "is not a PDF"):
			download_selected_papers(["https://arxiv.org/abs/2301.01234"])


class AddCitationInfoTests(unittest.TestCase):
	@patch("src.dataloader.search_papers.get_paper_info")
	@patch("src.dataloader.search_papers.time.sleep")
	def test_fetches_citations_using_resolved_corpus_id(self, sleep, get_paper_info):
		papers = [
			{"id": "https://arxiv.org/abs/2301.01234v2", "corpusId": 123},
			{"id": "https://arxiv.org/abs/2301.01234v1", "corpusId": 123},
		]
		results = {"query": papers}
		citations = [{"corpusId": 456, "abstract": "A cited paper"}]
		get_paper_info.return_value = {"citations": citations}

		_add_citation_info(results)

		get_paper_info.assert_called_once_with(
			123,
			fields=["citations.corpusId", "citations.abstract"],
		)
		sleep.assert_not_called()
		self.assertEqual(papers[0]["citations"], citations)
		self.assertEqual(papers[1]["citations"], citations)

	@patch("src.dataloader.search_papers.time.sleep")
	@patch("src.dataloader.search_papers.get_paper_info")
	def test_waits_between_distinct_citation_requests(self, get_paper_info, sleep):
		papers = [{"corpusId": 123}, {"corpusId": 456}, {"corpusId": 123}]
		get_paper_info.side_effect = [
			{"citations": []},
			{"citations": []},
		]

		_add_citation_info({"query": papers})

		sleep.assert_called_once_with(1.0)
		self.assertEqual(get_paper_info.call_count, 2)


class AddCorpusIdInfoTests(unittest.TestCase):
	@patch(
		"src.dataloader.search_papers.get_corpus_id_from_arxiv",
		return_value=[123, 456],
	)
	def test_resolves_unique_arxiv_ids_and_attaches_corpus_ids(self, get_corpus_ids):
		first_version = {"id": "https://arxiv.org/abs/2301.01234v2"}
		second_version = {"id": "https://arxiv.org/abs/2301.01234v1"}
		another_paper = {"id": "https://arxiv.org/abs/2302.00001"}
		results = {"query": [first_version, second_version, another_paper]}

		_add_corpus_id_info(results)

		get_corpus_ids.assert_called_once_with(["2301.01234", "2302.00001"])
		self.assertEqual(
			[paper["corpusId"] for paper in results["query"]],
			[123, 123, 456],
		)

	@patch(
		"src.dataloader.search_papers.get_corpus_id_from_arxiv",
		return_value=[123, None],
	)
	def test_removes_papers_without_a_corpus_id(self, get_corpus_ids):
		resolved_paper = {"id": "https://arxiv.org/abs/2301.01234"}
		unresolved_paper = {"id": "https://arxiv.org/abs/2302.00001"}
		results = {"query": [resolved_paper, unresolved_paper]}

		_add_corpus_id_info(results)

		self.assertEqual(results["query"], [{"id": resolved_paper["id"], "corpusId": 123}])
		get_corpus_ids.assert_called_once_with(["2301.01234", "2302.00001"])

	@patch(
		"src.dataloader.search_papers.get_corpus_id_from_arxiv",
		return_value=[123, None],
	)
	@patch("src.dataloader.search_papers._search_arxiv")
	def test_corpus_id_records_omit_papers_without_a_corpus_id(
		self,
		search_arxiv,
		get_corpus_ids,
	):
		search_arxiv.return_value = [
			{"id": "https://arxiv.org/abs/2301.01234v2"},
			{"id": "https://arxiv.org/abs/2302.00001"},
		]

		records = build_arxiv_corpus_id_records("research query")

		self.assertEqual(records, [{"query": "research query", "corpusId": 123}])
		get_corpus_ids.assert_called_once_with(["2301.01234", "2302.00001"])


if __name__ == "__main__":
	unittest.main()
