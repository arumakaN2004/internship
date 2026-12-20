import gzip
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import requests

from src.dataloader.get_from_S2 import (
	_create_session_with_backoff,
	_save_s2orc_cache,
	_scan_s2orc_shard,
	get_abstract,
	get_corpus_id_from_arxiv,
	get_paper_info,
	get_papers_full_text,
	get_papers_info,
	get_reference_corpus_ids,
	search_paper_snippets,
)


def _mock_session(create_session):
	session = MagicMock()
	session.__enter__.return_value = session
	create_session.return_value = session
	return session


class GetPaperInfoTests(unittest.TestCase):
	def setUp(self):
		self.cache_dir = tempfile.TemporaryDirectory()
		self.addCleanup(self.cache_dir.cleanup)
		self.cache_path_patch = patch(
			"src.dataloader.get_from_S2._S2ORC_CACHE_PATH",
			Path(self.cache_dir.name) / "S2ORC_dataset.duckdb",
		)
		self.cache_path_patch.start()
		self.addCleanup(self.cache_path_patch.stop)

		self.executor_patch = patch(
			"src.dataloader.get_from_S2.ProcessPoolExecutor",
			ThreadPoolExecutor,
		)
		self.executor_patch.start()
		self.addCleanup(self.executor_patch.stop)

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_fetches_paper_info_in_batches_of_500(self, create_session):
		session = _mock_session(create_session)
		get = session.get
		paper_ids = list(range(1, 502))
		first_response = Mock()
		first_response.json.return_value = [
			{"corpusId": paper_id} for paper_id in paper_ids[:500]
		]
		second_response = Mock()
		second_response.json.return_value = [{"corpusId": 501}]
		get.side_effect = [first_response, second_response]

		result = get_papers_info(paper_ids, fields=["title", "year"], api_key="test-key")

		self.assertEqual(len(result), 501)
		self.assertEqual(result[0], {"corpusId": 1})
		self.assertEqual(result[-1], {"corpusId": 501})
		self.assertEqual(get.call_count, 2)
		self.assertEqual(
			get.call_args_list[0].kwargs["json"],
			{"ids": [f"CorpusId:{paper_id}" for paper_id in paper_ids[:500]]},
		)
		self.assertEqual(
			get.call_args_list[1].kwargs["json"],
			{"ids": ["CorpusId:501"]},
		)
		self.assertEqual(
			get.call_args_list[0].kwargs["params"],
			{"fields": "title,year"},
		)
		self.assertEqual(
			get.call_args_list[0].kwargs["headers"],
			{"x-api-key": "test-key"},
		)

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_returns_empty_list_without_request_for_no_paper_ids(self, create_session):
		self.assertEqual(get_papers_info([]), [])
		create_session.assert_not_called()

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_uses_configured_batch_size(self, create_session):
		session = _mock_session(create_session)
		responses = []
		for paper_id in range(1, 6):
			response = Mock()
			response.json.return_value = [{"corpusId": paper_id}]
			responses.append(response)
		session.post.side_effect = responses

		result = get_papers_info([1, 2, 3, 4, 5], batch_size=2)

		self.assertEqual(len(result), 5)
		self.assertEqual(
			[call.kwargs["json"]["ids"] for call in session.post.call_args_list],
			[
				["CorpusId:1", "CorpusId:2"],
				["CorpusId:3", "CorpusId:4"],
				["CorpusId:5"],
			],
		)

	def test_rejects_non_positive_batch_size(self):
		with self.assertRaisesRegex(ValueError, "batch_size must be a positive integer"):
			get_papers_info([1], batch_size=0)

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_fetches_corpus_and_arxiv_ids_in_batch(self, create_session):
		session = _mock_session(create_session)
		response = Mock()
		response.json.return_value = [
			{"title": "Corpus"},
			{"title": "First arXiv"},
			{"title": "Second arXiv"},
		]
		session.get.return_value = response

		result = get_papers_info([123, "2301.01234", "ArXiv:2401.00001"])

		self.assertEqual(len(result), 3)
		self.assertEqual(result[0], {"title": "Corpus"})
		self.assertEqual(result[2], {"title": "Second arXiv"})
		self.assertEqual(
			session.get.call_args.kwargs["json"],
			{"ids": ["CorpusId:123", "ArXiv:2301.01234", "ArXiv:2401.00001"]},
		)

	@patch("src.dataloader.get_from_S2.get_papers_info")
	def test_resolves_arxiv_id_to_corpus_id(self, get_info):
		get_info.return_value = [{"corpusId": 123}]

		result = get_corpus_id_from_arxiv("2301.01234")

		self.assertEqual(result, 123)
		get_info.assert_called_once_with(
			["2301.01234"],
			fields=["corpusId"],
			api_key=None,
			max_retries=3,
			backoff_base=1.0,
			backoff_max=30.0,
			verbose=False,
			batch_size=500,
		)

	@patch("src.dataloader.get_from_S2.get_papers_info")
	def test_resolves_multiple_arxiv_ids_in_one_batch(self, get_info):
		get_info.return_value = [{"corpusId": 123}, {"corpusId": "456"}]

		result = get_corpus_id_from_arxiv(
			["2301.01234", "2302.00001"],
			batch_size=17,
		)

		self.assertEqual(result, [123, 456])
		get_info.assert_called_once_with(
			["2301.01234", "2302.00001"],
			fields=["corpusId"],
			api_key=None,
			max_retries=3,
			backoff_base=1.0,
			backoff_max=30.0,
			verbose=False,
			batch_size=17,
		)

	@patch("src.dataloader.get_from_S2.get_papers_info")
	def test_keeps_unresolved_arxiv_ids_aligned_in_batch(self, get_info):
		get_info.return_value = [{"corpusId": 123}, None]

		result = get_corpus_id_from_arxiv(["2301.01234", "2302.00001"])

		self.assertEqual(result, [123, None])

	@patch("src.dataloader.get_from_S2.get_papers_info")
	def test_rejects_missing_corpus_id(self, get_info):
		get_info.return_value = [{"corpusId": None}]

		with self.assertRaisesRegex(ValueError, "valid CorpusId"):
			get_corpus_id_from_arxiv("2301.01234")

	@patch("src.dataloader.get_from_S2.get_papers_info")
	def test_gets_cited_corpus_ids_from_s2ag(self, get_info):
		get_info.return_value = [
			{"references": [{"corpusId": 11}, {"corpusId": "12"}, {"paperId": "skip"}]},
			None,
		]

		result = get_reference_corpus_ids([123, 456], batch_size=41)

		self.assertEqual(result, [[11, 12], None])
		get_info.assert_called_once_with(
			[123, 456],
			fields=["references.corpusId"],
			api_key=None,
			max_retries=3,
			backoff_base=1.0,
			backoff_max=30.0,
			verbose=False,
			batch_size=41,
		)

	@patch("src.dataloader.get_from_S2.get_papers_info")
	def test_gets_s2ag_abstracts(self, get_info):
		get_info.return_value = [{"abstract": "A summary"}, {"abstract": None}]

		result = get_abstract([123, 456], batch_size=42)

		self.assertEqual(result, ["A summary", None])
		get_info.assert_called_once_with(
			[123, 456],
			fields=["abstract"],
			api_key=None,
			max_retries=3,
			backoff_base=1.0,
			backoff_max=30.0,
			verbose=False,
			batch_size=42,
		)

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_skips_abstract_batch_on_http_400_and_continues(self, create_session):
		session = _mock_session(create_session)
		bad_response = Mock(status_code=400, ok=False)
		good_response = Mock(status_code=200)
		good_response.json.return_value = [{"abstract": "Retrieved abstract"}]
		session.post.side_effect = [bad_response, good_response]

		result = get_abstract([123, 456, 789], batch_size=2)

		self.assertEqual(result, [None, None, "Retrieved abstract"])
		self.assertEqual(session.post.call_count, 2)
		bad_response.raise_for_status.assert_not_called()
		self.assertEqual(
			session.post.call_args_list[0].kwargs["json"]["ids"],
			["CorpusId:123", "CorpusId:456"],
		)

	@patch("src.dataloader.get_from_S2.get_papers_info")
	def test_passes_batch_size_through_single_paper_info(self, get_info):
		get_info.return_value = [{"title": "A paper"}]

		result = get_paper_info(123, batch_size=25)

		self.assertEqual(result, {"title": "A paper"})
		self.assertEqual(get_info.call_args.kwargs["batch_size"], 25)

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_fetches_full_text_from_s2orc_dataset(self, create_session):
		session = _mock_session(create_session)
		get = session.get
		metadata_response = Mock()
		metadata_response.json.return_value = {"files": ["https://example.test/shard.gz"]}
		file_response = MagicMock()
		record = {
			"corpusid": 123,
			"title": "A full-text paper",
			"year": 2025,
			"authors": [{"name": "A. Author"}, {"name": "B. Author"}],
			"body": {"text": "Full paper text"},
		}
		file_response.raw = io.BytesIO(
			gzip.compress(json.dumps(record).encode() + b"\n")
		)
		file_response.__enter__.return_value = file_response
		get.side_effect = [metadata_response, file_response]

		output = io.StringIO()
		with redirect_stdout(output):
			result = get_papers_full_text([123], api_key="test-key", verbose=True)

		self.assertEqual(result, {"123": "Full paper text"})
		self.assertIn("Scanning up to 1 S2ORC dataset shard(s).", output.getvalue())
		self.assertIn("Scanning S2ORC shard 1/1.", output.getvalue())
		self.assertIn("Retrieved full text for 1/1 paper(s).", output.getvalue())
		self.assertEqual(
			get.call_args_list[0].args,
			("https://api.semanticscholar.org/datasets/v1/release/latest/dataset/s2orc_v2",),
		)
		self.assertEqual(get.call_args_list[0].kwargs["headers"], {"x-api-key": "test-key"})
		get.assert_any_call(
			"https://example.test/shard.gz",
			stream=True,
			timeout=(10, 120),
		)
		cached_output = io.StringIO()
		with patch(
			"src.dataloader.get_from_S2._create_session_with_backoff"
		) as create_cache_session, redirect_stdout(cached_output):
			cached_result = get_papers_full_text([123], verbose=True)
		self.assertEqual(cached_result, result)
		self.assertIn("from the DuckDB cache.", cached_output.getvalue())
		create_cache_session.assert_not_called()

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_fetches_only_uncached_full_texts(self, create_session):
		session = _mock_session(create_session)
		metadata_response = Mock()
		metadata_response.json.return_value = {
			"files": ["https://example.test/shard.gz"]
		}
		file_response = MagicMock()
		records = [
			{"corpusid": 123, "body": {"text": "Cached full text"}},
			{"corpusid": 456, "body": {"text": "New full text"}},
		]
		payload = b"".join(
			json.dumps(record).encode() + b"\n" for record in records
		)
		file_response.raw = io.BytesIO(gzip.compress(payload))
		file_response.__enter__.return_value = file_response
		session.get.side_effect = [metadata_response, file_response]

		_save_s2orc_cache({"123": "Cached full text"})
		with patch(
			"src.dataloader.get_from_S2._scan_s2orc_shard",
			wraps=_scan_s2orc_shard,
		) as scan_shard:
			result = get_papers_full_text([123, 456], api_key="test-key")

		self.assertEqual(
			result,
			{"123": "Cached full text", "456": "New full text"},
		)
		self.assertEqual(create_session.call_count, 2)
		self.assertEqual(scan_shard.call_args.args[1], {"456"})

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_fetches_multiple_full_texts_in_one_shard_scan(self, create_session):
		session = _mock_session(create_session)
		get = session.get
		metadata_response = Mock()
		metadata_response.json.return_value = {"files": ["https://example.test/shard.gz"]}
		file_response = MagicMock()
		records = [
			{"corpusid": 123, "body": {"text": "First full text"}},
			{"corpusid": 456, "body": {"text": "Second full text"}},
		]
		compressed_records = b"".join(
			json.dumps(record).encode() + b"\n" for record in records
		)
		file_response.raw = io.BytesIO(gzip.compress(compressed_records))
		file_response.__enter__.return_value = file_response
		get.side_effect = [metadata_response, file_response]
		result = get_papers_full_text([123, 456], api_key="test-key")

		self.assertEqual(
			result,
			{"123": "First full text", "456": "Second full text"},
		)
		self.assertEqual(get.call_count, 2)

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_does_not_parse_body_for_unrequested_records(self, create_session):
		session = _mock_session(create_session)
		file_response = MagicMock()
		records = [
			{"corpusid": 999, "body": {}},
			{"corpusid": 123, "body": {"text": "Requested full text"}},
		]
		payload = b"".join(
			json.dumps(record).encode() + b"\n" for record in records
		)
		file_response.raw = io.BytesIO(gzip.compress(payload))
		file_response.__enter__.return_value = file_response
		session.get.return_value = file_response

		result = _scan_s2orc_shard(
			"https://example.test/shard.gz",
			{"123"},
			1,
			1,
			3,
			1.0,
			30.0,
			False,
		)

		self.assertEqual(result, {"123": "Requested full text"})

	@patch("src.dataloader.get_from_S2.time.sleep")
	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_retries_s2orc_shard_when_gzip_decompression_fails(
		self,
		create_session,
		sleep,
	):
		session = _mock_session(create_session)
		invalid_response = MagicMock()
		invalid_response.raw = io.BytesIO(b"not a gzip frame")
		invalid_response.__enter__.return_value = invalid_response

		valid_response = MagicMock()
		valid_response.raw = io.BytesIO(
			gzip.compress(
				b'{"corpusid":123,"body":{"text":"Recovered full text"}}\n'
			)
		)
		valid_response.__enter__.return_value = valid_response
		session.get.side_effect = [invalid_response, valid_response]

		result = _scan_s2orc_shard(
			"https://example.test/shard.gz",
			{"123"},
			1,
			1,
			3,
			0.25,
			30.0,
			False,
		)

		self.assertEqual(result, {"123": "Recovered full text"})
		self.assertEqual(session.get.call_count, 2)
		sleep.assert_called_once_with(0.25)

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_skips_s2orc_shard_on_http_400(self, create_session):
		session = _mock_session(create_session)
		response = MagicMock()
		response.status_code = 400
		response.__enter__.return_value = response
		session.get.return_value = response

		result = _scan_s2orc_shard(
			"https://example.test/shard.gz",
			{"123"},
			1,
			1,
			3,
			1.0,
			30.0,
			False,
		)

		self.assertEqual(result, {})
		self.assertEqual(session.get.call_count, 1)
		response.raise_for_status.assert_not_called()

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_scans_shards_until_all_requested_texts_are_found(self, create_session):
		session = _mock_session(create_session)
		metadata_response = Mock()
		metadata_response.json.return_value = {
			"files": [
				"https://example.test/first.gz",
				"https://example.test/second.gz",
				"https://example.test/unused.gz",
			]
		}
		shard_records = [
			[{"corpusid": 123, "body": {"text": "First full text"}}],
			[{"corpusid": 456, "body": {"text": "Second full text"}}],
			[{"corpusid": 789, "body": {"text": "Unrequested full text"}}],
		]
		shard_urls = metadata_response.json.return_value["files"]
		shard_responses = {}
		for file_url, records in zip(shard_urls, shard_records):
			payload = b"".join(
				json.dumps(record).encode() + b"\n" for record in records
			)
			response = MagicMock()
			response.raw = io.BytesIO(gzip.compress(payload))
			response.__enter__.return_value = response
			shard_responses[file_url] = response

		def get_response(url, **kwargs):
			if url.endswith("/dataset/s2orc_v2"):
				return metadata_response
			return shard_responses[url]

		session.get.side_effect = get_response

		result = get_papers_full_text([123, 456], api_key="test-key")

		self.assertEqual(
			result,
			{"123": "First full text", "456": "Second full text"},
		)
		requested_shards = {
			call.args[0] for call in session.get.call_args_list[1:]
		}
		self.assertTrue(
			{
				"https://example.test/first.gz",
				"https://example.test/second.gz",
			} <= requested_shards
		)

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_caps_parallel_s2orc_scans_at_eight_workers(self, create_session):
		session = _mock_session(create_session)
		metadata_response = Mock()
		metadata_response.json.return_value = {
			"files": [f"https://example.test/{index}.gz" for index in range(10)]
		}
		record = {"corpusid": 123, "body": {"text": "Full paper text"}}
		payload = gzip.compress(json.dumps(record).encode() + b"\n")

		def get_response(url, **kwargs):
			if url.endswith("/dataset/s2orc_v2"):
				return metadata_response
			response = MagicMock()
			response.raw = io.BytesIO(payload)
			response.__enter__.return_value = response
			return response

		session.get.side_effect = get_response
		with patch(
			"src.dataloader.get_from_S2.ProcessPoolExecutor",
			wraps=ThreadPoolExecutor,
		) as executor:
			result = get_papers_full_text([123], api_key="test-key")

		self.assertEqual(result, {"123": "Full paper text"})
		executor.assert_called_once_with(max_workers=8)

	def test_requires_api_key_for_full_text_dataset(self):
		with patch.dict("os.environ", {}, clear=True):
			with self.assertRaisesRegex(ValueError, "requires SEMANTIC_SCHOLAR_API_KEY"):
				get_papers_full_text([123])

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_fetches_selected_fields_by_arxiv_id(self, create_session):
		session = _mock_session(create_session)
		get = session.get
		response = Mock()
		paper_info = {"citations": [{"paperId": "cited-paper", "abstract": "A summary"}]}
		response.json.return_value = paper_info
		get.return_value = response

		result = get_paper_info("2301.01234", fields=["citations.paperId", "citations.abstract"])

		self.assertEqual(result, paper_info)
		get.assert_called_once_with(
			"https://api.semanticscholar.org/graph/v1/paper/ArXiv:2301.01234",
			headers={},
			params={"fields": "citations.paperId,citations.abstract"},
			timeout=30,
		)

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_fetches_selected_fields_by_corpus_id(self, create_session):
		session = _mock_session(create_session)
		get = session.get
		response = Mock()
		paper_info = {"title": "A paper", "abstract": "A summary"}
		response.json.return_value = paper_info
		get.return_value = response

		result = get_paper_info(" 123 ", fields=["title", "abstract"], api_key="test-key")

		self.assertEqual(result, paper_info)
		get.assert_called_once_with(
			"https://api.semanticscholar.org/graph/v1/paper/CorpusId:123",
			headers={"x-api-key": "test-key"},
			params={"fields": "title,abstract"},
			timeout=30,
		)
		response.raise_for_status.assert_called_once_with()

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_searches_snippets_by_query_with_corpus_ids(self, create_session):
		session = _mock_session(create_session)
		response = Mock()
		snippets = [{"paper": {"corpusId": 123}, "snippet": {"text": "A match"}}]
		response.json.return_value = {"data": snippets, "retrievalVersion": "v1"}
		session.get.return_value = response

		result = search_paper_snippets(
			[123, "CorpusId:456"],
			"neural retrieval",
			api_key="test-key",
			limit=25,
		)

		self.assertEqual(result, snippets)
		session.get.assert_called_once_with(
			"https://api.semanticscholar.org/graph/v1/snippet/search",
			headers={"x-api-key": "test-key"},
			params={
				"query": "neural retrieval",
				"paperIds": "CorpusId:123,CorpusId:456",
				"limit": 25,
			},
			timeout=30,
		)
		response.raise_for_status.assert_called_once_with()

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_returns_no_results_for_empty_corpus_ids(self, create_session):
		result = search_paper_snippets([], "some query")

		self.assertEqual(result, [])
		create_session.assert_not_called()

	def test_rejects_invalid_snippet_search_arguments(self):
		with self.assertRaisesRegex(ValueError, "query must not be empty"):
			search_paper_snippets([123], "  ")
		with self.assertRaisesRegex(ValueError, "decimal CorpusIds"):
			search_paper_snippets(["not-a-corpus-id"], "query")
		with self.assertRaisesRegex(ValueError, "limit must be an integer"):
			search_paper_snippets([123], "query", limit=1001)

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_prints_retrieved_paper_info_when_verbose(self, create_session):
		session = _mock_session(create_session)
		get = session.get
		response = Mock()
		response.json.return_value = {"title": "A cited paper", "year": 2024}
		get.return_value = response
		output = io.StringIO()

		with redirect_stdout(output):
			result = get_paper_info(123, fields=["title", "year"], verbose=True)

		self.assertEqual(result, {"title": "A cited paper", "year": 2024})
		self.assertIn("Retrieved Semantic Scholar paper information for CorpusId:123", output.getvalue())
		self.assertIn("A cited paper", output.getvalue())

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_does_not_print_paper_info_by_default(self, create_session):
		session = _mock_session(create_session)
		get = session.get
		response = Mock()
		response.json.return_value = {"title": "A quiet paper"}
		get.return_value = response
		output = io.StringIO()

		with redirect_stdout(output):
			get_paper_info(123, fields=["title"])

		self.assertEqual(output.getvalue(), "")

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_uses_environment_api_key_and_default_fields(self, create_session):
		session = _mock_session(create_session)
		get = session.get
		response = Mock()
		paper_info = {"references": None}
		response.json.return_value = paper_info
		get.return_value = response

		with patch.dict("os.environ", {"SEMANTIC_SCHOLAR_API_KEY": "env-key"}):
			result = get_paper_info(123)

		self.assertEqual(result, paper_info)
		self.assertEqual(get.call_args.kwargs["headers"], {"x-api-key": "env-key"})
		self.assertEqual(
			get.call_args.kwargs["params"],
			{"fields": "references.paperId,references.title"},
		)

	def test_rejects_empty_corpus_id(self):
		with self.assertRaises(ValueError):
			get_paper_info(" ")

	def test_rejects_empty_fields(self):
		with self.assertRaises(ValueError):
			get_paper_info(123, fields=[])

	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	def test_surfaces_http_errors(self, create_session):
		session = _mock_session(create_session)
		get = session.get
		response = Mock()
		response.raise_for_status.side_effect = requests.HTTPError("rate limited")
		get.return_value = response

		with self.assertRaises(requests.HTTPError):
			get_paper_info(123, max_retries=1)

	def test_creates_session_with_http_adapter_retries(self):
		session = _create_session_with_backoff(
			max_retries=4,
			backoff_base=2,
			backoff_max=5,
		)
		try:
			adapter = session.get_adapter("https://api.semanticscholar.org")
			retry = adapter.max_retries

			self.assertEqual(retry.total, 3)
			self.assertEqual(retry.backoff_factor, 2)
			self.assertEqual(retry.backoff_max, 5)
			self.assertEqual(retry.retry_after_max, 5)
			self.assertEqual(retry.status_forcelist, (429, 500, 502, 503, 504))
			self.assertIsNone(retry.allowed_methods)
			self.assertFalse(retry.raise_on_status)
			self.assertIs(
				adapter,
				session.get_adapter("http://api.semanticscholar.org"),
			)
		finally:
			session.close()


if __name__ == "__main__":
	unittest.main()
