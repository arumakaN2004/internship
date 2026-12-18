import gzip
import json
import logging
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, overload
from urllib.parse import quote, urlsplit

import duckdb
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


_GRAPH_API_URL = "https://api.semanticscholar.org/graph/v1/paper"
_SNIPPET_SEARCH_API_URL = "https://api.semanticscholar.org/graph/v1/snippet/search"
_DATASETS_API_URL = "https://api.semanticscholar.org/datasets/v1"
_FULL_TEXT_DATASET = "s2orc_v2"
_S2ORC_CACHE_PATH = (
	Path(__file__).resolve().parents[2] / "data" / "S2ORC_dataset.parquet"
)
_DEFAULT_FIELDS = "references.paperId,references.title"


def _read_s2orc_cache(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
	with duckdb.connect() as connection:
		result = connection.execute(
			"SELECT * FROM read_parquet(?)",
			[str(path)],
		)
		columns = [column[0] for column in result.description]
		records = [dict(zip(columns, row)) for row in result.fetchall()]
		return columns, records


class OpenAccessPdfUnavailableError(ValueError):
	"""Raised when Semantic Scholar has no open-access PDF for a paper."""


def _create_session_with_backoff(
	*,
	max_retries: int = 5,
	backoff_base: float = 1.0,
	backoff_max: float = 60.0,
) -> requests.Session:
	"""Create a session whose HTTP adapters retry transient failures."""
	if max_retries < 1:
		raise ValueError("max_retries must be at least 1.")
	if backoff_base < 0 or backoff_max < 0:
		raise ValueError("Backoff delays must be non-negative.")

	session = requests.Session()
	retry_strategy = Retry(
		total=max_retries - 1,
		backoff_factor=backoff_base,
		backoff_max=backoff_max,
		retry_after_max=backoff_max,
		status_forcelist=(429, 500, 502, 503, 504),
		allowed_methods=None,
		raise_on_status=False,
	)
	adapter = HTTPAdapter(max_retries=retry_strategy)
	session.mount("https://", adapter)
	session.mount("http://", adapter)
	return session


def _normalize_fields(fields: str | list[str]) -> list[str]:
	if isinstance(fields, str):
		requested_fields = [field.strip() for field in fields.split(",")]
	elif isinstance(fields, list) and all(isinstance(field, str) for field in fields):
		requested_fields = [field.strip() for field in fields]
	else:
		raise ValueError("fields must be a comma-separated string or a list of strings.")
	if not requested_fields or any(not field for field in requested_fields):
		raise ValueError("fields must contain at least one non-empty field name.")
	return requested_fields


def _format_paper_identifier(paper_id: str) -> str:
	if paper_id.lower().startswith("corpusid:"):
		corpus_id = paper_id[len("CorpusId:") :]
		if not corpus_id.isdecimal():
			raise ValueError("CorpusId identifiers must end with a decimal ID.")
		return f"CorpusId:{corpus_id}"
	if paper_id.lower().startswith("arxiv:"):
		arxiv_id = paper_id[len("ArXiv:") :].strip()
		if not arxiv_id:
			raise ValueError("arXiv identifiers must not be empty.")
		return f"ArXiv:{arxiv_id}"
	if paper_id.isdecimal():
		return f"CorpusId:{paper_id}"
	return f"ArXiv:{paper_id}"


def get_papers_info(
	corpus_ids: Iterable[str | int],
	fields: str | list[str] = _DEFAULT_FIELDS,
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
	batch_size: int = 500,
) -> list[dict[str, Any] | None]:
	"""Fetch information for CorpusIds or arXiv IDs in batches."""
	if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
		raise ValueError("batch_size must be a positive integer.")
	paper_ids = []
	for corpus_id in corpus_ids:
		paper_id = str(corpus_id).strip()
		if not paper_id:
			raise ValueError("corpus_ids must not contain empty IDs.")
		paper_ids.append(_format_paper_identifier(paper_id))
	if not paper_ids:
		return []

	requested_fields = _normalize_fields(fields)
	key = api_key or os.getenv("SEMANTIC_SCHOLAR_API_KEY")
	headers = {"x-api-key": key} if key else {}
	paper_info: list[dict[str, Any] | None] = []
	with _create_session_with_backoff(
		max_retries=max_retries,
		backoff_base=backoff_base,
		backoff_max=backoff_max,
	) as session:
		for start in range(0, len(paper_ids), batch_size):
			batch = paper_ids[start : start + batch_size]
			response = session.post(
				f"{_GRAPH_API_URL}/batch",
				headers=headers,
				params={"fields": ",".join(requested_fields)},
				json={"ids": batch},
				timeout=30,
			)
			if not response.ok:
				print("Status:", response.status_code)
				print("Body:", response.text)
			response.raise_for_status()
			data = response.json()
			if not isinstance(data, list) or len(data) != len(batch):
				raise ValueError(
					"Unexpected Semantic Scholar batch response: "
					f"expected {len(batch)} paper entries."
				)
			if any(item is not None and not isinstance(item, dict) for item in data):
				raise ValueError(
					"Unexpected Semantic Scholar batch response: "
					"paper entries must be objects or null."
				)
			paper_info.extend(data)

	if verbose:
		print(f"Retrieved information for {len(paper_info)} paper(s).")
	return paper_info


def get_paper_info(
	corpus_id: str | int,
	fields: str | list[str] = _DEFAULT_FIELDS,
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
	batch_size: int = 500,
) -> dict[str, Any]:
	"""Fetch information for one CorpusId or arXiv ID."""
	paper_infos = get_papers_info(
		[corpus_id],
		fields=fields,
		api_key=api_key,
		max_retries=max_retries,
		backoff_base=backoff_base,
		backoff_max=backoff_max,
		verbose=verbose,
		batch_size=batch_size,
	)
	return paper_infos[0] or {}


def search_paper_snippets(
	corpus_ids: Iterable[str | int],
	query: str,
	api_key: str | None = None,
	*,
	limit: int = 10,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
) -> list[dict[str, Any]]:
	"""Search Semantic Scholar snippets for a query within the given CorpusIds."""
	if not isinstance(query, str) or not query.strip():
		raise ValueError("query must not be empty.")
	if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
		raise ValueError("limit must be an integer between 1 and 1000.")
	if isinstance(corpus_ids, (str, bytes)):
		raise ValueError("corpus_ids must be an iterable of decimal CorpusIds.")

	paper_ids = []
	for corpus_id in corpus_ids:
		if isinstance(corpus_id, bool):
			raise ValueError("corpus_ids must contain only decimal CorpusIds.")
		paper_id = str(corpus_id).strip()
		if paper_id.lower().startswith("corpusid:"):
			paper_id = paper_id[len("CorpusId:") :]
		if not paper_id.isdecimal():
			raise ValueError("corpus_ids must contain only decimal CorpusIds.")
		paper_ids.append(f"CorpusId:{paper_id}")
	if not paper_ids:
		return []

	key = api_key or os.getenv("SEMANTIC_SCHOLAR_API_KEY")
	headers = {"x-api-key": key} if key else {}
	with _create_session_with_backoff(
		max_retries=max_retries,
		backoff_base=backoff_base,
		backoff_max=backoff_max,
	) as session:
		response = session.get(
			_SNIPPET_SEARCH_API_URL,
			headers=headers,
			params={
				"query": query.strip(),
				"paperIds": ",".join(paper_ids),
				"limit": limit,
			},
			timeout=30,
		)
		response.raise_for_status()
		data = response.json()

	if not isinstance(data, dict) or not isinstance(data.get("data"), list):
		raise ValueError("Unexpected Semantic Scholar snippet search response.")
	if any(not isinstance(item, dict) for item in data["data"]):
		raise ValueError("Unexpected Semantic Scholar snippet search response.")
	if verbose:
		print(f"Retrieved {len(data['data'])} Semantic Scholar snippet(s).")
	return data["data"]


def download_paper_pdf(
	corpus_id: str | int,
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
) -> Path:
	"""Download a paper's S2AG open-access PDF to data/search_results."""
	if isinstance(corpus_id, bool) or not str(corpus_id).strip().isdecimal():
		raise ValueError("corpus_id must be a positive decimal CorpusId.")
	corpus_id = int(corpus_id)
	if corpus_id < 1:
		raise ValueError("corpus_id must be a positive decimal CorpusId.")

	paper_info = get_paper_info(
		corpus_id,
		fields=["openAccessPdf"],
		api_key=api_key,
		max_retries=max_retries,
		backoff_base=backoff_base,
		backoff_max=backoff_max,
	)
	open_access_pdf = paper_info.get("openAccessPdf")
	pdf_url = open_access_pdf.get("url") if isinstance(open_access_pdf, dict) else None
	if not isinstance(pdf_url, str) or not pdf_url.strip():
		raise OpenAccessPdfUnavailableError(
			f"S2AG did not provide an open-access PDF URL for CorpusId:{corpus_id}."
		)
	pdf_url = pdf_url.strip()
	parsed_url = urlsplit(pdf_url)
	if parsed_url.scheme != "https" or not parsed_url.netloc:
		raise ValueError(f"S2AG returned an invalid open-access PDF URL for CorpusId:{corpus_id}.")

	output_dir = Path(__file__).resolve().parents[2] / "data" / "search_results"
	output_dir.mkdir(parents=True, exist_ok=True)
	output_path = output_dir / f"{corpus_id}.pdf"
	temporary_path: Path | None = None
	try:
		with tempfile.NamedTemporaryFile(
			mode="wb",
			dir=output_dir,
			prefix=f".{corpus_id}.",
			suffix=".part",
			delete=False,
		) as pdf_file:
			temporary_path = Path(pdf_file.name)
			with _create_session_with_backoff(
				max_retries=max_retries,
				backoff_base=backoff_base,
				backoff_max=backoff_max,
			) as session:
				with session.get(pdf_url, stream=True, timeout=(10, 120)) as response:
					response.raise_for_status()
					pdf_header = bytearray()
					for chunk in response.iter_content(chunk_size=1024 * 1024):
						if chunk:
							if len(pdf_header) < 5:
								pdf_header.extend(chunk[: 5 - len(pdf_header)])
							pdf_file.write(chunk)
		if temporary_path.stat().st_size == 0:
			raise ValueError(f"Downloaded PDF for CorpusId:{corpus_id} is empty.")
		if not pdf_header.startswith(b"%PDF-"):
			raise ValueError(f"Downloaded file for CorpusId:{corpus_id} is not a PDF.")
		os.replace(temporary_path, output_path)
	finally:
		if temporary_path is not None:
			temporary_path.unlink(missing_ok=True)
	return output_path


@overload
def get_corpus_id_from_arxiv(
	arxiv_id: str,
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
	batch_size: int = 500,
) -> int: ...


@overload
def get_corpus_id_from_arxiv(
	arxiv_id: list[str],
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
	batch_size: int = 500,
) -> list[int | None]: ...


def get_corpus_id_from_arxiv(
	arxiv_id: str | list[str],
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
	batch_size: int = 500,
) -> int | list[int | None]:
	"""Resolve an arXiv ID to its Semantic Scholar CorpusId."""
	paper_infos = get_papers_info(
		[arxiv_id] if isinstance(arxiv_id, str) else arxiv_id,
		fields=["corpusId"],
		api_key=api_key,
		max_retries=max_retries,
		backoff_base=backoff_base,
		backoff_max=backoff_max,
		verbose=verbose,
		batch_size=batch_size,
	)
	arxiv_ids = [arxiv_id] if isinstance(arxiv_id, str) else arxiv_id
	if len(paper_infos) != len(arxiv_ids):
		raise ValueError(
			"Unexpected Semantic Scholar response: "
			f"expected {len(arxiv_ids)} paper entries."
		)

	corpus_ids: list[int | None] = []
	for current_arxiv_id, paper_info in zip(arxiv_ids, paper_infos):
		corpus_id = paper_info.get("corpusId") if paper_info is not None else None
		if isinstance(corpus_id, int) and not isinstance(corpus_id, bool):
			corpus_ids.append(corpus_id)
		elif isinstance(corpus_id, str) and corpus_id.isdecimal():
			corpus_ids.append(int(corpus_id))
		elif isinstance(arxiv_id, str):
			raise ValueError(
				"Semantic Scholar did not return a valid CorpusId "
				f"for arXiv:{current_arxiv_id}."
			)
		else:
			corpus_ids.append(None)

	return corpus_ids[0] if isinstance(arxiv_id, str) else corpus_ids


@overload
def get_reference_corpus_ids(
	corpus_id: str | int,
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
	batch_size: int = 500,
) -> list[int] | None: ...


@overload
def get_reference_corpus_ids(
	corpus_id: list[str | int],
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
	batch_size: int = 500,
) -> list[list[int] | None]: ...


def get_reference_corpus_ids(
	corpus_id: str | int | list[str | int],
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
	batch_size: int = 500,
) -> list[int] | None | list[list[int] | None]:
	"""Get cited-paper CorpusIds for one or more papers from S2AG."""
	corpus_ids = [corpus_id] if isinstance(corpus_id, (str, int)) else corpus_id
	paper_infos = get_papers_info(
		corpus_ids,
		fields=["references.corpusId"],
		api_key=api_key,
		max_retries=max_retries,
		backoff_base=backoff_base,
		backoff_max=backoff_max,
		verbose=verbose,
		batch_size=batch_size,
	)
	if len(paper_infos) != len(corpus_ids):
		raise ValueError(
			"Unexpected Semantic Scholar response: "
			f"expected {len(corpus_ids)} paper entries."
		)

	reference_ids_by_paper: list[list[int] | None] = []
	for paper_info in paper_infos:
		if paper_info is None:
			reference_ids_by_paper.append(None)
			continue
		references = paper_info.get("references")
		if references is None:
			reference_ids_by_paper.append([])
			continue
		if not isinstance(references, list):
			raise ValueError("Unexpected Semantic Scholar references response.")
		reference_ids = []
		for reference in references:
			if not isinstance(reference, dict):
				continue
			reference_id = reference.get("corpusId")
			if isinstance(reference_id, int) and not isinstance(reference_id, bool):
				reference_ids.append(reference_id)
			elif isinstance(reference_id, str) and reference_id.isdecimal():
				reference_ids.append(int(reference_id))
		reference_ids_by_paper.append(reference_ids)

	return (
		reference_ids_by_paper[0]
		if isinstance(corpus_id, (str, int))
		else reference_ids_by_paper
	)


@overload
def get_abstract(
	corpus_id: str | int,
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
	batch_size: int = 500,
) -> str | None: ...


@overload
def get_abstract(
	corpus_id: list[str | int],
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
	batch_size: int = 500,
) -> list[str | None]: ...


def get_abstract(
	corpus_id: str | int | list[str | int],
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
	batch_size: int = 500,
) -> str | None | list[str | None]:
	"""Get the S2AG abstract for one or more CorpusIds."""
	corpus_ids = [corpus_id] if isinstance(corpus_id, (str, int)) else corpus_id
	paper_infos = get_papers_info(
		corpus_ids,
		fields=["abstract"],
		api_key=api_key,
		max_retries=max_retries,
		backoff_base=backoff_base,
		backoff_max=backoff_max,
		verbose=verbose,
		batch_size=batch_size,
	)
	if len(paper_infos) != len(corpus_ids):
		raise ValueError(
			"Unexpected Semantic Scholar response: "
			f"expected {len(corpus_ids)} paper entries."
		)
	abstracts: list[str | None] = []
	for paper_info in paper_infos:
		abstract = paper_info.get("abstract") if paper_info is not None else None
		if abstract is not None and not isinstance(abstract, str):
			raise ValueError("Unexpected Semantic Scholar abstract response.")
		abstracts.append(abstract)

	return abstracts[0] if isinstance(corpus_id, (str, int)) else abstracts


def _scan_s2orc_shard(
	file_url: str,
	paper_ids: set[str],
	max_retries: int,
	backoff_base: float,
	backoff_max: float,
) -> dict[str, dict[str, Any]]:
	"""Fetch one S2ORC shard and return records matching requested paper IDs."""
	records: dict[str, dict[str, Any]] = {}
	with _create_session_with_backoff(
		max_retries=max_retries,
		backoff_base=backoff_base,
		backoff_max=backoff_max,
	) as session:
		with session.get(
			file_url,
			stream=True,
			timeout=(10, 120),
		) as file_response:
			file_response.raise_for_status()
			with gzip.GzipFile(fileobj=file_response.raw) as dataset_file:
				for line in dataset_file:
					if not line.strip():
						continue
					record = json.loads(line)
					if not isinstance(record, dict):
						raise ValueError("Unexpected Semantic Scholar dataset record.")
					record_corpus_id = record.get("corpusid", record.get("corpusId"))
					record_id = str(record_corpus_id)
					if record_id in paper_ids:
						records.setdefault(record_id, record)
						if len(records) == len(paper_ids):
							break
	return records


def _extract_s2orc_text(record: dict[str, Any]) -> str | None:
	for field in ("text", "full_text"):
		text = record.get(field)
		if isinstance(text, str):
			return text
	for field in ("body", "content"):
		content = record.get(field)
		if isinstance(content, dict):
			text = content.get("text")
			if isinstance(text, str):
				return text
		elif isinstance(content, str):
			try:
				parsed_content = json.loads(content)
			except json.JSONDecodeError:
				return content
			if isinstance(parsed_content, dict):
				text = parsed_content.get("text")
				if isinstance(text, str):
					return text
	return None


def get_papers_full_text(
	corpus_ids: Iterable[str | int],
	release_id: str = "latest",
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
	fetch_missing: bool = True,
) -> dict[str, str]:
	"""Get multiple papers' full texts, caching them in a Parquet file.

	An existing S2ORC parquet dataset is searched before the Datasets API is used.
	The Datasets API only provides full dataset shards, so this streams shards
	until all requested papers are found, scanning up to four shards in parallel.
	Retrieved records are saved in data/S2ORC_dataset.parquet before their full
	texts are extracted from that file, and the cache is reused on later calls.
	Access requires a Semantic Scholar API key when requested texts are not
	cached. Papers absent from the dataset are omitted from the returned mapping.
	When verbose is enabled, print shard progress, retrieved bibliographic
	metadata, and the full-text retrieval summary.
	Set fetch_missing=False to return cached texts only and warn about
	requested papers that are not in the local cache.
	"""
	paper_ids = {str(corpus_id).strip() for corpus_id in corpus_ids}
	if any(not paper_id.isdecimal() for paper_id in paper_ids):
		raise ValueError("corpus_ids must contain only decimal CorpusIds.")
	if not paper_ids:
		return {}

	release = str(release_id).strip()
	if not release:
		raise ValueError("release_id must not be empty.")

	cached_texts: dict[str, str] = {}
	cached_records: dict[str, str] = {}
	cached_dataset: list[dict[str, Any]] = []
	if _S2ORC_CACHE_PATH.exists():
		columns, cached_dataset = _read_s2orc_cache(_S2ORC_CACHE_PATH)
		column_names = set(columns)
		if "corpusid" not in column_names or not (
			{"text", "full_text", "body", "content", "record_json"}
			& column_names
		):
			raise ValueError(
				"S2ORC parquet cache must contain 'corpusid' and either "
				"a full-text ('text', 'full_text', 'body', or 'content') or "
				"'record_json' column."
			)
		for record in cached_dataset:
			record_id = str(record["corpusid"]).strip()
			if not record_id.isdecimal():
				raise ValueError("S2ORC parquet cache contains an invalid record.")
			if "record_json" in record:
				record_json = record["record_json"]
				if not isinstance(record_json, str):
					raise ValueError("S2ORC parquet cache contains an invalid record.")
				try:
					parsed_record = json.loads(record_json)
				except json.JSONDecodeError as error:
					raise ValueError(
						"S2ORC parquet cache contains an invalid record."
					) from error
				if not isinstance(parsed_record, dict):
					raise ValueError("S2ORC parquet cache contains an invalid record.")
				cached_records[record_id] = record_json
			else:
				text = _extract_s2orc_text(record)
				if text is None:
					raise ValueError("S2ORC parquet cache contains an invalid record.")
				cached_texts[record_id] = text

	full_texts: dict[str, str] = {}
	for record in cached_dataset:
		record_id = str(record["corpusid"]).strip()
		if record_id not in paper_ids:
			continue
		if "record_json" in record:
			parsed_record = json.loads(record["record_json"])
			text = _extract_s2orc_text(parsed_record)
			if not isinstance(text, str):
				raise ValueError(
					f"S2ORC record for CorpusId:{record_id} has no body text."
				)
			full_texts[record_id] = text
		elif record_id in cached_texts:
			full_texts[record_id] = cached_texts[record_id]
	if len(full_texts) == len(paper_ids):
		if verbose:
			print(
				f"Retrieved full text for {len(full_texts)}/{len(paper_ids)} paper(s) "
				"from the S2ORC parquet cache."
			)
		return full_texts

	if not fetch_missing:
		missing_ids = sorted(paper_ids - full_texts.keys())
		logging.warning(
			"Skipping retrieval of uncached S2ORC full text for CorpusId(s): %s.",
			", ".join(missing_ids),
		)
		return full_texts

	key = api_key or os.getenv("SEMANTIC_SCHOLAR_API_KEY")
	if not key:
		raise ValueError(
			"Semantic Scholar Datasets API requires SEMANTIC_SCHOLAR_API_KEY."
		)
	headers = {"x-api-key": key}
	dataset_url = (
		f"{_DATASETS_API_URL}/release/{quote(release, safe='')}"
		f"/dataset/{_FULL_TEXT_DATASET}"
	)
	with _create_session_with_backoff(
		max_retries=max_retries,
		backoff_base=backoff_base,
		backoff_max=backoff_max,
	) as session:
		metadata_response = session.get(dataset_url, headers=headers, timeout=30)
		if not metadata_response.ok:
			print("Status:", metadata_response.status_code)
			print("Body:", metadata_response.text)
		metadata_response.raise_for_status()
		metadata = metadata_response.json()
	if not isinstance(metadata, dict):
		raise ValueError("Unexpected Semantic Scholar dataset response: expected an object.")
	files = metadata.get("files")
	if not isinstance(files, list) or not files:
		raise ValueError("Semantic Scholar dataset response did not contain any files.")

	if verbose:
		print(
			f"Scanning {len(files)} S2ORC dataset shard(s) for "
			f"{len(paper_ids) - len(full_texts)} uncached paper(s)."
		)
	new_records: dict[str, dict[str, Any]] = {}
	unresolved_ids = paper_ids - full_texts.keys()

	def scan_shard(shard_index: int, file_url: Any) -> dict[str, dict[str, Any]]:
		if not isinstance(file_url, str) or not file_url.strip():
			raise ValueError("Semantic Scholar dataset response contains an invalid file URL.")
		if verbose:
			print(f"Fetching S2ORC shard {shard_index}/{len(files)}.")
		return _scan_s2orc_shard(
			file_url,
			unresolved_ids,
			max_retries,
			backoff_base,
			backoff_max,
		)

	if len(files) == 1:
		new_records.update(scan_shard(1, files[0]))
	else:
		max_workers = min(8, len(files))
		file_iter = iter(enumerate(files, start=1))
		pending = set()
		with ProcessPoolExecutor(max_workers=max_workers) as executor:
			def submit_next_shard() -> bool:
				try:
					shard_index, file_url = next(file_iter)
				except StopIteration:
					return False
				if not isinstance(file_url, str) or not file_url.strip():
					raise ValueError(
						"Semantic Scholar dataset response contains an invalid file URL."
					)
				if verbose:
					print(f"Fetching S2ORC shard {shard_index}/{len(files)}.")
				pending.add(
					executor.submit(
						_scan_s2orc_shard,
						file_url,
						unresolved_ids,
						max_retries,
						backoff_base,
						backoff_max,
					)
				)
				return True

			for _ in range(max_workers):
				if not submit_next_shard():
					break
			while pending and len(full_texts) + len(new_records) < len(paper_ids):
				future = next(as_completed(pending))
				pending.remove(future)
				for record_id, record in future.result().items():
					new_records.setdefault(record_id, record)
				if len(full_texts) + len(new_records) < len(paper_ids):
					submit_next_shard()
			for future in pending:
				future.cancel()
	if new_records:
		_S2ORC_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
		cache_contents = {
			corpus_id: record_json
			for corpus_id, record_json in cached_records.items()
		}
		cache_contents.update({
			corpus_id: json.dumps(
				{"corpusid": corpus_id, "body": {"text": text}},
				ensure_ascii=False,
			)
			for corpus_id, text in cached_texts.items()
		})
		cache_contents.update({
			corpus_id: json.dumps(record, ensure_ascii=False)
			for corpus_id, record in new_records.items()
		})
		temporary_path: Path | None = None
		try:
			with tempfile.NamedTemporaryFile(
				dir=_S2ORC_CACHE_PATH.parent,
				prefix=f".{_S2ORC_CACHE_PATH.stem}.",
				suffix=".parquet",
				delete=False,
			) as temporary_file:
				temporary_path = Path(temporary_file.name)
			with duckdb.connect() as connection:
				connection.execute(
					"CREATE TABLE s2orc_cache (corpusid VARCHAR, record_json VARCHAR)"
				)
				connection.executemany(
					"INSERT INTO s2orc_cache VALUES (?, ?)",
					sorted(cache_contents.items()),
				)
				connection.execute(
					"COPY s2orc_cache TO ? (FORMAT PARQUET)",
					[str(temporary_path)],
				)
			os.replace(temporary_path, _S2ORC_CACHE_PATH)
		finally:
			if temporary_path is not None and temporary_path.exists():
				temporary_path.unlink()
		_, cached_dataset = _read_s2orc_cache(_S2ORC_CACHE_PATH)
		full_texts = {}
		for record in cached_dataset:
			record_id = str(record["corpusid"]).strip()
			if record_id not in paper_ids:
				continue
			parsed_record = json.loads(record["record_json"])
			text = _extract_s2orc_text(parsed_record)
			if not isinstance(text, str):
				raise ValueError(
					f"S2ORC record for CorpusId:{record_id} has no body text."
				)
			full_texts[record_id] = text
	if verbose:
		for record_id, record in new_records.items():
			body = record.get("body")
			text = body.get("text") if isinstance(body, dict) else ""
			authors = record.get("authors")
			if isinstance(authors, list):
				author_names = [
					author.get("name", "") if isinstance(author, dict) else str(author)
					for author in authors
				]
				author_names = [str(name) for name in author_names if name]
			else:
				author_names = []
			print(
				f"Retrieved CorpusId:{record_id}: "
				f"title={record.get('title') or 'Unknown'}, "
				f"year={record.get('year') or 'Unknown'}, "
				f"authors={', '.join(author_names) or 'Unknown'}, "
				f"full_text_characters={len(text)}."
			)
	if verbose:
		missing_ids = sorted(paper_ids - full_texts.keys())
		print(
			f"Retrieved full text for {len(full_texts)}/{len(paper_ids)} paper(s)."
		)
		if missing_ids:
			print(f"No full text found for CorpusId(s): {', '.join(missing_ids)}.")
	return full_texts