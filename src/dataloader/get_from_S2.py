import logging
import orjson
import os
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Iterable, overload
from urllib.parse import quote, urlsplit

import duckdb
import requests
from isal import igzip, isal_zlib
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


_GRAPH_API_URL = "https://api.semanticscholar.org/graph/v1/paper"
_SNIPPET_SEARCH_API_URL = "https://api.semanticscholar.org/graph/v1/snippet/search"
_DATASETS_API_URL = "https://api.semanticscholar.org/datasets/v1"
_FULL_TEXT_DATASET = "s2orc_v2"
_S2ORC_CACHE_PATH = (
	Path(__file__).resolve().parents[2] / "data" / "S2ORC_dataset.duckdb"
)
_DEFAULT_FIELDS = "references.paperId,references.title"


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
	skip_bad_request: bool = False,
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
			if response.status_code == 400 and skip_bad_request:
				logging.warning(
					"Skipping Semantic Scholar batch with HTTP 400 for paper IDs: %s",
					", ".join(batch),
				)
				paper_info.extend([None] * len(batch))
				continue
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
		skip_bad_request=True,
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
				parsed_content = orjson.loads(content)
			except orjson.JSONDecodeError:
				return content
			if isinstance(parsed_content, dict):
				text = parsed_content.get("text")
				if isinstance(text, str):
					return text
	return None


def _iter_s2orc_lines(dataset_file: Any) -> Iterable[bytes]:
	line_buffer = bytearray()
	while chunk := dataset_file.read(1024 * 1024):
		line_buffer.extend(chunk)
		line_start = 0
		while (newline_index := line_buffer.find(b"\n", line_start)) != -1:
			yield bytes(line_buffer[line_start:newline_index])
			line_start = newline_index + 1
		if line_start:
			del line_buffer[:line_start]
	if line_buffer:
		yield bytes(line_buffer)


def _read_s2orc_cache(paper_ids: set[str]) -> dict[str, str]:
	if not _S2ORC_CACHE_PATH.exists() or not paper_ids:
		return {}
	with duckdb.connect(str(_S2ORC_CACHE_PATH), read_only=True) as connection:
		table_exists = connection.execute(
			"SELECT COUNT(*) FROM information_schema.tables "
			"WHERE table_name = 's2orc_full_text'"
		).fetchone()[0]
		if not table_exists:
			return {}
		placeholders = ", ".join("?" for _ in paper_ids)
		rows = connection.execute(
			"SELECT corpusid, full_text FROM s2orc_full_text "
			f"WHERE corpusid IN ({placeholders})",
			sorted(paper_ids),
		).fetchall()
	return {corpus_id: full_text for corpus_id, full_text in rows}


def _save_s2orc_cache(full_texts: dict[str, str]) -> None:
	if not full_texts:
		return
	_S2ORC_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
	with duckdb.connect(str(_S2ORC_CACHE_PATH)) as connection:
		connection.execute(
			"CREATE TABLE IF NOT EXISTS s2orc_full_text "
			"(corpusid VARCHAR PRIMARY KEY, full_text VARCHAR NOT NULL)"
		)
		connection.executemany(
			"INSERT INTO s2orc_full_text VALUES (?, ?) "
			"ON CONFLICT (corpusid) DO UPDATE SET full_text = excluded.full_text",
			sorted(full_texts.items()),
		)


def _scan_s2orc_shard(
	file_url: str,
	paper_ids: set[str],
	shard_index: int,
	shard_count: int,
	max_retries: int,
	backoff_base: float,
	backoff_max: float,
	verbose: bool,
) -> dict[str, str]:
	if verbose:
		print(f"Scanning S2ORC shard {shard_index}/{shard_count}.")
	unresolved_ids = paper_ids.copy()
	with _create_session_with_backoff(
		max_retries=max_retries,
		backoff_base=backoff_base,
		backoff_max=backoff_max,
	) as session:
		for attempt in range(max_retries):
			attempt_full_texts: dict[str, str] = {}
			attempt_unresolved_ids = paper_ids.copy()
			try:
				with session.get(
					file_url,
					stream=True,
					timeout=(10, 120),
				) as file_response:
					if file_response.status_code == 400:
						logging.warning(
							"Skipping S2ORC shard %s/%s after HTTP 400.",
							shard_index,
							shard_count,
						)
						return {}
					file_response.raise_for_status()
					with igzip.GzipFile(fileobj=file_response.raw) as dataset_file:
						for line in _iter_s2orc_lines(dataset_file):
							if not line.strip():
								continue
							record = orjson.loads(line)
							if not isinstance(record, dict):
								raise ValueError("Unexpected Semantic Scholar dataset record.")
							corpus_id = record.get("corpusid", record.get("corpusId"))
							record_id = str(corpus_id)
							if not record_id.isdecimal():
								raise ValueError(
									"Semantic Scholar dataset record has an invalid CorpusId."
								)
							if record_id not in attempt_unresolved_ids:
								continue
							text = _extract_s2orc_text(record)
							if not isinstance(text, str):
								raise ValueError(
									f"S2ORC record for CorpusId:{record_id} has no body text."
								)
							attempt_full_texts[record_id] = text
							attempt_unresolved_ids.remove(record_id)
							if not attempt_unresolved_ids:
								break
				return attempt_full_texts
			except (igzip.BadGzipFile, isal_zlib.error, EOFError) as exc:
				if attempt + 1 >= max_retries:
					raise
				delay = min(
					backoff_base * (2 ** attempt),
					backoff_max,
				)
				logging.warning(
					"Gzip decompression failed for S2ORC shard %s/%s "
					"(attempt %s/%s): %s; retrying in %.1fs",
					shard_index,
					shard_count,
					attempt + 1,
					max_retries,
					exc,
					delay,
				)
				if verbose:
					print(
						f"Gzip decompression failed for S2ORC shard "
						f"{shard_index}/{shard_count}; retrying in {delay:.1f}s "
						f"({attempt + 1}/{max_retries})."
					)
				if delay > 0:
					time.sleep(delay)
	raise RuntimeError("S2ORC shard retry loop exited unexpectedly.")


def get_papers_full_text(
	corpus_ids: Iterable[str | int],
	release_id: str = "latest",
	api_key: str | None = None,
	*,
	max_retries: int = 3,
	backoff_base: float = 1.0,
	backoff_max: float = 30.0,
	verbose: bool = False,
) -> dict[str, str]:
	"""Return full texts for requested papers, preferring the local DuckDB cache.

	Shards are scanned directly from Semantic Scholar and are never saved locally.
	Up to eight shards are scanned in parallel; no further shards are scheduled
	once all uncached requested papers are found. Newly retrieved full texts are
	saved to data/S2ORC_dataset.duckdb. Downloading a release requires a Semantic
	Scholar API key only when requested papers are not cached; papers absent from
	the dataset are omitted from the returned mapping.
	"""
	paper_ids = {str(corpus_id).strip() for corpus_id in corpus_ids}
	if any(not paper_id.isdecimal() for paper_id in paper_ids):
		raise ValueError("corpus_ids must contain only decimal CorpusIds.")
	if not paper_ids:
		return {}

	release = str(release_id).strip()
	if not release:
		raise ValueError("release_id must not be empty.")

	full_texts = _read_s2orc_cache(paper_ids)
	unresolved_ids = paper_ids - full_texts.keys()
	if not unresolved_ids:
		if verbose:
			print(
				f"Retrieved full text for {len(full_texts)}/{len(paper_ids)} "
				"paper(s) from the DuckDB cache."
			)
		return full_texts
	key = api_key or os.getenv("SEMANTIC_SCHOLAR_API_KEY")
	if not key:
		raise ValueError(
			"Semantic Scholar Datasets API requires SEMANTIC_SCHOLAR_API_KEY "
			"for papers not found in the local cache."
		)
	headers = {"x-api-key": key}
	dataset_url = (
		f"{_DATASETS_API_URL}/release/{quote(release, safe='')}"
		f"/dataset/{_FULL_TEXT_DATASET}"
	)
	retrieved_texts: dict[str, str] = {}
	files: list[str]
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
			raise ValueError(
				"Unexpected Semantic Scholar dataset response: expected an object."
			)
		files = metadata.get("files")
		if not isinstance(files, list) or not files:
			raise ValueError(
				"Semantic Scholar dataset response did not contain any files."
			)
		if any(
			not isinstance(file_url, str) or not file_url.strip()
			for file_url in files
		):
			raise ValueError(
				"Semantic Scholar dataset response contains an invalid file URL."
			)

	if verbose:
		print(f"Scanning up to {len(files)} S2ORC dataset shard(s).")

	max_workers = min(8, len(files))
	file_iterator = iter(enumerate(files, start=1))
	with ProcessPoolExecutor(max_workers=max_workers) as executor:
		pending = set()

		def submit_next_shard() -> bool:
			try:
				shard_index, file_url = next(file_iterator)
			except StopIteration:
				return False
			pending.add(
				executor.submit(
					_scan_s2orc_shard,
					file_url,
					unresolved_ids.copy(),
					shard_index,
					len(files),
					max_retries,
					backoff_base,
					backoff_max,
					verbose,
				)
			)
			return True

		for _ in range(max_workers):
			submit_next_shard()
		while pending:
			completed, pending = wait(pending, return_when=FIRST_COMPLETED)
			for future in completed:
				shard_texts = future.result()
				for record_id, text in shard_texts.items():
					retrieved_texts.setdefault(record_id, text)
					unresolved_ids.discard(record_id)
			if unresolved_ids:
				for _ in range(len(completed)):
					if not submit_next_shard():
						break
	full_texts.update(retrieved_texts)
	_save_s2orc_cache(retrieved_texts)
	if verbose:
		missing_ids = sorted(paper_ids - full_texts.keys())
		print(
			f"Retrieved full text for {len(full_texts)}/{len(paper_ids)} paper(s)."
		)
		if missing_ids:
			print(f"No full text found for CorpusId(s): {', '.join(missing_ids)}.")
	return full_texts