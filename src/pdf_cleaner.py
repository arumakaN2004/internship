from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Callable, Iterator

import requests


class GrobidProcessingError(RuntimeError):
	"""Raised when GROBID cannot complete PDF processing."""


class GrobidServerError(GrobidProcessingError):
	"""Raised when GROBID returns an HTTP 500 response."""


class GrobidTimeoutError(GrobidProcessingError):
	"""Raised when GROBID does not respond within the configured timeout."""


@dataclass(frozen=True)
class GrobidConfig:
	base_url: str = "http://grobid:8070"
	timeout_sec: int = 180
	retries: int = 3
	retry_wait_sec: float = 2.0
	batch_size: int = 1

	def __post_init__(self) -> None:
		if self.batch_size < 1:
			raise ValueError("GROBID batch size must be at least 1.")


class GrobidClient:
	def __init__(self, config: GrobidConfig) -> None:
		self.config = config
		self.endpoint = f"{config.base_url.rstrip('/')}/api/processFulltextDocument"

	def process_pdf(self, pdf_path: Path) -> str:
		return self._process_pdf(pdf_path.name, lambda: pdf_path.open("rb"))

	def process_pdf_bytes(self, pdf_bytes: bytes, filename: str) -> str:
		return self._process_pdf(filename, lambda: BytesIO(pdf_bytes))

	def _process_pdf(
		self,
		filename: str,
		open_pdf: Callable[[], BinaryIO],
	) -> str:
		for attempt in range(1, self.config.retries + 1):
			try:
				with open_pdf() as pdf_file:
					pdf_file.seek(0, 2)
					size_bytes = pdf_file.tell()
					pdf_file.seek(0)
					print(
						f"GROBID input: {filename} "
						f"({size_bytes:,} bytes, {size_bytes / 1024**2:.2f} MiB)"
					)
					files = {"input": (filename, pdf_file, "application/pdf")}
					data = {
						"consolidateHeader": "1",
						"consolidateCitations": "0",
						"includeRawCitations": "0",
						"segmentSentences": "0",
					}
					resp = requests.post(
						self.endpoint,
						files=files,
						data=data,
						timeout=self.config.timeout_sec,
					)
				if resp.status_code == 500:
					raise GrobidServerError(f"GROBID returned HTTP 500 for {filename}")
				resp.raise_for_status()
				if not resp.text.strip():
					raise RuntimeError(f"Empty TEI response for {filename}")
				return resp.text
			except GrobidServerError:
				raise
			except requests.Timeout as exc:
				if attempt == self.config.retries:
					raise GrobidTimeoutError(
						f"GROBID timed out while processing {filename}: {exc}"
					) from exc
				time.sleep(self.config.retry_wait_sec * attempt)
			except (requests.RequestException, RuntimeError) as exc:
				if attempt == self.config.retries:
					raise GrobidProcessingError(
						f"Failed to process {filename}: {exc}"
					) from exc
				time.sleep(self.config.retry_wait_sec * attempt)
		raise GrobidProcessingError(f"Failed to process {filename}")


def extract_body_text_from_tei(tei_xml: str) -> str:
	"""Extract body text from GROBID TEI XML."""
	root = ET.fromstring(tei_xml)
	ns = {"tei": "http://www.tei-c.org/ns/1.0"}

	parts: list[str] = []
	for div in root.findall(".//tei:text/tei:body//tei:div", ns):
		head = div.find("tei:head", ns)
		if head is not None:
			head_text = " ".join(head.itertext()).strip()
			if head_text:
				parts.append(head_text)
		for p in div.findall("tei:p", ns):
			paragraph = " ".join(p.itertext()).strip()
			if paragraph:
				parts.append(paragraph)

	if not parts:
		for p in root.findall(".//tei:text/tei:body//tei:p", ns):
			paragraph = " ".join(p.itertext()).strip()
			if paragraph:
				parts.append(paragraph)

	return re.sub(r"\s+", " ", "\n".join(parts)).strip()


def clean_pdf(
	pdf_path: Path,
	tei_path: Path,
	text_path: Path,
	config: GrobidConfig,
) -> str:
	grobid = GrobidClient(config)
	return _clean_grobid_result(
		pdf_path.name,
		lambda: grobid.process_pdf(pdf_path),
		tei_path,
		text_path,
	)


def clean_pdf_bytes(
	pdf_bytes: bytes,
	filename: str,
	tei_path: Path,
	text_path: Path,
	config: GrobidConfig,
) -> str:
	grobid = GrobidClient(config)
	return _clean_grobid_result(
		filename,
		lambda: grobid.process_pdf_bytes(pdf_bytes, filename),
		tei_path,
		text_path,
	)


def clean_pdf_bytes_batch(
	jobs: list[tuple[bytes, str, Path, Path]],
	config: GrobidConfig,
) -> Iterator[str]:
	def process_job(job: tuple[bytes, str, Path, Path]) -> str:
		pdf_bytes, filename, tei_path, text_path = job
		return clean_pdf_bytes(pdf_bytes, filename, tei_path, text_path, config)

	with ThreadPoolExecutor(max_workers=config.batch_size) as executor:
		yield from executor.map(process_job, jobs)


def _clean_grobid_result(
	filename: str,
	process_pdf: Callable[[], str],
	tei_path: Path,
	text_path: Path,
) -> str:
	try:
		tei_xml = process_pdf()
	except GrobidProcessingError as error:
		logging.warning("Skipping %s after GROBID failure: %s", filename, error)
		return ""
	body_text = _save_cleaned_text(tei_xml, tei_path, text_path)
	if not body_text:
		logging.warning("Skipping %s because GROBID extracted no body text.", filename)
	return body_text


def _save_cleaned_text(tei_xml: str, tei_path: Path, text_path: Path) -> str:
	tei_path.parent.mkdir(parents=True, exist_ok=True)
	tei_path.write_text(tei_xml, encoding="utf-8")

	body_text = extract_body_text_from_tei(tei_xml)
	if body_text:
		text_path.parent.mkdir(parents=True, exist_ok=True)
		text_path.write_text(body_text, encoding="utf-8")
	return body_text