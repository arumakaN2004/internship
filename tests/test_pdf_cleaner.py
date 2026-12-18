from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch
import requests

from src.pdf_cleaner import (
	GrobidClient,
	GrobidConfig,
	GrobidServerError,
	GrobidTimeoutError,
	clean_pdf,
	clean_pdf_bytes,
	clean_pdf_bytes_batch,
	extract_body_text_from_tei,
)


class PdfCleanerTests(unittest.TestCase):
	def test_grobid_batch_size_must_be_positive(self) -> None:
		with self.assertRaisesRegex(ValueError, "at least 1"):
			GrobidConfig(batch_size=0)

	def test_extract_body_text_from_tei(self) -> None:
		tei = (
			'<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>'
			"<div><head>Heading</head><p>First <hi>paragraph.</hi></p></div>"
			"</body></text></TEI>"
		)

		self.assertEqual(extract_body_text_from_tei(tei), "Heading First paragraph.")

	def test_clean_pdf_saves_tei_and_extracted_text(self) -> None:
		tei = (
			'<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>'
			"<div><p>Extracted text.</p></div>"
			"</body></text></TEI>"
		)
		config = GrobidConfig()

		with TemporaryDirectory() as directory:
			base = Path(directory)
			pdf_path = base / "input.pdf"
			pdf_path.touch()
			tei_path = base / "output.tei.xml"
			text_path = base / "output.txt"

			with patch("src.pdf_cleaner.GrobidClient") as client_type:
				client_type.return_value.process_pdf.return_value = tei
				result = clean_pdf(pdf_path, tei_path, text_path, config)

			self.assertEqual(result, "Extracted text.")
			self.assertEqual(tei_path.read_text(encoding="utf-8"), tei)
			self.assertEqual(text_path.read_text(encoding="utf-8"), "Extracted text.")
			client_type.assert_called_once_with(config)
			client_type.return_value.process_pdf.assert_called_once_with(pdf_path)

	def test_clean_pdf_bytes_sends_bytes_to_grobid_and_saves_text_outputs(self) -> None:
		tei = (
			'<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>'
			"<div><p>Extracted text.</p></div>"
			"</body></text></TEI>"
		)
		pdf_bytes = b"%PDF-1.7 paper"

		with TemporaryDirectory() as directory:
			base = Path(directory)
			tei_path = base / "tei" / "physics" / "0605246.tei.xml"
			text_path = base / "text" / "physics" / "0605246.txt"
			with patch("src.pdf_cleaner.GrobidClient") as client_type:
				client_type.return_value.process_pdf_bytes.return_value = tei
				result = clean_pdf_bytes(
					pdf_bytes,
					"paper.pdf",
					tei_path,
					text_path,
					GrobidConfig(),
				)

			self.assertEqual(result, "Extracted text.")
			self.assertEqual(tei_path.read_text(encoding="utf-8"), tei)
			self.assertEqual(text_path.read_text(encoding="utf-8"), "Extracted text.")
			client_type.return_value.process_pdf_bytes.assert_called_once_with(
				pdf_bytes,
				"paper.pdf",
			)

	def test_clean_pdf_bytes_batch_preserves_job_order(self) -> None:
		config = GrobidConfig(batch_size=2)
		both_started = Barrier(2)

		def clean_job(_pdf: bytes, filename: str, *_paths) -> str:
			both_started.wait(timeout=3)
			return filename

		with TemporaryDirectory() as directory:
			base = Path(directory)
			jobs = [
				(b"first", "first.pdf", base / "first.tei.xml", base / "first.txt"),
				(b"second", "second.pdf", base / "second.tei.xml", base / "second.txt"),
			]

			with patch(
				"src.pdf_cleaner.clean_pdf_bytes",
				side_effect=clean_job,
			) as clean_pdf_mock:
				results = list(clean_pdf_bytes_batch(jobs, config))

		self.assertEqual(results, ["first.pdf", "second.pdf"])
		self.assertEqual(clean_pdf_mock.call_count, 2)

	@patch("src.pdf_cleaner.requests.post")
	def test_clean_pdf_bytes_skips_http_errors(self, post) -> None:
		config = GrobidConfig(retries=1, retry_wait_sec=0)

		for status_code in (404, 500):
			with self.subTest(status_code=status_code), TemporaryDirectory() as directory:
				response = requests.Response()
				response.status_code = status_code
				response._content = b"GROBID error"
				response.url = "http://grobid:8070/api/processFulltextDocument"
				post.return_value = response
				base = Path(directory)

				with self.assertLogs(level="WARNING"):
					result = clean_pdf_bytes(
						b"%PDF-1.7 paper",
						"paper.pdf",
						base / "paper.tei.xml",
						base / "paper.txt",
						config,
					)

				self.assertEqual(result, "")
				self.assertFalse((base / "paper.tei.xml").exists())

	@patch("src.pdf_cleaner.requests.post")
	def test_grobid_client_uploads_pdf_bytes_without_a_local_file(self, post):
		uploaded_content = []

		def capture_upload(*args, **kwargs):
			uploaded_content.append(kwargs["files"]["input"][1].read())
			return Mock(text="<TEI/>")

		post.side_effect = capture_upload
		pdf_bytes = b"%PDF-1.7 paper"
		output = StringIO()

		with redirect_stdout(output):
			result = GrobidClient(GrobidConfig()).process_pdf_bytes(
				pdf_bytes,
				"paper.pdf",
			)

		self.assertEqual(result, "<TEI/>")
		self.assertIn(
			f"GROBID input: paper.pdf ({len(pdf_bytes):,} bytes,",
			output.getvalue(),
		)
		filename, _, content_type = post.call_args.kwargs["files"]["input"]
		self.assertEqual(filename, "paper.pdf")
		self.assertEqual(uploaded_content, [pdf_bytes])
		self.assertEqual(content_type, "application/pdf")

	@patch("src.pdf_cleaner.requests.post")
	def test_grobid_client_raises_without_retrying_on_http_500(self, post):
		post.return_value = Mock(status_code=500, text="Internal Server Error")

		with self.assertRaisesRegex(GrobidServerError, "HTTP 500"):
			GrobidClient(GrobidConfig()).process_pdf_bytes(b"%PDF-1.7 paper", "paper.pdf")

		post.assert_called_once()

	@patch("src.pdf_cleaner.requests.post")
	def test_grobid_client_reports_timeout_after_retries(self, post):
		post.side_effect = requests.Timeout("GROBID timed out")
		config = GrobidConfig(retries=2, retry_wait_sec=0)

		with self.assertRaises(GrobidTimeoutError):
			GrobidClient(config).process_pdf_bytes(b"%PDF-1.7 paper", "paper.pdf")

		self.assertEqual(post.call_count, 2)


if __name__ == "__main__":
	unittest.main()
