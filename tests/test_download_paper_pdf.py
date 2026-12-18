import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.dataloader.get_from_S2 import download_paper_pdf


class DownloadPaperPdfTests(unittest.TestCase):
	@patch("src.dataloader.get_from_S2._create_session_with_backoff")
	@patch("src.dataloader.get_from_S2.get_paper_info")
	def test_downloads_open_access_pdf_to_search_results(
		self,
		get_info,
		create_session,
	):
		get_info.return_value = {
			"openAccessPdf": {"url": "https://example.test/paper.pdf"}
		}
		session = MagicMock()
		session.__enter__.return_value = session
		create_session.return_value = session
		response = MagicMock()
		response.iter_content.return_value = [b"%PDF-1.7", b"paper bytes"]
		response.__enter__.return_value = response
		session.get.return_value = response

		with tempfile.TemporaryDirectory() as temp_dir:
			module_file = Path(temp_dir) / "project" / "src" / "dataloader" / "get_from_S2.py"
			module_file.parent.mkdir(parents=True)
			with patch("src.dataloader.get_from_S2.__file__", str(module_file)):
				output_path = download_paper_pdf(123, api_key="test-key")

			self.assertEqual(
				output_path,
				Path(temp_dir) / "project" / "data" / "search_results" / "123.pdf",
			)
			self.assertEqual(output_path.read_bytes(), b"%PDF-1.7paper bytes")

		get_info.assert_called_once_with(
			123,
			fields=["openAccessPdf"],
			api_key="test-key",
			max_retries=3,
			backoff_base=1.0,
			backoff_max=30.0,
		)
		session.get.assert_called_once_with(
			"https://example.test/paper.pdf",
			stream=True,
			timeout=(10, 120),
		)

	@patch("src.dataloader.get_from_S2.get_paper_info", return_value={})
	def test_rejects_paper_without_open_access_pdf(self, get_info):
		with self.assertRaisesRegex(ValueError, "did not provide an open-access PDF URL"):
			download_paper_pdf(123)
		get_info.assert_called_once()

	def test_rejects_non_numeric_corpus_id(self):
		with self.assertRaisesRegex(ValueError, "decimal CorpusId"):
			download_paper_pdf("arxiv:2301.01234")


if __name__ == "__main__":
	unittest.main()
