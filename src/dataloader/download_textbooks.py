from pathlib import Path
import time
import urllib.parse
import requests

OUTPUT_DIR = Path(".../data/textbooks")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# (連番, ファイル名ベース, ソース種別, URL)
# kind: "pdf" = 直接PDF取得を試行, "web" = Web/HTML/Repo中心（要別途変換や手動取得）
SOURCES = [
	(
		1,
		"01_daume_course_in_ml",
		"pdf",
		"http://ciml.info/dl/v0_99/ciml-v0_99-all.pdf",
	),
	(2, "02_jung_ml_basics", "pdf", "https://arxiv.org/pdf/1805.05052.pdf"),
	(3, "03_nilsson_ml_draft", "pdf", "https://ai.stanford.edu/~nilsson/MLBOOK.pdf"),
	(4, "04_shashua_intro_ml", "pdf", "https://arxiv.org/pdf/0904.3664.pdf"),
	(
		5,
		"05_shalev_shwartz_understanding_ml",
		"web",
		"https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/",
	),
	(
		6,
		"06_assenmacher_multimodal_dl",
		"pdf",
		"https://arxiv.org/pdf/2301.04856.pdf",
	),
	(
		7,
		"07_boykis_what_are_embeddings",
		"web",
		"https://github.com/veekaybee/what_are_embeddings",
	),
	(8, "08_prince_understanding_dl", "web", "http://udlbook.com"),
	(
		9,
		"09_bertsekas_rl_course",
		"pdf",
		"https://www.mit.edu/~dimitrib/RLCOURSECOMPLETE%202ndEDITION.pdf",
	),
	(
		10,
		"10_sutton_barto_rl_2ed",
		"web",
		"http://incompleteideas.net/book/the-book-2nd.html",
	),
	(11, "11_goodfellow_gan_tutorial", "pdf", "https://arxiv.org/pdf/1701.00160.pdf"),
	(12, "12_deisenroth_mml", "web", "https://mml-book.github.io/"),
	(13, "13_seeing_theory", "web", "https://seeing-theory.brown.edu/"),
	(
		14,
		"14_mackay_information_theory",
		"pdf",
		"https://www.inference.org.uk/itprnn/book.pdf",
	),
	(
		15,
		"15_openintro_modern_stats",
		"web",
		"https://openintro-ims.netlify.app/",
	),
	(
		16,
		"16_gutmann_pen_and_paper_ml",
		"pdf",
		"https://arxiv.org/pdf/2206.13446.pdf",
	),
	(17, "17_hyndman_fpp3", "web", "https://otexts.com/fpp3/"),
]

HEADERS = {
	"User-Agent": (
		"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
		"(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
	)
}


def download_pdf(
	url: str, out_path: Path, retries: int = 3, timeout: int = 60
) -> bool:
	for attempt in range(1, retries + 1):
		try:
			resp = requests.get(
				url, headers=HEADERS, timeout=timeout, allow_redirects=True
			)
			resp.raise_for_status()
			content = resp.content

			# 本物のPDFかヘッダで確認（エラー画面やHTMLが返るのを防止）
			if content.startswith(b"%PDF-"):
				out_path.write_bytes(content)
				return True
			else:
				print(
					f"  [WARN] PDFヘッダではありません（HTML等の可能性）: {url}"
					f" -> {out_path.with_suffix('.html')}"
				)
				out_path.with_suffix(".html").write_bytes(content)
				return False

		except requests.RequestException as e:
			print(f"  [RETRY {attempt}/{retries}] 失敗 ({url}): {e}")
			time.sleep(2 * attempt)

	print(f"  [ERROR] ダウンロード断念: {url}")
	return False


def main() -> None:
	succeeded = []
	web_or_failed = []

	for idx, name, kind, url in SOURCES:
		print(f"[{idx:02d}/17] {name} ({kind}): {url}")
		if kind == "pdf":
			pdf_file = OUTPUT_DIR / f"{name}.pdf"
			if pdf_file.exists() and pdf_file.stat().st_size > 0:
				print(f"  [SKIP] 既に存在します: {pdf_file}")
				succeeded.append((name, str(pdf_file)))
				continue

			ok = download_pdf(url, pdf_file)
			if ok:
				size_mb = pdf_file.stat().st_size / (1024 * 1024)
				print(f"  [OK] 保存完了 ({size_mb:.2f} MB): {pdf_file}")
				succeeded.append((name, str(pdf_file)))
			else:
				web_or_failed.append((name, url, "PDF取得失敗またはHTML応答"))
			time.sleep(2.0)  # サーバー負荷軽減のための待機
		else:
			print("  [INFO] Web/HTML/Repo ソースのため自動PDF保存対象外")
			web_or_failed.append((name, url, "Web/HTML/Repo"))

	print("\n=== 完了サマリ ===")
	print(f"PDF取得成功: {len(succeeded)} 件")
	print(f"要確認・別途取得（Web/HTML/失敗）: {len(web_or_failed)} 件")
	for name, url, reason in web_or_failed:
		print(f"  - {name} [{reason}]: {url}")


if __name__ == "__main__":
	main()
