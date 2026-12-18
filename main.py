from __future__ import annotations

import argparse

from src.dataloader.search_papers import search_transformed_queries_on_arxiv


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Search arXiv for papers matching a keyword query."
	)
	parser.add_argument(
		"keywords",
		help='Keywords to search for, for example: "retrieval augmented generation"',
	)
	parser.add_argument(
		"--max-results",
		type=int,
		default=10,
		help="Maximum number of papers to return (default: 10).",
	)
	args = parser.parse_args()
	if args.max_results < 1:
		parser.error("--max-results must be at least 1.")

	results = search_transformed_queries_on_arxiv(
		args.keywords,
		arxiv_max_results=args.max_results,
		include_citations=False,
		include_corpus_ids=False,
	)
	papers = results["arxiv_results"][results["transformed_query"]]
	if not papers:
		print("No papers found.")
		return

	for index, paper in enumerate(papers, start=1):
		print(f"{index}. {paper['title']}")
		print(f"   URL: {paper['id']}")
		print(f"   Published: {paper['published']}")
		print(f"   Authors: {', '.join(paper['authors'])}")
		print(f"   Abstract: {paper['abstract']}\n")


if __name__ == "__main__":
	main()