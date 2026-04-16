from __future__ import annotations
from pathlib import Path
import arxiv


def fetch_arxiv(query: str, max_results: int, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    client = arxiv.Client(page_size=min(max_results, 50), delay_seconds=3, num_retries=3)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    paths: list[Path] = []
    for result in client.results(search):
        safe = result.entry_id.rsplit("/", 1)[-1].replace("/", "_")
        target = out_dir / f"{safe}.pdf"
        if not target.exists():
            result.download_pdf(dirpath=str(out_dir), filename=target.name)
        paths.append(target)
    return paths
