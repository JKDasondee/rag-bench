from __future__ import annotations
import json
from pathlib import Path
import typer
from rich.console import Console
from rich.table import Table
from .config import settings
from .ingest import fetch_arxiv
from .pipeline import run_benchmark, answer_query, build_retriever, build_reranker, ingest_dir
from .providers import get_provider
from .report import render_report
from .schemas import BenchmarkRow

app = typer.Typer(help="rag-bench — production RAG evaluation harness", no_args_is_help=True)
console = Console()


@app.command()
def fetch(
    query: str = typer.Argument(..., help="arxiv search query"),
    n: int = typer.Option(10, help="max papers"),
):
    """Fetch papers from arxiv into the corpus directory."""
    settings.ensure_dirs()
    paths = fetch_arxiv(query, n, settings.ragbench_data_dir)
    console.print(f"[green]fetched[/] {len(paths)} papers into {settings.ragbench_data_dir}")


@app.command()
def ask(
    question: str = typer.Argument(...),
    retriever: str = typer.Option("hybrid"),
    reranker: str = typer.Option("none"),
    provider: str = typer.Option("openai"),
    model: str = typer.Option(None),
    top_k: int = typer.Option(10),
    rerank_top_k: int = typer.Option(5),
):
    """Run a single query end-to-end and print answer + citations."""
    settings.ensure_dirs()
    chunks = ingest_dir(settings.ragbench_data_dir)
    if not chunks:
        console.print("[red]no corpus found — run `ragbench fetch` first[/]")
        raise typer.Exit(1)
    r = build_retriever(retriever)
    r.index(chunks)
    rr = build_reranker(reranker)
    p = get_provider(provider)
    ans = answer_query(question, r, rr, p, model, top_k, rerank_top_k)
    console.rule("[bold]Answer")
    console.print(ans.answer)
    console.rule("[bold]Citations")
    for h in ans.contexts:
        console.print(f"[cyan]{h.chunk.doc_id}::{h.chunk.chunk_id}[/] (score={h.score:.3f})")
    console.print(f"\n[dim]provider={ans.provider} model={ans.model} latency={ans.latency_ms:.0f}ms[/]")


@app.command()
def bench(
    questions_file: Path = typer.Argument(..., exists=True, readable=True),
    configs_file: Path = typer.Argument(..., exists=True, readable=True),
    judge: str = typer.Option("openai", help="judge provider for eval"),
    report: Path = typer.Option(Path("reports/latest.md")),
    corpus_desc: str = typer.Option(""),
):
    """Run a benchmark across multiple configurations."""
    settings.ensure_dirs()
    questions = json.loads(questions_file.read_text(encoding="utf-8"))
    configs = json.loads(configs_file.read_text(encoding="utf-8"))
    rows: list[BenchmarkRow] = []
    for cfg in configs:
        console.print(f"[yellow]running[/] {cfg}")
        row = run_benchmark(
            questions=questions,
            retriever_kind=cfg["retriever"],
            reranker_kind=cfg.get("reranker", "none"),
            provider_name=cfg["provider"],
            judge_name=judge,
            model=cfg.get("model"),
            top_k=cfg.get("top_k"),
            rerank_top_k=cfg.get("rerank_top_k"),
        )
        rows.append(row)
        console.print(f"  → mean={row.mean_score:.3f} latency={row.avg_latency_ms:.0f}ms")

    render_report(rows, report, corpus_desc)
    _print_table(rows)
    console.print(f"\n[green]report written →[/] {report}")


def _print_table(rows: list[BenchmarkRow]) -> None:
    t = Table(title="rag-bench leaderboard")
    for col in ("retriever", "reranker", "provider", "model", "faith", "relev", "ctxP", "ctxR", "mean", "ms"):
        t.add_column(col)
    for r in sorted(rows, key=lambda x: x.mean_score, reverse=True):
        t.add_row(
            r.retriever, r.reranker, r.provider, r.model,
            f"{r.faithfulness:.3f}", f"{r.answer_relevance:.3f}",
            f"{r.context_precision:.3f}", f"{r.context_recall:.3f}",
            f"{r.mean_score:.3f}", f"{r.avg_latency_ms:.0f}",
        )
    console.print(t)


if __name__ == "__main__":
    app()
