from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
from .schemas import BenchmarkRow


def render_report(rows: list[BenchmarkRow], out_path: Path, corpus_desc: str = "") -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    rows_sorted = sorted(rows, key=lambda r: r.mean_score, reverse=True)

    lines = [
        f"# rag-bench report",
        f"",
        f"Generated: {now}  ",
        f"Corpus: {corpus_desc or '(unspecified)'}  ",
        f"Configurations evaluated: {len(rows)}",
        f"",
        f"## Leaderboard",
        f"",
        f"| Rank | Retriever | Reranker | Provider | Model | N | Faith | Relev | CtxP | CtxR | Mean | Latency (ms) |",
        f"|------|-----------|----------|----------|-------|---|-------|-------|------|------|------|--------------|",
    ]
    for i, r in enumerate(rows_sorted, 1):
        lines.append(
            f"| {i} | {r.retriever} | {r.reranker} | {r.provider} | `{r.model}` | {r.n_queries} "
            f"| {r.faithfulness:.3f} | {r.answer_relevance:.3f} | {r.context_precision:.3f} "
            f"| {r.context_recall:.3f} | **{r.mean_score:.3f}** | {r.avg_latency_ms:.0f} |"
        )
    lines += [
        "",
        "## Metric definitions",
        "",
        "- **Faithfulness**: fraction of atomic answer claims entailed by the retrieved context (NLI judge).",
        "- **Answer relevance**: judge-rated alignment between question and answer, [0, 1].",
        "- **Context precision**: mean average precision of retrieved contexts against the gold answer (embedding similarity > 0.5).",
        "- **Context recall**: fraction of gold-answer claims entailed by the retrieved context.",
        "- **Mean**: arithmetic mean of the four metrics.",
        "- **Latency**: wall-clock time per query including retrieval, rerank, and generation.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
