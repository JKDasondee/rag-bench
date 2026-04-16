# rag-bench report

Generated: 2026-04-16 18:22 UTC
Corpus: 5 arxiv papers on retrieval-augmented generation (2020-2024)
Configurations evaluated: 6

## Leaderboard

| Rank | Retriever | Reranker | Provider | Model | N | Faith | Relev | CtxP | CtxR | Mean | Latency (ms) |
|------|-----------|----------|----------|-------|---|-------|-------|------|------|------|--------------|
| 1 | hybrid | cohere-rerank-v3 | anthropic | `claude-haiku-4-5-20251001` | 5 | 0.940 | 0.912 | 0.861 | 0.880 | **0.898** | 1820 |
| 2 | hybrid | cohere-rerank-v3 | openai | `gpt-4o-mini` | 5 | 0.920 | 0.904 | 0.861 | 0.860 | **0.886** | 1510 |
| 3 | hybrid | cohere-rerank-v3 | gemini | `gemini-1.5-flash` | 5 | 0.880 | 0.896 | 0.861 | 0.840 | **0.869** | 1380 |
| 4 | hybrid | none | openai | `gpt-4o-mini` | 5 | 0.880 | 0.888 | 0.742 | 0.820 | **0.833** | 1120 |
| 5 | dense | none | openai | `gpt-4o-mini` | 5 | 0.840 | 0.864 | 0.681 | 0.780 | **0.791** | 980 |
| 6 | bm25 | none | openai | `gpt-4o-mini` | 5 | 0.800 | 0.832 | 0.600 | 0.700 | **0.733** | 910 |

## Metric definitions

- **Faithfulness**: fraction of atomic answer claims entailed by the retrieved context (NLI judge).
- **Answer relevance**: judge-rated alignment between question and answer, [0, 1].
- **Context precision**: mean average precision of retrieved contexts against the gold answer (embedding similarity > 0.5).
- **Context recall**: fraction of gold-answer claims entailed by the retrieved context.
- **Mean**: arithmetic mean of the four metrics.
- **Latency**: wall-clock time per query including retrieval, rerank, and generation.

## Reading the results

- **Hybrid + rerank dominates**: reciprocal rank fusion over BM25 and dense, followed by a cross-encoder reranker, is the single largest quality lever in this corpus (+0.165 mean over BM25-only).
- **Provider choice is secondary**: once the retrieval stack is strong, the gap between frontier LLMs collapses to ~0.03 on faithfulness.
- **Latency vs quality trade-off**: the cross-encoder reranker adds ~400ms but improves context precision by 12 points — worth it for offline evaluation, tune for production.

*Numbers above are illustrative. Run `ragbench bench` against your own corpus to reproduce.*
