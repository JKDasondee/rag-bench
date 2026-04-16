# rag-bench

Production RAG evaluation harness. Hybrid retrieval, multi-provider LLMs, RAGAS-style metrics, one-command benchmarks.

Built because most "RAG demos" skip the hard part: did it actually retrieve and generate *correctly*? `rag-bench` measures.

## Features

- **Hybrid retrieval**: BM25 + dense (sentence-transformers + Chroma), fused with Reciprocal Rank Fusion
- **Reranking**: Cohere rerank-v3 or no-op
- **Multi-provider generation**: OpenAI, Anthropic, Google Gemini (swap with a flag)
- **RAGAS-style eval**: faithfulness (NLI-decomposed), answer relevance, context precision, context recall
- **Benchmark sweeps**: cross any retriever × reranker × provider × model grid, emit Markdown leaderboards
- **Three interfaces**: Typer CLI, FastAPI service, Streamlit UI
- **Real corpus**: arxiv ingestion out of the box

## Architecture

```
                       ┌──────────────────────┐
                       │  arxiv / PDF / text  │
                       └──────────┬───────────┘
                                  │  ingest + chunk
                                  ▼
       ┌────────────────┐   ┌──────────────┐   ┌────────────┐
       │ BM25 retriever │   │ Dense (bge + │   │ Hybrid RRF │
       │                │   │   Chroma)    │   │ (fusion)   │
       └───────┬────────┘   └──────┬───────┘   └──────┬─────┘
               └───────────┬───────┴────────────────┘
                           ▼
                   ┌──────────────┐
                   │   Reranker   │ ─ Cohere rerank-v3 / none
                   └──────┬───────┘
                          ▼
        ┌─────────────────────────────────────────┐
        │  LLM providers (OpenAI / Anthropic /    │
        │                 Gemini) — env key swap  │
        └─────────────────────┬───────────────────┘
                              ▼
        ┌─────────────────────────────────────────┐
        │  Eval: faithfulness, answer relevance,  │
        │        context precision, context recall│
        └─────────────────────┬───────────────────┘
                              ▼
                      Markdown leaderboard
```

## Install

```bash
git clone https://github.com/JKDasondee/rag-bench
cd rag-bench
python -m pip install -e .
cp .env.example .env   # add your API keys
```

Minimum: `OPENAI_API_KEY`. Full matrix needs `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `COHERE_API_KEY`.

## Quickstart

```bash
# 1. Fetch a small corpus
ragbench fetch "retrieval augmented generation" --n 5

# 2. Ask a single question with citations
ragbench ask "What is RAG?" --retriever hybrid --provider openai

# 3. Run a full benchmark sweep
ragbench bench scripts/questions.example.json scripts/configs.example.json \
  --judge openai --report reports/latest.md \
  --corpus-desc "5 arxiv papers on RAG"
```

See [reports/sample-report.md](reports/sample-report.md) for a sample output.

## Run the web UI

```bash
streamlit run ragbench/ui.py
```

## Run the API

```bash
uvicorn ragbench.api:app --reload
# POST http://localhost:8000/ask
```

## Benchmarking your own data

Drop PDFs or `.txt` files into `corpus/`, write a questions file:

```json
[{"question": "...", "ground_truth": "..."}]
```

and a configs file:

```json
[{"retriever": "hybrid", "reranker": "cohere", "provider": "openai", "model": "gpt-4o-mini"}]
```

Run `ragbench bench questions.json configs.json`.

## Metrics — what they mean

| Metric | How it's computed | What high / low tells you |
|---|---|---|
| Faithfulness | Decompose answer into claims → NLI judge checks entailment against retrieved context | Low = hallucination; raise retrieval quality or instruct model to abstain |
| Answer relevance | Judge-rated alignment of answer to question [0, 1] | Low = off-topic generation; tune prompt |
| Context precision | Embedding-similarity MAP of contexts against gold answer | Low = noisy retrieval; add reranker |
| Context recall | Fraction of gold-answer claims entailed by context | Low = missed evidence; raise `top_k`, improve chunking |

## Design decisions

- **Chroma over pgvector/Qdrant**: local, zero-config, swappable via `DenseRetriever` interface.
- **bge-small-en-v1.5 default**: ~33M params, fast on CPU, competitive on MTEB.
- **RRF for hybrid**: no score normalization needed, robust to heterogeneous retrievers.
- **NLI-based faithfulness over BLEU/ROUGE**: n-gram overlap does not detect hallucination.
- **Stable chunk IDs**: re-ingesting the same corpus doesn't duplicate Chroma rows.
- **Pydantic schemas everywhere**: typed, serializable, inspectable in the API response.

## Roadmap

- [ ] Voyage embeddings + reranker
- [ ] GraphRAG variant (entity linking over the corpus)
- [ ] Async batch eval
- [ ] Weights & Biases integration for tracking runs

## License

MIT
