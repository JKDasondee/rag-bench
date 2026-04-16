from ragbench.schemas import EvalResult, BenchmarkRow


def test_eval_result_mean():
    e = EvalResult(faithfulness=1.0, answer_relevance=0.5, context_precision=0.0, context_recall=0.5)
    assert e.mean() == 0.5


def test_benchmark_row_roundtrip():
    r = BenchmarkRow(
        retriever="hybrid", reranker="none", provider="openai", model="gpt-4o-mini",
        n_queries=3, faithfulness=0.9, answer_relevance=0.85,
        context_precision=0.8, context_recall=0.75, mean_score=0.825, avg_latency_ms=1200.0,
    )
    assert r.model_dump()["mean_score"] == 0.825
