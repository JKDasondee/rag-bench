from __future__ import annotations
import streamlit as st
from .config import settings
from .pipeline import build_retriever, build_reranker, ingest_dir, answer_query
from .providers import get_provider


@st.cache_resource
def load_retriever(kind: str):
    r = build_retriever(kind)
    chunks = ingest_dir(settings.ragbench_data_dir)
    r.index(chunks)
    return r


def main() -> None:
    st.set_page_config(page_title="rag-bench", layout="wide")
    st.title("rag-bench")
    st.caption("Hybrid retrieval · multi-provider LLMs · RAGAS-style eval")

    with st.sidebar:
        retriever_kind = st.selectbox("Retriever", ["hybrid", "bm25", "dense"], index=0)
        reranker_kind = st.selectbox("Reranker", ["none", "cohere"], index=0)
        provider = st.selectbox("Provider", ["openai", "anthropic", "gemini"], index=0)
        model = st.text_input("Model (blank = provider default)", value="")
        top_k = st.slider("top_k", 1, 20, 10)
        rerank_top_k = st.slider("rerank_top_k", 1, 10, 5)

    q = st.text_input("Question", placeholder="What is retrieval-augmented generation?")
    if st.button("Ask", type="primary") and q.strip():
        with st.spinner("Retrieving + generating..."):
            r = load_retriever(retriever_kind)
            rr = build_reranker(reranker_kind)
            p = get_provider(provider)
            ans = answer_query(q, r, rr, p, model or None, top_k, rerank_top_k)

        st.subheader("Answer")
        st.write(ans.answer)
        st.caption(f"provider={ans.provider} · model={ans.model} · {ans.latency_ms:.0f}ms")

        st.subheader("Citations")
        for h in ans.contexts:
            with st.expander(f"{h.chunk.doc_id}::{h.chunk.chunk_id}  (score={h.score:.3f})"):
                st.write(h.chunk.text)


if __name__ == "__main__":
    main()
