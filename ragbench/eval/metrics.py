from __future__ import annotations
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from ..schemas import Answer, EvalResult
from ..providers.base import LLMProvider
from ..config import settings
from ..prompts import (
    FAITHFULNESS_SYSTEM,
    FAITHFULNESS_USER_TMPL,
    CLAIM_EXTRACTION_SYSTEM,
    RELEVANCE_SYSTEM,
    RELEVANCE_USER_TMPL,
)


_EMBED: SentenceTransformer | None = None


def _embedder() -> SentenceTransformer:
    global _EMBED
    if _EMBED is None:
        _EMBED = SentenceTransformer(settings.embed_model)
    return _EMBED


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _extract_claims(answer: str, judge: LLMProvider) -> list[str]:
    raw = judge.complete(CLAIM_EXTRACTION_SYSTEM, answer, temperature=0.0)
    return [c.strip(" -\t") for c in raw.splitlines() if c.strip()]


def _entails(premise: str, claim: str, judge: LLMProvider) -> bool:
    verdict = judge.complete(
        FAITHFULNESS_SYSTEM,
        FAITHFULNESS_USER_TMPL.format(premise=premise, claim=claim),
        temperature=0.0,
    ).strip().upper()
    return verdict.startswith("YES")


def faithfulness(ans: Answer, judge: LLMProvider) -> float:
    if not ans.answer.strip() or not ans.contexts:
        return 0.0
    premise = "\n\n".join(r.chunk.text for r in ans.contexts)
    claims = _extract_claims(ans.answer, judge)
    if not claims:
        return 0.0
    supported = sum(1 for c in claims if _entails(premise, c, judge))
    return supported / len(claims)


def answer_relevance(ans: Answer, judge: LLMProvider) -> float:
    raw = judge.complete(
        RELEVANCE_SYSTEM,
        RELEVANCE_USER_TMPL.format(question=ans.question, answer=ans.answer),
        temperature=0.0,
    ).strip()
    m = re.search(r"[01](?:\.\d+)?", raw)
    if not m:
        return 0.0
    return max(0.0, min(1.0, float(m.group())))


def _embed(texts: list[str]) -> np.ndarray:
    return np.asarray(_embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False))


def context_precision(ans: Answer, ground_truth: str) -> float:
    if not ans.contexts:
        return 0.0
    gt = _embed([ground_truth])[0]
    ctx = _embed([r.chunk.text for r in ans.contexts])
    sims = ctx @ gt
    relevant = (sims > 0.5).astype(float)
    if relevant.sum() == 0:
        return 0.0
    precisions = []
    hit = 0
    for i, r in enumerate(relevant):
        if r:
            hit += 1
            precisions.append(hit / (i + 1))
    return float(np.mean(precisions)) if precisions else 0.0


def context_recall(ans: Answer, ground_truth: str, judge: LLMProvider) -> float:
    if not ans.contexts:
        return 0.0
    gt_claims = _extract_claims(ground_truth, judge)
    if not gt_claims:
        return 0.0
    premise = "\n\n".join(r.chunk.text for r in ans.contexts)
    covered = sum(1 for c in gt_claims if _entails(premise, c, judge))
    return covered / len(gt_claims)


def evaluate(ans: Answer, ground_truth: str, judge: LLMProvider) -> EvalResult:
    return EvalResult(
        faithfulness=faithfulness(ans, judge),
        answer_relevance=answer_relevance(ans, judge),
        context_precision=context_precision(ans, ground_truth),
        context_recall=context_recall(ans, ground_truth, judge),
    )
