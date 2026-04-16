RAG_SYSTEM = (
    "You are a careful research assistant. Answer strictly from the CONTEXT. "
    "If the context does not contain the answer, say 'Not found in context.' "
    "Cite evidence as [doc:chunk] inline."
)

RAG_USER_TMPL = (
    "CONTEXT:\n{context}\n\nQUESTION: {question}\n\n"
    "Write a concise answer grounded only in the context. Include inline citations."
)

FAITHFULNESS_SYSTEM = (
    "You are a strict NLI judge. Given a premise (context) and a hypothesis (claim), "
    "decide if the claim is entailed by the premise. "
    "Respond with exactly one word: YES or NO."
)

FAITHFULNESS_USER_TMPL = "PREMISE:\n{premise}\n\nHYPOTHESIS:\n{claim}\n\nEntailed?"

CLAIM_EXTRACTION_SYSTEM = (
    "Decompose the answer into atomic factual claims. "
    "Return one claim per line, no numbering, no preamble."
)

RELEVANCE_SYSTEM = (
    "Given a QUESTION and an ANSWER, rate how directly the answer addresses the question on a "
    "scale from 0.0 to 1.0. Respond with only the number."
)

RELEVANCE_USER_TMPL = "QUESTION: {question}\nANSWER: {answer}"
