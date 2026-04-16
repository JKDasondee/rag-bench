from ragbench.ingest.chunker import chunk_text


def test_chunk_text_basic():
    text = " ".join(str(i) for i in range(2000))
    chunks = chunk_text(text, doc_id="t", size=512, overlap=64)
    assert len(chunks) > 1
    assert all(c.doc_id == "t" for c in chunks)
    assert all(c.chunk_id.startswith("t::") for c in chunks)


def test_chunk_text_empty():
    assert chunk_text("", doc_id="x") == []


def test_chunk_text_overlap():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_text(text, doc_id="t", size=20, overlap=5)
    assert len(chunks) >= 2
    first_tail = chunks[0].text.split()[-5:]
    second_head = chunks[1].text.split()[:5]
    assert first_tail == second_head
