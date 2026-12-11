from typing import Any

import numpy as np

from sec_rag.embed import build_bm25_index, tokenize
from sec_rag.generate import build_context
from sec_rag.retrieve import rerank, retrieve


def make_chunk(text: str) -> dict[str, str]:
    return {
        "text": text,
        "Company": "Apple Inc.",
        "Form": "10-K",
        "Period of report": "2025-09-27",
    }


class FakeVectorStore:
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def query(self, query_texts: list[str], n_results: int) -> dict[str, Any]:
        docs = self.texts[:n_results]
        metas = [{"Company": "Apple Inc.", "Form": "10-K", "Period": "2025-09-27"}] * len(docs)
        return {"documents": [docs], "metadatas": [metas]}


class FakeReranker:
    """Scores a pair by how many characters of the passage are 'z'."""

    def predict(self, pairs: list[list[str]]) -> np.ndarray:
        return np.array([float(p[1].count("z")) for p in pairs])


def test_tokenize_lowercases_and_strips_punctuation() -> None:
    assert tokenize("Apple's R&D: 166,000 employees!") == [
        "apple", "s", "r", "d", "166", "000", "employees",
    ]


def test_tokenize_is_symmetric_for_query_and_corpus() -> None:
    assert tokenize("Net Income") == tokenize("net income")


def test_bm25_ranks_literal_match_first() -> None:
    chunks = [
        make_chunk("the company designs smartphones and wearables"),
        make_chunk("total employees were approximately 166000 worldwide"),
        make_chunk("risk factors include supply chain disruption"),
    ]
    bm25 = build_bm25_index(chunks)
    scores = bm25.get_scores(tokenize("how many employees"))
    assert int(np.argmax(scores)) == 1


def test_retrieve_dedupes_chunks_found_by_both_searches() -> None:
    chunks = [
        make_chunk("employees headcount 166000"),
        make_chunk("revenue grew in services"),
        make_chunk("unrelated legal proceedings text"),
    ]
    bm25 = build_bm25_index(chunks)
    store = FakeVectorStore([c["text"] for c in chunks])

    result = retrieve("employees headcount", store, bm25, chunks, n_results=3)

    texts = [c["text"] for c in result]
    assert len(texts) == len(set(texts)) == 3


def test_retrieve_bm25_chunks_use_vector_store_metadata_shape() -> None:
    chunks = [make_chunk("only chunk")]
    bm25 = build_bm25_index(chunks)
    store = FakeVectorStore([])

    result = retrieve("only", store, bm25, chunks, n_results=1)

    assert result == [
        {"text": "only chunk",
         "meta": {"Company": "Apple Inc.", "Form": "10-K", "Period": "2025-09-27"}}
    ]


def test_rerank_orders_by_score_and_truncates() -> None:
    candidates = [{"text": "a"}, {"text": "zzz"}, {"text": "zz"}]
    top = rerank("q", candidates, FakeReranker(), top_n=2)
    assert [c["text"] for c in top] == ["zzz", "zz"]
    assert top[0]["score"] == 3.0


def test_build_context_labels_each_chunk() -> None:
    chunks = [
        {"text": "first", "meta": {"Company": "Apple Inc.", "Form": "10-K", "Period": "2025-09-27"}},
        {"text": "second", "meta": {"Company": "Apple Inc.", "Form": "10-K", "Period": "2025-09-27"}},
    ]
    assert build_context(chunks) == (
        "Apple Inc. | 10-K | 2025-09-27\nfirst\n\nApple Inc. | 10-K | 2025-09-27\nsecond"
    )
