from types import SimpleNamespace

from sec_rag.ingest import chunker, process_filing


class FakeSplitter:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def split_text(self, text: str) -> list[str]:
        self.calls.append(text)
        return [text[:1000], text[1000:]]


def test_small_blocks_merge_until_bucket_passes_500_chars() -> None:
    section = "\n\n".join(["a" * 200] * 3)  # 3 blocks, 200 chars each
    chunks = chunker(section, FakeSplitter())
    assert len(chunks) == 1
    assert chunks[0].count("a") == 600


def test_tail_is_not_lost() -> None:
    section = "\n\n".join(["b" * 300, "c" * 300, "tail"])
    chunks = chunker(section, FakeSplitter())
    assert chunks[-1].endswith("tail")


def test_oversized_block_goes_to_splitter() -> None:
    splitter = FakeSplitter()
    chunks = chunker("x" * 2500, splitter)
    assert splitter.calls == ["x" * 2500]
    assert chunks == ["x" * 1000, "x" * 1500]


def test_nbsp_normalised_and_chunks_stripped() -> None:
    chunks = chunker("hello\xa0world", FakeSplitter())
    assert chunks == ["hello world"]


def test_empty_section_yields_no_chunks_with_content() -> None:
    assert all(c == "" for c in chunker("", FakeSplitter()))


def test_process_filing_tags_every_chunk_with_metadata() -> None:
    sections = {"Item 1": "alpha " * 120, "Item 7": "beta " * 120}

    class Filing(SimpleNamespace):
        def __getitem__(self, key: str) -> str:
            return sections[key]

    filing = Filing(
        company="Apple Inc.",
        period_of_report="2025-09-27",
        form="10-K",
        items=list(sections),
    )
    rows = process_filing(filing, FakeSplitter())

    assert {r["item"] for r in rows} == {"Item 1", "Item 7"}
    for r in rows:
        assert r["Company"] == "Apple Inc."
        assert r["Form"] == "10-K"
        assert r["Period of report"] == "2025-09-27"
        assert r["text"] in r["complete"]
