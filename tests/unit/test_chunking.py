from docwise.chunking.chunkers import (ChunkingConfig, FixedSizeChunker, RecursiveChunker, TokenCounter,
                                       truncation_report)
from docwise.ingestion.pdf_parser import PDFParser
from docwise.preprocessing.cleaner import clean_document
from docwise.types import PageContent, ParsedDocument

TC = TokenCounter(None)  # regex fallback: deterministic, no download


def _doc(n_pages=3, words=300):
    pages = []
    for i in range(1, n_pages + 1):
        body = " ".join(f"word{i}_{k}." if k % 15 == 14 else f"word{i}_{k}" for k in range(words))
        blocks = [{"text": f"Section {i}", "is_heading": True}, {"text": body, "is_heading": False}]
        pages.append(PageContent(page=i, text=f"Section {i}\n\n{body}", blocks=blocks))
    return ParsedDocument(doc_id="d1", filename="f.pdf", sha256="x", n_pages=n_pages, size_bytes=1, pages=pages)


def test_fixed_chunks_respect_size_overlap_and_pages():
    cfg = ChunkingConfig("fixed", chunk_size=100, overlap=20)
    chunks = FixedSizeChunker(cfg, TC).chunk(_doc())
    assert all(c.n_tokens <= 100 for c in chunks)
    assert chunks[0].page_start == 1 and chunks[-1].page_end == 3
    a, b = chunks[0].text.split(), chunks[1].text.split()
    assert set(a[-5:]) & set(b[:30])  # overlap present
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_recursive_chunks_follow_sections():
    cfg = ChunkingConfig("recursive", chunk_size=120, overlap=0)
    chunks = RecursiveChunker(cfg, TC).chunk(_doc())
    assert all(TC.count(c.text) <= 130 for c in chunks)
    assert {c.section for c in chunks} == {"Section 1", "Section 2", "Section 3"}
    assert all(c.page_start == c.page_end for c in chunks)  # no chunk crosses a section/page boundary here
    assert all(c.text.startswith("Section") or c.text.startswith("[Section") for c in chunks)
    assert all(c.metadata["strategy"] == "recursive" for c in chunks if c.content_type == "text")


def test_tables_become_structured_chunks_with_header(pdfs):
    doc = clean_document(PDFParser(ocr_enabled=False).parse(pdfs["annual_report"]))
    chunks = RecursiveChunker(ChunkingConfig("recursive", 256, 32, table_rows_per_chunk=2), TC).chunk(doc)
    tab = [c for c in chunks if c.content_type == "table"]
    assert len(tab) == 2  # 4 rows / 2 rows per chunk
    for c in tab:
        assert c.table_id and c.page_start == 2 and "Revenue:" in c.text and c.metadata["units"]
    assert "2025 | Revenue: 240" in tab[1].text


def test_truncation_report():
    chunks = FixedSizeChunker(ChunkingConfig("fixed", 300, 0), TC).chunk(_doc(1, 600))
    rep = truncation_report(chunks, 256)
    assert rep["n_truncated"] >= 1 and rep["pct_tokens_truncated"] > 0
