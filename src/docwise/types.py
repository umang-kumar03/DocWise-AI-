"""Core data structures shared by every stage of the pipeline.

They are plain dataclasses (no framework dependency) so the RAG core can be used from
notebooks, FastAPI and Streamlit identically.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class TableData:
    table_id: str
    page: int                       # 1-based page number
    header: list[str]
    rows: list[list[str]]
    bbox: Optional[tuple[float, float, float, float]] = None
    caption: str = ""               # nearest heading/caption text above the table
    units: str = ""                 # detected unit hint, e.g. "in millions", "₹ crore"

    def to_markdown(self, max_rows: int | None = None) -> str:
        rows = self.rows if max_rows is None else self.rows[:max_rows]
        ncol = max([len(self.header)] + [len(r) for r in rows]) if (self.header or rows) else 0
        if ncol == 0:
            return ""
        def fmt(r):
            r = list(r) + [""] * (ncol - len(r))
            return "| " + " | ".join(str(c).replace("\n", " ").replace("|", "/").strip() for c in r) + " |"
        header = self.header if self.header else [f"col{i+1}" for i in range(ncol)]
        lines = [fmt(header), "| " + " | ".join(["---"] * ncol) + " |"]
        lines += [fmt(r) for r in rows]
        return "\n".join(lines)

    def to_dataframe(self):
        import pandas as pd

        ncol = max([len(self.header)] + [len(r) for r in self.rows]) if (self.header or self.rows) else 0
        header = list(self.header) + [f"col{i+1}" for i in range(len(self.header), ncol)]
        # make header unique
        seen: dict[str, int] = {}
        uniq = []
        for h in header:
            h = h or "col"
            seen[h] = seen.get(h, 0) + 1
            uniq.append(h if seen[h] == 1 else f"{h}_{seen[h]}")
        rows = [list(r) + [""] * (ncol - len(r)) for r in self.rows]
        return pd.DataFrame(rows, columns=uniq)


@dataclass
class ImageInfo:
    image_id: str
    page: int
    bbox: Optional[tuple[float, float, float, float]] = None
    width: int = 0
    height: int = 0
    area_ratio: float = 0.0


@dataclass
class PageContent:
    page: int                       # 1-based
    text: str
    blocks: list[dict] = field(default_factory=list)   # {"text","bbox","is_heading","font_size"}
    tables: list[TableData] = field(default_factory=list)
    images: list[ImageInfo] = field(default_factory=list)
    n_drawings: int = 0
    is_visual: bool = False         # chart/diagram/figure-heavy page
    visual_reason: str = ""
    ocr_used: bool = False
    visual_description: str = ""    # filled by multimodal analysis (cached)


@dataclass
class ParsedDocument:
    doc_id: str                     # sha256 of file bytes (first 16 hex chars)
    filename: str
    sha256: str
    n_pages: int
    size_bytes: int
    pages: list[PageContent]
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def n_tables(self) -> int:
        return sum(len(p.tables) for p in self.pages)

    @property
    def n_visual_pages(self) -> int:
        return sum(1 for p in self.pages if p.is_visual)

    def summary(self) -> dict:
        return {
            "doc_id": self.doc_id, "filename": self.filename, "n_pages": self.n_pages,
            "size_bytes": self.size_bytes, "n_tables": self.n_tables,
            "n_images": sum(len(p.images) for p in self.pages),
            "n_visual_pages": self.n_visual_pages,
            "ocr_pages": sum(1 for p in self.pages if p.ocr_used),
            "warnings": self.warnings,
        }


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    text: str
    page_start: int
    page_end: int
    content_type: str = "text"      # text | table | visual
    section: str = ""
    table_id: Optional[str] = None
    image_ref: Optional[str] = None # e.g. "page:5" -> page image can be re-rendered on demand
    bbox: Optional[tuple[float, float, float, float]] = None
    n_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def page_label(self) -> str:
        return f"p.{self.page_start}" if self.page_start == self.page_end else f"pp.{self.page_start}-{self.page_end}"


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float                    # final score used for ordering (RRF score or rerank logit)
    rank: int
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None

    def debug(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id, "doc": self.chunk.filename, "page": self.chunk.page_label,
            "type": self.chunk.content_type, "rank": self.rank, "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank, "rrf_score": self.rrf_score, "rerank_score": self.rerank_score,
        }


@dataclass
class Citation:
    source_id: str                  # "S1", "S2", ... as shown to the LLM
    doc_id: str
    filename: str
    page_start: int
    page_end: int
    content_type: str
    excerpt: str
    chunk_id: str
    table_markdown: Optional[str] = None
    image_ref: Optional[str] = None


@dataclass
class Answer:
    question: str
    answer: str
    status: str                     # answered | insufficient_evidence | error
    citations: list[Citation] = field(default_factory=list)
    calculation: Optional[dict] = None
    evidence: list[RetrievedChunk] = field(default_factory=list)
    retrieval_debug: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    task: str = "qa"
    tables: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "question": self.question, "answer": self.answer, "status": self.status, "task": self.task, "tables": self.tables,
            "citations": [asdict(c) for c in self.citations], "calculation": self.calculation,
            "evidence": [{**r.debug(), "text": r.chunk.text[:1200]} for r in self.evidence],
            "retrieval_debug": self.retrieval_debug, "timings_ms": self.timings_ms,
            "usage": self.usage, "warnings": self.warnings,
        }
