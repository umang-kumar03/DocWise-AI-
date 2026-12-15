"""Chunking strategies.

Strategy A – FixedSizeChunker: sliding window of N tokens with overlap over the whole document,
             page boundaries tracked through character offsets.
Strategy B – RecursiveChunker (structure-aware): packs paragraphs/blocks under their current
             heading up to N tokens; oversize paragraphs are split by sentence, then by tokens.

Tables never go through the text splitters: they become their own chunks (rows grouped, header
repeated in every chunk) so row/column relationships survive. Visual descriptions produced by
the multimodal model become ``content_type="visual"`` chunks that point back to the page image.

Token counts use the embedding model's own tokenizer when available so chunk sizes are
model-compatible (MiniLM truncates at 256 word-pieces, BGE at 512). ``truncation_report`` lets
experiments disclose how much text would be truncated instead of hiding it.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Optional

from docwise.preprocessing.tables import table_to_text
from docwise.types import Chunk, ParsedDocument

_SENT_SPLIT = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z0-9(\"'])")


# --------------------------------------------------------------------------- tokens
class TokenCounter:
    """Counts tokens with a Hugging Face fast tokenizer; falls back to a word heuristic."""

    def __init__(self, tokenizer_name: Optional[str] = "sentence-transformers/all-MiniLM-L6-v2"):
        self.tok = None
        if tokenizer_name:
            try:
                from transformers import AutoTokenizer
                self.tok = AutoTokenizer.from_pretrained(tokenizer_name)
                self.tok.model_max_length = 10**9  # we only count; never truncate here
            except Exception:  # noqa: BLE001 - offline / not downloaded
                self.tok = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.tok is not None:
            return len(self.tok.encode(text, add_special_tokens=False))
        return len(re.findall(r"\w+|[^\w\s]", text))

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Character spans of each token."""
        if self.tok is not None:
            enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
            return [tuple(o) for o in enc["offset_mapping"]]
        return [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)]


@lru_cache(maxsize=4)
def get_token_counter(name: Optional[str] = "sentence-transformers/all-MiniLM-L6-v2") -> TokenCounter:
    return TokenCounter(name)


# --------------------------------------------------------------------------- helpers
@dataclass
class ChunkingConfig:
    strategy: str = "recursive"      # fixed | recursive
    chunk_size: int = 256
    overlap: int = 32
    table_rows_per_chunk: int = 25

    @property
    def name(self) -> str:
        return f"{self.strategy}-{self.chunk_size}"


def _mk_id(doc_id: str, kind: str, n: int) -> str:
    return f"{doc_id}_{kind}{n:05d}"


def table_chunks(doc: ParsedDocument, tc: TokenCounter, rows_per_chunk: int, max_tokens: int) -> list[Chunk]:
    out: list[Chunk] = []
    n = 0
    for p in doc.pages:
        for t in p.tables:
            start = 0
            while start < len(t.rows):
                step = rows_per_chunk
                while True:
                    text = table_to_text(t, start, start + step)
                    ntok = tc.count(text)
                    if ntok <= max_tokens or step == 1:
                        break
                    step = max(1, step // 2)
                out.append(Chunk(chunk_id=_mk_id(doc.doc_id, "t", n), doc_id=doc.doc_id, filename=doc.filename,
                                 text=text, page_start=t.page, page_end=t.page, content_type="table",
                                 section=t.caption[:120], table_id=t.table_id, bbox=t.bbox, n_tokens=ntok,
                                 metadata={"row_start": start, "row_end": min(start + step, len(t.rows)),
                                           "units": t.units, "n_rows_total": len(t.rows)}))
                n += 1
                start += step
    return out


def visual_chunks(doc: ParsedDocument, tc: TokenCounter) -> list[Chunk]:
    out = []
    for p in doc.pages:
        if p.visual_description or p.is_visual:
            # Preserve an addressable page even with visual generation disabled.
            caption = next((line for line in p.text.splitlines()
                            if re.search(r"\b(?:fig(?:ure)?|graph|chart|diagram)\b", line, re.I)), "")
            body = p.visual_description or caption or p.text.strip()[:400] or "Image without searchable text"
            text = f"Visual content on page {p.page}: {body}"
            out.append(Chunk(chunk_id=_mk_id(doc.doc_id, "v", p.page), doc_id=doc.doc_id, filename=doc.filename,
                             text=text, page_start=p.page, page_end=p.page, content_type="visual",
                             image_ref=f"page:{p.page}", n_tokens=tc.count(text),
                             metadata={"visual_reason": p.visual_reason, "ocr": p.ocr_used, "caption": caption[:300],
                                       "described": bool(p.visual_description)}))
    return out


# --------------------------------------------------------------------------- strategy A
class FixedSizeChunker:
    def __init__(self, cfg: ChunkingConfig, token_counter: TokenCounter | None = None):
        self.cfg = cfg
        self.tc = token_counter or get_token_counter()

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        parts, starts, pos = [], [], 0
        for p in doc.pages:
            starts.append(pos)
            parts.append(p.text)
            pos += len(p.text) + 2
        full = "\n\n".join(parts)
        pages = [p.page for p in doc.pages]
        offs = self.tc.offsets(full)
        size, ov = self.cfg.chunk_size, min(self.cfg.overlap, self.cfg.chunk_size // 2)
        out: list[Chunk] = []
        i, n = 0, 0
        while i < len(offs):
            j = min(i + size, len(offs))
            c0, c1 = offs[i][0], offs[j - 1][1]
            text = full[c0:c1].strip()
            if text:
                ps = pages[bisect.bisect_right(starts, c0) - 1]
                pe = pages[bisect.bisect_right(starts, max(c1 - 1, c0)) - 1]
                out.append(Chunk(chunk_id=_mk_id(doc.doc_id, "c", n), doc_id=doc.doc_id, filename=doc.filename,
                                 text=text, page_start=ps, page_end=pe, n_tokens=j - i,
                                 metadata={"strategy": "fixed", "char_span": [c0, c1]}))
                n += 1
            if j == len(offs):
                break
            i = j - ov
        out += table_chunks(doc, self.tc, self.cfg.table_rows_per_chunk, max(size, 128))
        out += visual_chunks(doc, self.tc)
        return out


# --------------------------------------------------------------------------- strategy B
class RecursiveChunker:
    def __init__(self, cfg: ChunkingConfig, token_counter: TokenCounter | None = None):
        self.cfg = cfg
        self.tc = token_counter or get_token_counter()

    def _split_long(self, text: str, size: int) -> list[str]:
        """Paragraph too long -> sentences -> token windows."""
        sents = [s for s in _SENT_SPLIT.split(text) if s.strip()]
        pieces: list[str] = []
        cur, cur_tok = [], 0
        for s in sents:
            st = self.tc.count(s)
            if st > size:
                if cur:
                    pieces.append(" ".join(cur)); cur, cur_tok = [], 0
                offs = self.tc.offsets(s)
                for k in range(0, len(offs), size):
                    seg = offs[k:k + size]
                    pieces.append(s[seg[0][0]:seg[-1][1]])
                continue
            if cur_tok + st > size and cur:
                pieces.append(" ".join(cur)); cur, cur_tok = [], 0
            cur.append(s); cur_tok += st
        if cur:
            pieces.append(" ".join(cur))
        return pieces

    def _units(self, doc: ParsedDocument) -> Iterable[tuple[str, int, bool]]:
        """Yield (text, page, is_heading) units in reading order."""
        for p in doc.pages:
            blocks = p.blocks or ([{"text": t, "is_heading": False} for t in p.text.split("\n\n")] if p.text else [])
            for b in blocks:
                t = b["text"].strip()
                if not t:
                    continue
                if b.get("is_heading"):
                    yield re.sub(r"\s*\n\s*", " ", t), p.page, True
                    continue
                for para in re.split(r"\n\s*\n", t):
                    para = re.sub(r"\s*\n\s*", " ", para).strip()
                    if para:
                        yield para, p.page, False

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        size, ov = self.cfg.chunk_size, self.cfg.overlap
        out: list[Chunk] = []
        buf: list[tuple[str, int, int, bool]] = []  # (text, page, tokens, is_heading)
        buf_tok, sec, n = 0, "", 0

        def has_body() -> bool:
            return any(not h for *_, h in buf)

        def flush(carry: bool):
            nonlocal buf, buf_tok, n
            if not has_body():
                return  # never emit heading-only chunks; headings stay attached to the next body text
            body = "\n".join(t for t, *_ in buf)
            text = body if (not sec or sec in body) else f"[{sec}]\n{body}"
            out.append(Chunk(chunk_id=_mk_id(doc.doc_id, "c", n), doc_id=doc.doc_id, filename=doc.filename,
                             text=text, page_start=buf[0][1], page_end=buf[-1][1], section=sec,
                             n_tokens=self.tc.count(text), metadata={"strategy": "recursive"}))
            n += 1
            last = buf[-1]
            if carry and ov > 0 and not last[3] and last[2] <= ov:
                buf, buf_tok = [last], last[2]
            else:
                buf, buf_tok = [], 0

        for text, page, is_heading in self._units(doc):
            ntok = self.tc.count(text)
            if is_heading:
                if has_body():
                    flush(carry=False)
                sec = text[:120]
                buf.append((text, page, ntok, True)); buf_tok += ntok
                continue
            budget = max(size - (self.tc.count(f"[{sec}]") + 1 if sec else 0), size // 2)
            pieces = [text] if ntok <= budget else self._split_long(text, budget)
            for piece in pieces:
                pt = self.tc.count(piece) if len(pieces) > 1 else ntok
                if buf_tok + pt > budget and has_body():
                    flush(carry=True)
                buf.append((piece, page, pt, False)); buf_tok += pt
        if buf and not has_body():
            buf.append(("", buf[-1][1], 0, False))  # trailing headings (e.g. a lone figure caption) are kept
        flush(carry=False)
        out += table_chunks(doc, self.tc, self.cfg.table_rows_per_chunk, max(size, 128))
        out += visual_chunks(doc, self.tc)
        return out


def make_chunker(cfg: ChunkingConfig, token_counter: TokenCounter | None = None):
    if cfg.strategy == "fixed":
        return FixedSizeChunker(cfg, token_counter)
    if cfg.strategy == "recursive":
        return RecursiveChunker(cfg, token_counter)
    raise ValueError(f"unknown chunking strategy {cfg.strategy!r}")


def truncation_report(chunks: list[Chunk], max_seq_length: int) -> dict:
    """How many chunks exceed an embedding model's max sequence length (would be truncated)."""
    over = [c for c in chunks if c.n_tokens > max_seq_length - 2]
    lost = sum(c.n_tokens - (max_seq_length - 2) for c in over)
    total = sum(c.n_tokens for c in chunks) or 1
    return {"n_chunks": len(chunks), "n_truncated": len(over), "pct_tokens_truncated": round(100 * lost / total, 2)}
