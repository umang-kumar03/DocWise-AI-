"""Bounded context recovery. Never search outside the active document selection."""

import re
from dataclasses import replace

from docwise.types import Chunk, RetrievedChunk

ALIASES = (
    (r"\b(?:revenues?|consolidated sales)\b", "total net sales"),
    (r"\boperating profit\b", "operating income"),
    (r"\bnet (?:earnings|profit)\b", "net income"),
    (r"\b(?:eligibility|eligible)\b", "qualifying requirements"),
    (r"\b(?:limitations|shortcomings)\b", "constraints limitations"),
    (r"\b(?:objectives?|purpose)\b", "aim goal"),
    (r"\b(?:approach|methodology)\b", "method"),
    (r"\b(?:fees?|charges?)\b", "cost charges"),
)


def reformulate(query):
    for pattern, other in ALIASES:
        if re.search(pattern, query, re.I):
            return re.sub(pattern, other, query, flags=re.I)
    shorter = re.sub(r"\b(what|was|were|the|how|is|are|please)\b|[?]", " ", query, flags=re.I)
    return " ".join(shorter.split()) or query


def quoted_span(query, docs, selected):
    """Locate long exact quotes in the cleaned page, even across chunk boundaries."""
    quotes = re.findall(r'["“]([^"”]{15,240})["”]', query)
    if len(quotes) != 1:
        return []
    tokens = re.findall(r"\w+", quotes[0])
    if len(tokens) < 4:
        return []
    pattern = re.compile(r"\b" + r"\W+".join(map(re.escape, tokens)) + r"\b", re.I)
    hits = []
    for doc_id in sorted(selected):
        doc = docs[doc_id]
        for page in doc.pages:
            found = pattern.search(page.text)
            if not found:
                continue
            excerpt = page.text[max(0, found.start() - 180) : found.end() + 450]
            chunk = Chunk(
                f"{doc_id}:quote:{page.page}:{found.start()}",
                doc_id,
                doc.filename,
                excerpt,
                page.page,
                page.page,
                metadata={"match": found[0], "offset": found.start()},
            )
            hits.append(RetrievedChunk(chunk, 1, len(hits) + 1))
            if len(hits) >= 3:
                return hits
    return hits


def enrich(evidence, chunks, limit=2):
    """Add adjacent same-section text or continuation rows to already relevant anchors."""
    seen = {e.chunk.chunk_id for e in evidence}
    extra = []
    for rc in evidence[:3]:
        c = rc.chunk
        siblings = chunks.get(c.doc_id, [])
        pos = next((i for i, x in enumerate(siblings) if x.chunk_id == c.chunk_id), None)
        if pos is None:
            continue
        for idx in [pos + 1, pos - 1]:
            if not 0 <= idx < len(siblings):
                continue
            other = siblings[idx]
            if other.chunk_id in seen or other.content_type != c.content_type:
                continue
            if c.content_type == "table":
                if c.table_id != other.table_id and (not c.section or c.section not in other.section):
                    continue
            elif other.section != c.section or other.content_type != "text":
                continue
            seen.add(other.chunk_id)
            extra.append(RetrievedChunk(other, 0, len(evidence) + len(extra) + 1))
            if len(extra) == limit:
                return extra
    return extra


def merge(first, second, limit):
    ordered = {}
    for group in zip(first, second):
        for rc in group:
            ordered.setdefault(rc.chunk.chunk_id, rc)
    for rc in first + second:
        ordered.setdefault(rc.chunk.chunk_id, rc)
    return [replace(rc, rank=i) for i, rc in enumerate(list(ordered.values())[:limit], 1)]
