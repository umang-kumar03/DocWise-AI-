"""Text cleaning: header/footer removal, de-hyphenation, whitespace and control-character normalisation.

Headers/footers are detected statistically: a short line that appears (after replacing digits,
so "Page 3" == "Page 7") on at least ``min_ratio`` of pages, in the first/last lines of a page.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from docwise.types import ParsedDocument

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_MULTI_SPACE = re.compile(r"[ \t ]+")
_MULTI_NL = re.compile(r"\n{3,}")
_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "’": "'",
              "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "­": ""}


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    for k, v in _LIGATURES.items():
        text = text.replace(k, v)
    text = _CTRL.sub(" ", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


def _line_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def detect_repeated_lines(page_texts: list[str], min_ratio: float = 0.5, edge_lines: int = 3) -> set[str]:
    """Return normalised keys of lines that behave like running headers/footers."""
    n = len(page_texts)
    if n < 3:
        return set()
    counter: Counter[str] = Counter()
    for t in page_texts:
        lines = [ln for ln in t.split("\n") if ln.strip()]
        edges = lines[:edge_lines] + lines[-edge_lines:]
        counter.update({_line_key(ln) for ln in edges if len(ln.strip()) <= 120})
    return {k for k, c in counter.items() if c / n >= min_ratio and k.strip("# ")}


def strip_lines(text: str, keys: set[str]) -> str:
    if not keys:
        return text
    return "\n".join(ln for ln in text.split("\n") if _line_key(ln) not in keys)


def clean_document(doc: ParsedDocument, header_footer_min_ratio: float = 0.5) -> ParsedDocument:
    """Clean a parsed document in place (page text + block text) and return it."""
    keys = detect_repeated_lines([p.text for p in doc.pages], header_footer_min_ratio)
    # Variable measurements can look like page furniture after digit masking.
    keys = {k for k in keys if "#" not in k or re.fullmatch(r"(?:page )?#(?: of #)?", k)}
    # explicit page labels ("Page 3", "3 of 10") are removed; bare numbers are kept (chart labels, table values)
    for p in doc.pages:
        new_blocks = []
        for b in p.blocks:
            t = normalize_text(strip_lines(b["text"], keys))
            if not t or re.fullmatch(r"page\s*\d{1,4}(\s*of\s*\d{1,4})?|\d{1,4}\s*of\s*\d{1,4}", t, re.I):
                continue
            b = dict(b, text=t)
            new_blocks.append(b)
        p.blocks = new_blocks
        p.text = "\n\n".join(b["text"] for b in new_blocks)
    doc.metadata["removed_header_footer_patterns"] = sorted(keys)[:20]
    return doc
