"""Table helpers: numeric cell parsing, unit handling and table -> text serialisation.

Tables are serialised row-by-row with the header repeated ("Revenue | 2024: 1,200 | 2023: 1,000")
so that each row stays self-describing after chunking, instead of being flattened into a paragraph.
"""
from __future__ import annotations

import re
from typing import Optional

from docwise.types import TableData

_NUM = re.compile(r"^\(?-?[\$₹€£]?\s*-?\d[\d,]*(\.\d+)?\s*%?\)?$")

SCALE_WORDS = {
    "thousand": 1e3, "thousands": 1e3, "k": 1e3,
    "lakh": 1e5, "lakhs": 1e5, "lac": 1e5,
    "million": 1e6, "millions": 1e6, "mn": 1e6, "m": 1e6,
    "crore": 1e7, "crores": 1e7, "cr": 1e7,
    "billion": 1e9, "billions": 1e9, "bn": 1e9, "b": 1e9,
    "trillion": 1e12, "tn": 1e12,
}


def parse_number(cell: str) -> Optional[float]:
    """Parse '1,234.5', '(1,234)', '-3.2%', '$ 12' -> float. Parenthesised values are negative.
    Returns None for non-numeric cells. Percent signs are stripped (value stays in percent units)."""
    if cell is None:
        return None
    s = str(cell).strip().replace("−", "-")
    if not s or not _NUM.match(s):
        return None
    neg = s.startswith("(") and s.endswith(")")
    s = re.sub(r"[()\$₹€£,%\s]", "", s)
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


def unit_scale(units: str) -> tuple[float, str]:
    """Map a unit hint like 'in millions' / '₹ crore' to (multiplier, label)."""
    if not units:
        return 1.0, ""
    u = units.lower()
    for w, m in sorted(SCALE_WORDS.items(), key=lambda kv: -len(kv[0])):
        if len(w) > 2 and re.search(rf"\b{w}\b", u):
            return m, w
    if "%" in u or "percent" in u:
        return 1.0, "percent"
    return 1.0, ""


def table_to_text(table: TableData, start: int = 0, end: Optional[int] = None) -> str:
    """Self-describing linearisation used for embedding/BM25 indexing."""
    rows = table.rows[start:end]
    head = [h or f"col{i+1}" for i, h in enumerate(table.header)]
    lines = []
    if table.caption:
        lines.append(f"Table: {table.caption}")
    if table.units:
        lines.append(f"Units: {table.units}")
    for r in rows:
        if not any(r):
            continue
        label = r[0] if r else ""
        cells = []
        for i, c in enumerate(r[1:], start=1):
            if c:
                h = head[i] if i < len(head) else f"col{i+1}"
                cells.append(f"{h}: {c}")
        lines.append(f"{label} | " + " | ".join(cells) if cells else label)
    return "\n".join(lines)


def numeric_profile(table: TableData) -> dict:
    """Share of numeric cells – useful to decide whether a table supports calculations."""
    cells = [c for r in table.rows for c in r[1:]]
    nums = [parse_number(c) for c in cells]
    n_num = sum(v is not None for v in nums)
    return {"cells": len(cells), "numeric_cells": n_num, "numeric_ratio": (n_num / len(cells)) if cells else 0.0}
