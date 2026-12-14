"""Selective multimodal page analysis with caching.

Only pages flagged as visual by the parser (charts, diagrams, figure-heavy pages) are sent to
the multimodal LLM, capped per document, and results are cached on disk keyed by
(document sha256, page, model) so the paid API is never called twice for the same page.
Descriptions are indexed as ``visual`` chunks that keep a reference to the original page image,
which is re-rendered and attached at question time when a visual chunk is retrieved.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional

from docwise.generation.llm import LLMError, LLMProvider
from docwise.generation.prompts import VISUAL_ANALYSIS
from docwise.ingestion.pdf_parser import render_page_png
from docwise.types import ParsedDocument

log = logging.getLogger(__name__)


class VisualCache:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, sha: str, page: int, model: str) -> Path:
        key = hashlib.sha1(f"{sha}:{page}:{model}".encode()).hexdigest()
        return self.root / f"visual_{key}.json"

    def get(self, sha, page, model) -> Optional[dict]:
        p = self._path(sha, page, model)
        return json.loads(p.read_text()) if p.exists() else None

    def remove(self, sha, page, model) -> None:
        self._path(sha, page, model).unlink(missing_ok=True)

    def put(self, sha, page, model, data: dict) -> None:
        self._path(sha, page, model).write_text(json.dumps(data))


def describe_visual_json(data: dict) -> str:
    """Turn the structured JSON returned by the model into indexable text."""
    if not data.get("has_visual"):
        return ""
    parts = []
    for v in data.get("visuals", []):
        s = f"{v.get('type', 'visual')} chart" if v.get("type") not in ("diagram", "photo") else v.get("type", "")
        if v.get("title"):
            s += f" titled '{v['title']}'"
        if v.get("x_axis") or v.get("y_axis"):
            s += f"; x-axis: {v.get('x_axis', '')}; y-axis: {v.get('y_axis', '')}"
        if v.get("units"):
            s += f"; units: {v['units']}"
        if v.get("legend"):
            s += f"; legend: {', '.join(map(str, v['legend']))}"
        pts = v.get("data_points") or []
        if pts:
            s += "; values: " + ", ".join(
                f"{p.get('label')}={p.get('value')}{'' if p.get('exact') else ' (approx.)'}" for p in pts[:40])
        if v.get("trend"):
            s += f"; trend: {v['trend']}"
        if v.get("key_observations"):
            s += "; observations: " + " ".join(map(str, v["key_observations"]))
        s += f"; readability: {v.get('readability', 'unknown')}"
        parts.append(s)
    return " | ".join(parts)


def analyse_visual_pages(doc: ParsedDocument, pdf_path: Path, llm: LLMProvider, cache: VisualCache,
                         max_pages: int = 12, dpi: int = 110) -> dict:
    """Fill ``page.visual_description`` for up to ``max_pages`` visual pages. Returns stats."""
    stats = {"visual_pages": doc.n_visual_pages, "analysed": 0, "cached": 0, "skipped": 0, "errors": 0,
             "live_llm": llm.is_live, "input_tokens": 0, "output_tokens": 0}
    if not llm.is_live:
        stats["skipped"] = doc.n_visual_pages
        return stats
    budget = max_pages
    for p in doc.pages:
        if not p.is_visual:
            continue
        cached = cache.get(doc.sha256, p.page, llm.model)
        if cached is not None:
            p.visual_description = describe_visual_json(cached)
            stats["cached"] += 1
            continue
        if budget <= 0:
            stats["skipped"] += 1
            continue
        budget -= 1
        try:
            img = render_page_png(pdf_path, p.page, dpi=dpi)
            r = llm.generate(VISUAL_ANALYSIS, images=[img], json_mode=True, max_output_tokens=1500)
            data = r.json()
            cache.put(doc.sha256, p.page, llm.model, data)
            p.visual_description = describe_visual_json(data)
            stats["analysed"] += 1
            stats["input_tokens"] += r.input_tokens
            stats["output_tokens"] += r.output_tokens
        except (LLMError, ValueError) as e:
            log.warning("visual analysis failed on %s p.%d: %s", doc.filename, p.page, e)
            stats["errors"] += 1
    return stats
