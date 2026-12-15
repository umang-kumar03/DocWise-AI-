"""PDF parsing with PyMuPDF.

Per page we extract:
  * text blocks with bounding boxes and font sizes (headings detected by font size)
  * tables via ``page.find_tables()`` with header/rows preserved (not flattened to prose)
  * raster images (bbox + area ratio) and vector-drawing counts
  * a "visual page" flag (chart / diagram / figure-heavy) for selective multimodal analysis
  * OCR fallback for pages without a text layer (requires the ``tesseract`` binary)

Pages are processed one at a time so memory stays bounded for large documents.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import statistics
from pathlib import Path
from typing import Iterable, Union

import pymupdf

from docwise.types import ImageInfo, PageContent, ParsedDocument, TableData

log = logging.getLogger(__name__)

FIGURE_HINT = re.compile(r"\b(figure|fig\.|chart|graph|exhibit|plot|diagram)\s*[\dA-Z]", re.I)
UNIT_HINT = re.compile(
    r"(in\s+(?:thousands|millions|billions|crores?|lakhs?)|\((?:in\s+)?(?:\$|₹|rs\.?|usd|inr|eur)?\s*"
    r"(?:thousands|millions|billions|crores?|lakhs?|mn|bn|%)\)|₹\s*(?:crore|lakh)|percent(?:age)?\b|"
    r"\bbasis points\b|\$\s*(?:thousands|millions|billions))",
    re.I,
)


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def _tessdata_dir() -> str | None:
    if os.environ.get("TESSDATA_PREFIX"):
        return os.environ["TESSDATA_PREFIX"]
    for cand in ("/usr/share/tesseract-ocr/5/tessdata", "/usr/share/tesseract-ocr/4.00/tessdata",
                 "/usr/share/tessdata", "/opt/homebrew/share/tessdata", "/usr/local/share/tessdata"):
        if Path(cand).exists():
            return cand
    return None


def _clean_cell(c) -> str:
    if c is None:
        return ""
    return re.sub(r"\s+", " ", str(c)).strip()


def _detect_units(*texts: str) -> str:
    for t in texts:
        if not t:
            continue
        m = UNIT_HINT.search(t)
        if m:
            return m.group(0).strip()
    return ""


def _bbox_overlap_ratio(inner, outer) -> float:
    x0, y0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x1, y1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return ((x1 - x0) * (y1 - y0)) / area if area > 0 else 0.0


def column_order(blocks, width):
    """Reorder only runs with an empty central gutter and overlapping columns."""
    result, run = [], []

    def flush():
        left = [b for b in run if b["bbox"][2] < width/2]
        right = [b for b in run if b["bbox"][0] > width/2]
        if (len(left) >= 2 and len(right) >= 2 and
                all(len(b["text"].split()) >= 5 for b in run) and
                max(min(b["bbox"][1] for b in col) for col in (left,right)) <
                min(max(b["bbox"][3] for b in col) for col in (left,right))):
            for col in (left, right):
                result.extend(sorted(col,key=lambda b:b["bbox"][1]))
        else:
            result.extend(run)
        run.clear()

    for block in blocks:
        if block["bbox"][0] <= width/2 <= block["bbox"][2]:
            flush()
            result.append(block)
        else:
            run.append(block)
    flush()
    return result


def link_continuations(pages):
    for prev, page in zip(pages, pages[1:]):
        if not prev.tables or not page.tables:
            continue
        a, b = prev.tables[-1], page.tables[0]
        if (len(a.header) > 1 and a.header == b.header and any(a.header)
                and re.search(r"\bcontinu(?:ed|ation)\b", b.caption, re.I)
                and (not b.units or a.units == b.units)):
            b.units = b.units or a.units
            if a.caption and a.caption not in b.caption:
                b.caption = f"{a.caption} — {b.caption}"


class PDFParser:
    def __init__(self, ocr_enabled: bool = True, ocr_min_chars: int = 40, ocr_language: str = "eng",
                 visual_min_drawings: int = 25, visual_min_image_area: float = 0.12,
                 extract_tables: bool = True, max_drawings_scan: int = 4000):
        self.ocr_enabled = ocr_enabled and tesseract_available()
        self.ocr_min_chars = ocr_min_chars
        self.ocr_language = ocr_language
        self.visual_min_drawings = visual_min_drawings
        self.visual_min_image_area = visual_min_image_area
        self.extract_tables = extract_tables
        self.max_drawings_scan = max_drawings_scan

    @classmethod
    def from_settings(cls, settings) -> "PDFParser":
        ing = settings["ingestion"]
        return cls(ocr_enabled=ing["ocr_enabled"], ocr_min_chars=ing["ocr_min_chars_per_page"],
                   ocr_language=ing["ocr_language"], visual_min_drawings=ing["visual_page_min_drawings"],
                   visual_min_image_area=ing["visual_page_min_image_area"])

    # ------------------------------------------------------------------ public
    def parse(self, source: Union[str, Path, bytes], filename: str | None = None, doc_id: str | None = None,
              sha256: str | None = None, progress=None) -> ParsedDocument:
        if isinstance(source, (str, Path)):
            path = Path(source)
            doc = pymupdf.open(path)
            filename = filename or path.name
            size = path.stat().st_size
            if sha256 is None:
                from docwise.ingestion.validator import file_hash
                sha256 = file_hash(path.read_bytes())
        else:
            doc = pymupdf.open(stream=source, filetype="pdf")
            size = len(source)
            if sha256 is None:
                from docwise.ingestion.validator import file_hash
                sha256 = file_hash(source)
        doc_id = doc_id or sha256[:16]
        pages: list[PageContent] = []
        warnings: list[str] = []
        try:
            for i, page in enumerate(doc):
                try:
                    pages.append(self._parse_page(page, i + 1, doc_id))
                except Exception as e:  # noqa: BLE001 - a single bad page must not kill the document
                    log.warning("page %d of %s failed: %s", i + 1, filename, e)
                    warnings.append(f"page {i+1}: extraction failed ({type(e).__name__})")
                    pages.append(PageContent(page=i + 1, text=""))
                if progress:
                    progress(i + 1, doc.page_count)
            meta = {k: v for k, v in (doc.metadata or {}).items() if v}
            n_pages = doc.page_count
        finally:
            doc.close()
        link_continuations(pages)
        empty = sum(1 for p in pages if len(p.text.strip()) < self.ocr_min_chars)
        if empty and not self.ocr_enabled:
            warnings.append(f"{empty} page(s) have little or no text layer and OCR is unavailable")
        return ParsedDocument(doc_id=doc_id, filename=filename or "document.pdf", sha256=sha256,
                              n_pages=n_pages, size_bytes=size, pages=pages, metadata=meta, warnings=warnings)

    # ----------------------------------------------------------------- per page
    def _parse_page(self, page: "pymupdf.Page", pno: int, doc_id: str) -> PageContent:
        page_area = max(page.rect.width * page.rect.height, 1.0)
        tables = self._extract_tables(page, pno, doc_id) if self.extract_tables else []
        table_boxes = [t.bbox for t in tables if t.bbox]

        ocr_used = False
        raw_text = page.get_text("text")
        textpage = None
        if self.ocr_enabled and len(raw_text.strip()) < self.ocr_min_chars:
            try:
                textpage = page.get_textpage_ocr(language=self.ocr_language, dpi=200, full=True,
                                                 tessdata=_tessdata_dir())
                ocr_used = True
            except Exception as e:  # noqa: BLE001
                log.info("OCR failed on page %d: %s", pno, e)
        d = page.get_text("dict", textpage=textpage) if textpage else page.get_text("dict")

        blocks = []
        sizes = []
        for b in d.get("blocks", []):
            if b.get("type") != 0:
                continue
            bbox = tuple(round(x, 1) for x in b["bbox"])
            if any(_bbox_overlap_ratio(bbox, tb) > 0.6 for tb in table_boxes):
                continue  # text already captured structurally inside a table
            lines, fsz, bold = [], [], False
            for ln in b.get("lines", []):
                spans = ln.get("spans", [])
                t = "".join(s.get("text", "") for s in spans)
                if t.strip():
                    lines.append(t)
                    fsz += [s.get("size", 0) for s in spans if s.get("text", "").strip()]
                    bold = bold or any((s.get("flags", 0) & 16) for s in spans)
            text = "\n".join(lines).strip()
            if not text:
                continue
            size = statistics.median(fsz) if fsz else 0
            sizes.append(size)
            blocks.append({"text": text, "bbox": bbox, "font_size": round(size, 1), "bold": bold})
        if not tables:
            blocks = column_order(blocks, page.rect.width)
        body = statistics.median(sizes) if sizes else 0
        for blk in blocks:
            short = len(blk["text"]) < 120 and "\n" not in blk["text"].strip()
            blk["is_heading"] = bool(short and body and (blk["font_size"] >= body * 1.15 or
                                                          (blk["bold"] and blk["font_size"] >= body)))
        text = "\n\n".join(b["text"] for b in blocks)

        images = []
        try:
            for k, info in enumerate(page.get_image_info(xrefs=True)):
                bb = info.get("bbox")
                if not bb:
                    continue
                area = max((bb[2] - bb[0]) * (bb[3] - bb[1]), 0) / page_area
                if area < 0.01:
                    continue  # logos, bullets, tiny decorations
                images.append(ImageInfo(image_id=f"{doc_id}_p{pno}_img{k}", page=pno,
                                        bbox=tuple(round(x, 1) for x in bb), width=info.get("width", 0),
                                        height=info.get("height", 0), area_ratio=round(area, 3)))
        except Exception:  # noqa: BLE001
            pass
        try:
            n_draw = len(page.get_cdrawings()) if hasattr(page, "get_cdrawings") else len(page.get_drawings())
        except Exception:  # noqa: BLE001
            n_draw = 0

        img_area = sum(i.area_ratio for i in images)
        has_fig_caption = bool(FIGURE_HINT.search(text))
        reasons = []
        if img_area >= self.visual_min_image_area and (not ocr_used or has_fig_caption):
            reasons.append(f"raster images cover {img_area:.0%} of page")
        labeled=bool(re.search(r"(?im)^\s*(?:fig(?:ure)?\.?|graph|chart|diagram)\s*\d+\s*[:.]",text))
        if labeled and (images or (n_draw>=3 and not tables)):
            reasons.append("numbered caption with image or vector marks")
        if n_draw >= self.visual_min_drawings and (has_fig_caption or n_draw >= self.visual_min_drawings * 4):
            reasons.append(f"{n_draw} vector drawings" + (" + figure caption" if has_fig_caption else ""))
        return PageContent(page=pno, text=text, blocks=blocks, tables=tables, images=images,
                           n_drawings=n_draw, is_visual=bool(reasons), visual_reason="; ".join(reasons),
                           ocr_used=ocr_used)

    def _extract_tables(self, page, pno: int, doc_id: str) -> list[TableData]:
        out: list[TableData] = []
        try:
            found = page.find_tables()
        except Exception:  # noqa: BLE001
            return out
        for k, tab in enumerate(getattr(found, "tables", []) or []):
            try:
                data = tab.extract()
            except Exception:  # noqa: BLE001
                continue
            rows = [[_clean_cell(c) for c in r] for r in data if r and any(_clean_cell(c) for c in r)]
            if len(rows) < 2 or max(len(r) for r in rows) < 2:
                continue
            header: list[str] = []
            try:
                hdr = tab.header
                if hdr and hdr.names and len(hdr.names) == len(rows[0]) and any(hdr.names):
                    header = [_clean_cell(h) for h in hdr.names]
            except Exception:  # noqa: BLE001
                header = []
            if header and rows and not getattr(hdr, "external", False) and rows[0] == header:
                rows = rows[1:]
            if not header:
                header, rows = rows[0], rows[1:]
            bbox = tuple(round(x, 1) for x in tab.bbox)
            # caption: text just above the table
            above = pymupdf.Rect(bbox[0], max(bbox[1] - 60, 0), bbox[2], bbox[1])
            caption = re.sub(r"\s+", " ", page.get_textbox(above) or "").strip()[-200:]
            units = _detect_units(caption, " ".join(header), " ".join(" ".join(r) for r in rows[:3]))
            out.append(TableData(table_id=f"{doc_id}_p{pno}_t{k}", page=pno, header=header, rows=rows,
                                 bbox=bbox, caption=caption, units=units))
        return out


def render_page_png(source: Union[str, Path, bytes], page_number: int, dpi: int = 110,
                    clip: tuple | None = None) -> bytes:
    """Render one page (1-based) to PNG bytes. Used for previews and multimodal analysis."""
    doc = pymupdf.open(source) if isinstance(source, (str, Path)) else pymupdf.open(stream=source, filetype="pdf")
    try:
        page = doc.load_page(page_number - 1)
        pix = page.get_pixmap(dpi=dpi, clip=pymupdf.Rect(clip) if clip else None)
        return pix.tobytes("png")
    finally:
        doc.close()


def iter_page_texts(path: Union[str, Path]) -> Iterable[tuple[int, str]]:
    with pymupdf.open(path) as doc:
        for i, p in enumerate(doc):
            yield i + 1, p.get_text("text")
