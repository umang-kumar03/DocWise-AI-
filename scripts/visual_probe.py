"""Generated chart-vs-control page labels. Run separately against each parser."""

import json
import sys
from pathlib import Path

import pymupdf as fitz

from docwise.ingestion.pdf_parser import PDFParser


def sample():
    doc = fitz.open()
    truth = []
    for i in range(24):
        page = doc.new_page()
        chart = i % 2 == 0
        raster = i % 4 >= 2
        truth.append((i + 1, chart, raster))
        page.insert_text(
            (42, 45), f"Field survey sample number {i + 1}. Monitoring data are preliminary and subject to review."
        )
        if chart:
            page.insert_text((45, 75), f"Chart {i + 1}: Monthly readings")
        with fitz.open() as art:
            canvas = art.new_page(width=360, height=210) if raster else page
            for j in range(5 + i % 6):
                if chart:
                    y = 190 - (j * 13 + i) % 130
                    box = (15 + j * 31, y, 35 + j * 31, 195)
                    canvas.draw_rect(box if raster else fitz.Rect(box) + (30, 100, 30, 100), fill=(0, 0.4, 0.5))
                else:
                    y = 100 + 8 * j
                    canvas.draw_line((25, y), (260, y))
            if raster:
                page.insert_image(fitz.Rect(40, 100, 400, 310), stream=canvas.get_pixmap().tobytes())
    return doc.tobytes(), truth


if __name__ == "__main__":
    pdf, truth = sample()
    parsed = PDFParser(ocr_enabled=False).parse(pdf, filename="survey.pdf")
    rows = [dict(page=n, chart=gold, raster=r, detected=p.is_visual) for (n, gold, r), p in zip(truth, parsed.pages)]
    assert len(rows) == len(truth)
    with Path(sys.argv[1]).open("x") as f:
        json.dump(rows, f, indent=2)
    print(sum(row["chart"] and row["detected"] for row in rows), sum(not row["chart"] and row["detected"] for row in rows))
