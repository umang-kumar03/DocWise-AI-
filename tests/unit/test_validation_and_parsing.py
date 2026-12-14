import pytest

from docwise.ingestion.pdf_parser import PDFParser, render_page_png
from docwise.ingestion.validator import PDFValidationError, file_hash, validate_pdf
from docwise.preprocessing.cleaner import clean_document, detect_repeated_lines, normalize_text


def test_valid_pdf_passes(pdfs):
    data = pdfs["annual_report"].read_bytes()
    v = validate_pdf(data, "report.pdf")
    assert v.n_pages == 3 and v.sha256 == file_hash(data) and v.doc_id == v.sha256[:16]


@pytest.mark.parametrize("key,code", [("encrypted", "encrypted"), ("corrupted", "corrupted"), ("not_pdf", "not_a_pdf")])
def test_invalid_pdfs_rejected(pdfs, key, code):
    with pytest.raises(PDFValidationError) as e:
        validate_pdf(pdfs[key].read_bytes(), pdfs[key].name)
    assert e.value.code == code


def test_extension_size_and_empty_checks(pdfs):
    data = pdfs["education"].read_bytes()
    with pytest.raises(PDFValidationError, match="only .pdf"):
        validate_pdf(data, "notes.docx")
    with pytest.raises(PDFValidationError) as e:
        validate_pdf(data, "a.pdf", max_mb=0.000001)
    assert e.value.code == "too_large"
    with pytest.raises(PDFValidationError) as e:
        validate_pdf(b"", "a.pdf")
    assert e.value.code == "empty_file"
    with pytest.raises(PDFValidationError) as e:
        validate_pdf(data, "a.pdf", max_pages=0)
    assert e.value.code == "too_many_pages"


def test_text_extraction_and_page_metadata(pdfs):
    doc = PDFParser(ocr_enabled=False).parse(pdfs["annual_report"])
    assert doc.n_pages == 3 and [p.page for p in doc.pages] == [1, 2, 3]
    assert "Acme Analytics" in doc.pages[0].text
    assert all(b["bbox"] for b in doc.pages[0].blocks)


def test_table_detection_preserves_rows_and_units(pdfs):
    doc = PDFParser(ocr_enabled=False).parse(pdfs["annual_report"])
    tables = doc.pages[1].tables
    assert len(tables) == 1
    t = tables[0]
    assert t.header == ["Year", "Revenue", "Net profit", "Employees"]
    assert t.rows[-1] == ["2025", "240", "48", "650"]
    assert "crore" in t.units.lower()
    assert t.table_id.endswith("_p2_t0") and t.bbox is not None
    md = t.to_markdown()
    assert md.splitlines()[0].startswith("| Year | Revenue")
    df = t.to_dataframe()
    assert list(df["Revenue"]) == ["100", "150", "232", "240"]
    # table text is not duplicated in the prose blocks
    assert "| 650" not in doc.pages[1].text


def test_chart_page_flagged_visual_and_rendered(pdfs):
    doc = PDFParser(ocr_enabled=False).parse(pdfs["annual_report"])
    assert doc.pages[2].is_visual and "vector drawings" in doc.pages[2].visual_reason
    assert not doc.pages[0].is_visual
    png = render_page_png(pdfs["annual_report"], 3, dpi=50)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_cleaning_removes_headers_footers_and_hyphens(pdfs):
    doc = PDFParser(ocr_enabled=False).parse(pdfs["annual_report"])
    assert "SYNTHETIC TEST DOCUMENT" in doc.pages[0].text
    clean_document(doc)
    assert all("SYNTHETIC TEST DOCUMENT" not in p.text for p in doc.pages)
    assert all(not p.text.strip().endswith("Page 1") for p in doc.pages)
    assert normalize_text("multi-\nmodal  ﬁle") == "multimodal file"
    keys = detect_repeated_lines(["Header\nA\nPage 1", "Header\nB\nPage 2", "Header\nC\nPage 3"])
    assert "header" in keys and "page #" in keys
