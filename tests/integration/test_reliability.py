"""Exercise public engine paths with synthetic, previously unseen fixtures."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from docwise.config import reset_settings_cache
from docwise.generation.llm import MockLLM
from docwise.generation.prompts import INSUFFICIENT
from docwise.ingestion.pdf_parser import column_order, link_continuations
from docwise.pipeline.engine import Conversation, DocWiseEngine
from docwise.pipeline.service import DocWiseService
from docwise.preprocessing.cleaner import clean_document
from docwise.storage.workspace import Workspace
from docwise.types import Answer, Chunk, PageContent, RetrievedChunk, TableData


@pytest.fixture
def service(isolated_settings, monkeypatch):
    monkeypatch.setenv("DOCWISE_RETRIEVAL_MODE", "bm25")
    monkeypatch.setenv("DOCWISE_RERANK", "false")
    reset_settings_cache()
    return DocWiseService(Workspace(), MockLLM())


def ev(name, text):
    return RetrievedChunk(Chunk(name, "d", "report.pdf", text, 1, 1), 1, 1)


def test_column_order_preserves_spanning_header():
    blocks = [dict(text="Title", bbox=(5, 0, 300, 10))]
    for y in [20, 50]:
        for x in [10, 180]:
            blocks.append(dict(text="A paragraph with several words", bbox=(x, y, x + 100, y + 18)))
    assert [b["bbox"][0] for b in column_order(blocks, 320)] == [5, 10, 10, 180, 180]


def test_running_numbers_are_not_page_furniture():
    pages = [PageContent(i, f"Cash {i}", blocks=[{"text": f"Cash {i}"}]) for i in range(1, 5)]
    clean_document(SimpleNamespace(pages=pages, metadata={}))
    assert [p.text for p in pages] == [f"Cash {i}" for i in range(1, 5)]


def test_link_only_explicit_continuations():
    a = TableData("a", 1, ["State", "2020"], [], caption="Expenses", units="millions")
    b = TableData("b", 2, a.header, [], caption="continued")
    c = TableData("c", 3, a.header, [], caption="New table")
    link_continuations([PageContent(t.page, "", tables=[t]) for t in (a, b, c)])
    assert b.units == "millions" and "Expenses" in b.caption and not c.units


def test_image_selection_uses_actual_page(service, monkeypatch):
    ws = service.ws
    ws.docs["d"] = SimpleNamespace(pages=[PageContent(1, "intro"), PageContent(2, "plot", is_visual=True)])
    monkeypatch.setattr("docwise.pipeline.engine.render_page_png", lambda path, n, dpi: bytes([n]))
    item = ev("a", "Two page passage")
    item.chunk.page_end = 2
    assert service.engine._page_images([item, item]) == ([b"\x02"], ["d:2"])


def test_partial_claim_and_wrong_year(service, scripted_llm):
    e = DocWiseEngine(service.ws, scripted_llm)
    evidence = [ev("a", "Staff in 2020 numbered 45. Staff in 2021 numbered 60.")]
    a = e._finish(
        Answer("Staff?", "", "answered"), "Staff in 2020 numbered 45 [S1]. Staff in 2021 numbered 45 [S1].", evidence
    )
    assert a.status == "answered" and a.retrieval_debug["partial"]
    assert "2020" in a.answer and "2021" not in a.answer and a.warnings


def test_recovery_once_and_only_new_evidence(service, monkeypatch):
    class Local(MockLLM):
        is_live = True

    llm = Local([INSUFFICIENT, "The deadline is June [S2]."])
    engine = DocWiseEngine(service.ws, llm)
    calls = []

    def retrieve(query, *a, **kw):
        calls.append(query)
        return ([ev("a", "The policy lists deadlines.")] if len(calls) == 1 else [ev("b", "The deadline is June.")]), {}

    monkeypatch.setattr(engine, "retrieve", retrieve)
    a = engine.ask("What is the deadline?")
    assert "June" in a.answer and len(calls) == len(llm.calls) == 2
    assert a.citations[0].chunk_id == "b"


def test_switch_and_reset(service, pdfs):
    ids = [service.upload(pdfs[k].read_bytes(), pdfs[k].name)["doc_id"] for k in ["education", "policy_a"]]
    service.ask("What is the scholarship eligibility?", [ids[0]])
    assert service.conversation("default").turns
    a = service.ask("What about it?", [ids[1]])
    assert a["retrieval_debug"]["decision"] == "ambiguous_question"
    assert not service.conversation("default").turns
    service.reset_conversation("default")
    assert not service.conversation("default").turns


def test_empty_selection_never_broadens(service, pdfs):
    service.upload(pdfs["annual_report"].read_bytes(), "report.pdf")
    assert not service.chat("Show tables", [], action="tables")["tables"]
    assert not service.ask("How many employees?", [])["evidence"]


def test_app_table_and_new_chat(service, pdfs):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "app.py"), default_timeout=45).run()
    at.session_state["client"].upload(pdfs["annual_report"].read_bytes(), "sample.pdf")
    at.run()
    at.button(key="act_Extract Table").click().run()
    assert not at.exception and at.session_state["messages"][-1]["data"]["tables"]
    next(b for b in at.button if "New conversation" in b.label).click().run()
    assert not at.exception and not at.session_state["messages"]


def test_scan_when_supported():
    import pymupdf
    from docwise.ingestion.pdf_parser import PDFParser, tesseract_available, _tessdata_dir

    if not tesseract_available() or not _tessdata_dir() or not (Path(_tessdata_dir()) / "eng.traineddata").exists():
        pytest.skip("English OCR data unavailable")
    with pymupdf.open() as source, pymupdf.open() as scan:
        p = source.new_page(width=420, height=168)
        p.insert_text((28, 76), "Visitor permit expires in June", fontsize=22)
        png = p.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
        page = scan.new_page(width=420, height=168)
        page.insert_image(page.rect, stream=png)
        doc = PDFParser(ocr_enabled=True).parse(scan.tobytes())
        assert doc.pages[0].ocr_used and "permit" in doc.pages[0].text.lower()


def test_year_follow_up_does_not_reuse_failed_question(service):
    conv = Conversation()
    conv.add("user", "What was net profit in 2020?")
    conv.add("assistant", "See page 4.")
    assert service.engine._rewrite("What about 2021?", conv) == "What was net profit in 2021?"


def test_section_summary_retains_evidence(service, pdfs):
    service.upload(pdfs["education"].read_bytes(), "lesson.pdf")
    summary = service.summarize(kind="section", section="scholarship eligibility")
    assert summary["status"] == "answered" and summary["citations"]
    assert all(c["filename"] == "lesson.pdf" for c in summary["citations"])


def test_scoped_table_label_and_category(service):
    from docwise.retrieval.statements import explicit_rows

    page = PageContent(
        1,
        "",
        tables=[
            TableData("t", 1, ["Equipment", "2021", "2020"], [["Meters", "25", "22"], ["Sensors", "138", "127"]]),
            TableData("m", 1, ["Equipment", "2021", "2021"], [["Meters", "77", "100"]]),
        ],
    )
    rows = list(explicit_rows(SimpleNamespace(pages=[page])))
    assert len(rows) == 2 and rows[1][4] == "sensors" and rows[1][-1]["2020"] == 127


def test_intro_alone_is_not_an_answer(service):
    service.engine.llm.is_live = True
    a = Answer(question="Which datasets?", answer="", status="answered")
    service.engine._finish(
        a,
        "Training used the following datasets [S1]:\n- Invented 998 [S2].",
        [ev("a", "Training used the following datasets")],
    )
    assert a.status == "insufficient_evidence" and not a.citations


def test_quote_ligature_keeps_offsets():
    from docwise.retrieval.context import quoted_span

    text = "Ofﬁce notice. The ﬁnal decision was published yesterday."
    doc = SimpleNamespace(filename="a.pdf", pages=[PageContent(1, text)])
    (hit,) = quoted_span('Find "the final decision was published"', {"d": doc}, {"d"})
    assert hit.chunk.metadata["offset"] == text.index("The")
    assert hit.chunk.metadata["match"] == "The ﬁnal decision was published"


def test_one_sided_comparison(service, pdfs):
    for k in ["policy_a", "policy_b"]:
        service.upload(pdfs[k].read_bytes(), pdfs[k].name)
    service.engine.llm.scripted = ["The policies have exclusions [S1]."]
    a = service.engine.compare("Compare the exclusions of the two insurance policies")
    assert a.status == "insufficient_evidence"
    assert a.retrieval_debug["decision"] == "incomplete_comparison"


def test_excerpts_require_two_distinct_docs():
    from docwise.retrieval.context import comparison_excerpts

    items = [
        ev("a", "Training encoders uses examples from dictionaries."),
        ev("b", "Training encoders requires data from documents."),
    ]
    q = "Compare training encoders"
    assert len(comparison_excerpts(q, items)) == 1
    items[1].chunk.doc_id = "b"
    assert len(comparison_excerpts(q, items)) == 2
    assert not comparison_excerpts("Compare year end profits", items)
