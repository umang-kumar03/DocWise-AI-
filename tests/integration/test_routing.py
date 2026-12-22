"""Regression cases for cross-workflow routing, image provenance and mixed sources."""

from types import SimpleNamespace

import pymupdf
import pytest

from docwise.citations.summary import supported_summary
from docwise.config import reset_settings_cache
from docwise.generation.llm import MockLLM
from docwise.pipeline.routing import localize, plan, split_tasks
from docwise.pipeline.service import DocWiseService
from docwise.retrieval.structure import extract, growth_column
from docwise.storage.workspace import Workspace
from docwise.types import Chunk, PageContent, RetrievedChunk, TableData


@pytest.mark.parametrize(
    "q,task",
    [
        ("Create a table of graphs and page numbers", "inventory"),
        ("Identify all charts", "inventory"),
        ("Compare the series on graph 3", "graph"),
        ("Give me the key findings", "summarize"),
        ("इस दस्तावेज़ का सारांश दीजिए", "summarize"),
        ("Is report ko short mein samjhao", "summarize"),
        ("What are the chart values?", "graph"),
        ("Extract the section on illustrations", "qa"),
        ("How many pages are in the uploaded files?", "metadata"),
        ("Compare the exclusions across files", "compare"),
        ("Tabulate annual exports by region", "qa"),
        ("How did the trial end?", "qa"),
    ],
)
def test_flow(q, task):
    assert plan(q, 2).task == task


def test_compound():
    assert [x.task for x in split_tasks("Summarize the document and list all charts", 1)] == ["summarize", "inventory"]


@pytest.fixture
def svc(isolated_settings, monkeypatch):
    monkeypatch.setenv("DOCWISE_RETRIEVAL_MODE", "bm25")
    monkeypatch.setenv("DOCWISE_RERANK", "false")
    reset_settings_cache()
    s = DocWiseService(Workspace(), MockLLM())
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text(
            (52, 55), "Laboratory calibration was conducted weekly for six months in the coastal research station."
        )
        for i in [1, 2]:
            page = pdf.new_page()
            page.insert_text((45, 70), f"Figure {i}. Coastal monitoring at station {i}.")
            for j in range(7):
                page.draw_rect((50 + j * 35, 140 + j * 4, 74 + j * 35, 250), fill=(0.1, 0.4, 0.7))
        s.upload(pdf.tobytes(), "coastal.pdf")
    return s


def test_catalog_has_page_citations_and_no_calls(svc):
    a = svc.chat("List graphs in a table")
    assert [c["page_start"] for c in a["citations"]] == [2, 3]
    assert a["tables"][0]["rows"][0][1] == "2" and not svc.llm.calls


def test_multitask_reference_offsets(svc):
    a = svc.chat("Summarize this PDF and identify all figures")
    assert a["task"] == "compound"
    assert "[S2]" in a["tables"][0]["rows"][0]
    assert len(a["citations"]) == 3


def test_specific_page_renders(svc):
    svc.llm.is_live = True
    svc.llm.scripted = ["Coastal monitoring at station 2 [S1]."]
    a = svc.chat("Explain Figure 2")
    assert a["status"] == "answered" and a["citations"][0]["page_start"] == 3
    assert svc.llm.calls[-1]["n_images"] == 1 and a["retrieval_debug"]["page_images_sent"][0].endswith(":3")


def test_missing_figure_is_not_replaced(svc):
    a = svc.chat("Explain chart 91")
    assert a["status"] == "insufficient_evidence" and not svc.llm.calls


def test_language_uses_whole_doc(svc, monkeypatch):
    monkeypatch.setattr(svc.engine, "retrieve", lambda *a, **kw: pytest.fail("passage lookup"))
    a = svc.chat("Is file ka saar batao")
    assert a["task"] == "summarize" and a["retrieval_debug"]["language"] == "Hinglish"
    assert a["citations"] and a["warnings"]


def test_translation_guard():
    llm = MockLLM(["यह 77 है [S1]."])
    llm.is_live = True
    a = dict(status="answered", answer="Value 55 [S1].", warnings=[], usage={}, retrieval_debug={})
    localize(a, "Hindi", llm)
    assert "55" in a["answer"] and a["warnings"]


def test_summary_numbers_and_pages():
    e = RetrievedChunk(
        Chunk("one", "d", "a.pdf", "The research team enrolled 34 participants in the experiment.", 4, 4), 1, 1
    )
    s, refs, dropped = supported_summary(
        "The team enrolled 34 participants [p.4].\nThe team enrolled 98 participants [p.4].\nOther study [p.8].", [e]
    )
    assert dropped == 2 and len(refs) == 1 and "98" not in s


def test_mixed_grids_and_growth():
    pages = [
        PageContent(i, "", tables=[TableData(str(i), i, ["Item", "2021", "2020"], [[label, "125", "100"]], units="kg")])
        for i, label in enumerate(["Ore", "Clay"], 1)
    ]
    ws = SimpleNamespace(docs={"d": SimpleNamespace(filename="mines.pdf", pages=pages)})
    a = extract(ws, {"d"}, "Show a table of Ore and Clay for 2021 and 2020 with growth")
    assert len(a.citations) == 2 and a.tables[0]["rows"][1][-2:] == ["25.00%", "[S2]"]


def test_zero_denominator():
    data = {"header": ["Subject", "2020", "2021"], "rows": [["Visitors", "0", "15"]]}
    assert growth_column(data) and data["rows"][0][-1] == "Unavailable"


def test_category_context():
    t = TableData("a", 1, ["Product group", "2020", "2021"], [["Sensors", "4", "6"]], caption="Net sales by product")
    ws = SimpleNamespace(docs={"d": SimpleNamespace(filename="group.pdf", pages=[PageContent(1, "", tables=[t])])})
    a = extract(ws, {"d"}, "Create a table of revenue by product category for 2021 and 2020")
    assert a.tables[0]["rows"] == [["Sensors", "6", "4"]]


def test_locate_by_caption(svc):
    a = svc.chat("Locate the diagram about coastal monitoring")
    assert a["task"] == "caption_search" and len(a["citations"]) == 2 and not svc.llm.calls
    b = svc.chat("Find the graph about chemical spectra")
    assert b["status"] == "insufficient_evidence"


def test_generated_table_requires_binding():
    from docwise.retrieval.structure import validate_markdown

    e = RetrievedChunk(Chunk("one", "d", "metrics.pdf", "Turbine speed was 480 rpm. Fan speed was 365 rpm.", 1, 1), 1, 1)
    md = "| Equipment | Speed |\n|---|---|\n| Turbine | 480 rpm [S1] |"
    assert validate_markdown(md, [e], {}) is True
    assert validate_markdown(md.replace("480", "365"), [e], {}) is False


def test_two_figures_need_two_images(svc):
    svc.llm.is_live = True
    svc.llm.scripted = ["Coastal monitoring at station 1 [S1]. Coastal monitoring at station 2 [S2]."]
    a = svc.chat("Compare figures 1 and 2")
    assert svc.llm.calls[-1]["n_images"] == 2 and len(a["citations"]) == 2
    b = svc.chat("Compare figures 1 and 8", conv_id="second")
    assert b["status"] == "insufficient_evidence" and len(svc.llm.calls) == 1


def test_coordinates_compete_with_plausible_statement_references(monkeypatch):
    import docwise.retrieval.structure as structure

    caption = "Statements of Operations"
    pages = []
    for p in (1, 2):
        reference = TableData(
            str(p), p, ["Metric", "2026", "2025"], [["Other", "9", "2"]], caption="Note discussing " + caption
        )
        pages.append(PageContent(p, "Reference", tables=[reference]))
    pages.append(PageContent(3, caption + "\nSales and costs"))
    table = TableData("d:annual:3", 3, ["Metric", "2026", "2025"], [["Sales", "90", "20"]], caption=caption, units="EUR")
    ws = SimpleNamespace(docs={"d": SimpleNamespace(filename="audit.pdf", pages=pages)}, pdf_path=lambda d: None)
    monkeypatch.setattr(structure, "annual", lambda ws, d: [table])
    a = extract(ws, {"d"}, "Extract the entire income statement")
    assert a.citations[0].page_start == 3 and a.retrieval_debug["partial"]


def test_different_equal_statements_need_scope():
    caption = "Statement of Financial Position"
    pages = [
        PageContent(i, caption, tables=[TableData(str(i), i, ["Item", "Prior"], [["Cash", str(i)]], caption=caption)])
        for i in (1, 2)
    ]
    ws = SimpleNamespace(docs={"d": SimpleNamespace(filename="ambiguous.pdf", pages=pages)})
    a = extract(ws, {"d"}, "Show the complete statement of financial position")
    assert a.retrieval_debug["decision"] == "ambiguous_table" and not a.citations


def test_late_figure_keeps_legend_numbers_without_accepting_invented_labels():
    from types import SimpleNamespace

    from docwise.citations.verify import verify_citations
    from docwise.multimodal.inventory import visual_candidates

    page = SimpleNamespace(
        page=1, is_visual=True, visual_description="",
        text="Introduction " * 220 + "\n12-layer and 37-layer networks\nFigure 8. Training error\n"
        + "Discussion " * 200,
    )
    ws = SimpleNamespace(docs={"d": SimpleNamespace(filename="paper.pdf", pages=[page])})
    evidence, _ = visual_candidates(ws, ["d"], "Explain Figure 8")
    for layers, missing in [(12, False), (37, False), (93, True)]:
        answer = f"Training error for the {layers}-layer network is shown [S1]."
        assert bool(verify_citations(answer, evidence).sentence_support[0]["missing_numbers"]) == missing
