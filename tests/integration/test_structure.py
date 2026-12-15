"""Generate fresh document structures independently of the evaluation corpus."""

import random
from types import SimpleNamespace

import pymupdf
import pytest

from docwise.config import reset_settings_cache
from docwise.generation.llm import MockLLM
from docwise.pipeline.engine import DocWiseEngine
from docwise.retrieval.structure import extract, headers, project
from docwise.storage.workspace import Workspace
from docwise.types import Answer, Chunk, PageContent, RetrievedChunk, TableData


@pytest.fixture
def engine(isolated_settings, monkeypatch):
    monkeypatch.setenv("DOCWISE_RETRIEVAL_MODE", "bm25")
    monkeypatch.setenv("DOCWISE_RERANK", "false")
    reset_settings_cache()
    return DocWiseEngine(Workspace(), MockLLM())


@pytest.mark.parametrize("seed", range(5))
def test_fresh_grid(engine, seed):
    rng = random.Random(719 + seed)
    name = "Lab" + str(rng.randrange(99999))
    years = rng.sample(range(1992, 2042), 3)
    labels = rng.sample(["Visits", "Production", "Distance", "Samples", "Exports", "Capacity"], 3)
    rows = [[str(rng.randrange(100, 900)) for _ in years] for _ in labels]
    with pymupdf.open() as pdf:
        p = pdf.new_page()
        p.insert_text((40, 65), name + " activity", fontsize=18)
        p.insert_text((40, 98), "This experimental report contains measurements from field observations.")
        p.insert_text((40, 133), name + " results")
        for i in range(5):
            p.draw_line((40, 140 + 28 * i), (520, 140 + 28 * i))
            p.draw_line((40 + i * 120, 140), (40 + i * 120, 252))
        for i, row in enumerate([["Metric", *map(str, years)]] + [[k, *v] for k, v in zip(labels, rows)]):
            for j, val in enumerate(row):
                p.insert_text((48 + 120 * j, 158 + 28 * i), val)
        engine.ws.add_pdf(pdf.tobytes(), name + ".pdf")
    q = "Give a table showing " + ", ".join(labels[::-1]) + " for " + ", ".join(map(str, years[::-1]))
    a = engine.ask(q)
    assert a.status == "answered" and a.citations[0].page_start == 1
    assert a.tables[0]["rows"] == [[k, *v[::-1]] for k, v in zip(labels[::-1], rows[::-1])]
    assert a.retrieval_debug["verified_cells"] == 9 and not a.warnings and not engine.llm.calls


def test_missing_and_duplicate_coordinates():
    t = TableData("t", 1, ["Material", "2023", "2022", "2022"], [["Wood", "-4", "9", "1"], ["Glass", "", "1", "1"]])
    data, gaps, count = project(t, ["Wood", "Glass", "Plastic"], ["2022", "2023", "2021"])
    assert count == 1 and len(gaps) == 8 and data["rows"][0][2] == "-4"
    assert data["rows"][1][1:] == ["Unavailable"] * 3


def test_spanning_headers_preserve_source():
    t = TableData(
        "t", 1, ["Course", "Initial", "", "Final", ""], [["", "Min", "Max", "Min", "Max"], ["Algebra", "2", "4", "3", "8"]]
    )
    h = headers(t)
    assert h.header[-1] == "Final / Max" and len(h.rows) == 1 and len(t.rows) == 2


def test_nested_heading_stops_at_peer():
    def block(text, size):
        return dict(text=text, is_heading=size > 11, font_size=size)

    doc = SimpleNamespace(
        filename="book.pdf",
        pages=[
            PageContent(1, "", blocks=[block("Method", 16), block("Design", 13), block("Read", 10)]),
            PageContent(2, "", blocks=[block("Analyse", 10), block("Results", 16), block("Other", 10)]),
        ],
    )
    a = extract(SimpleNamespace(docs={"d": doc}), {"d"}, "Extract the complete section Method")
    assert "Design" in a.answer and "Analyse" in a.answer and "Other" not in a.answer
    assert [c.page_start for c in a.citations] == [1, 2]


def test_actual_statement_beats_reference():
    t = TableData(
        "t",
        2,
        ["Description", "Current", "Prior"],
        [[f"Line {i}", "2", "1"] for i in range(61)],
        caption="Consolidated Statements of Operations",
    )
    doc = SimpleNamespace(
        filename="test.pdf", pages=[PageContent(1, "See income statement on next page."), PageContent(2, "", tables=[t])]
    )
    a = extract(SimpleNamespace(docs={"d": doc}), {"d"}, "Extract the complete income statement")
    assert len(a.tables[0]["rows"]) == 61 and a.citations[0].page_start == 2


def test_continued_tables_are_cited_separately():
    pages = [
        PageContent(i, "", tables=[TableData(str(i), i, ["Plant", "Height"], [[label, "42"]], caption=cap)])
        for i, label, cap in [(1, "Grass", "Vegetation"), (2, "Reed", "Vegetation continued")]
    ]
    doc = SimpleNamespace(filename="study.pdf", pages=pages)
    a = extract(SimpleNamespace(docs={"d": doc}), {"d"}, "Extract the table of Vegetation")
    assert len(a.tables) == 2 and len(a.citations) == 2


@pytest.mark.parametrize(
    "text,expected", [("Work commenced [S1].", "answered"), ("Monkeys climbed [S1].", "insufficient_evidence")]
)
def test_paraphrase_and_unsupported(engine, text, expected):
    engine.llm.is_live = True
    ev = RetrievedChunk(Chunk("c", "d", "manual.pdf", "Work started.", 1, 1), 1, 1)
    a = engine._finish(Answer("When?", "", "answered"), text, [ev])
    assert a.status == expected
    if expected == "answered":
        assert not a.warnings


def test_lookup_does_not_request_calculation(engine):
    engine.llm.is_live = True
    assert engine._calculation("What is the total distance?", []) == (None, [])
    assert not engine.llm.calls


@pytest.mark.parametrize("cells,valid", [("5 | 9", True), ("9 | 5", False), ("5 | 2", False)])
def test_cell_guard(cells, valid):
    from docwise.retrieval.structure import validate_markdown

    t = TableData("grid", 1, ["Substance", "Start", "End"], [["Iron", "5", "9"], ["Tin", "3", "2"]])
    docs = {"d": SimpleNamespace(pages=[PageContent(1, "", tables=[t])])}
    e = RetrievedChunk(Chunk("r", "d", "sample.pdf", t.to_markdown(), 1, 1, "table", table_id="grid"), 1, 1)
    text = f"| Substance | Start | End |\n| --- | --- | --- |\n| Iron | {cells} [S1] |"
    assert validate_markdown(text, [e], docs) is valid


def test_no_mixed_documents():
    result = extract(None, {"one", "two"}, "Extract the complete statement of cash flows")
    assert result.retrieval_debug["decision"] == "ambiguous_selection"


def test_no_unreadable_chart_generation(engine, monkeypatch):
    engine.llm.is_live = True
    ev = RetrievedChunk(Chunk("e", "d", "study.pdf", "A plot about leaf area", 1, 1, "visual"), 1, 1)
    monkeypatch.setattr(engine, "retrieve", lambda *args, **kwargs: ([ev], {}))
    monkeypatch.setattr(engine, "sufficient", lambda *args: (True, 1))
    a = engine.analyse_graph("What is the exact value on the leaf area chart?")
    assert a.retrieval_debug["decision"] == "extraction_failure" and not engine.llm.calls


def test_independent_searches(engine, monkeypatch):
    e = RetrievedChunk(Chunk("e", "d", "school.pdf", "Term starts in May and lessons are held on Monday.", 1, 1), 1, 1)
    queries = []

    def retrieve(q, *args, **kwargs):
        queries.append(q)
        return [e], {"candidates": [e.debug()]}

    monkeypatch.setattr(engine, "retrieve", retrieve)
    monkeypatch.setattr(engine, "sufficient", lambda *args: (True, 1))
    a = engine.ask("When does term start? When are lessons held?")
    assert len(a.retrieval_debug["subqueries"]) == 2 and len(set(queries)) == 3
