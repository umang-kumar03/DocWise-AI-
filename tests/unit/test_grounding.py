"""Regression checks for the shared API and Streamlit question engine."""
import pymupdf
import pytest

from docwise.citations.verify import verify_citations
from docwise.config import reset_settings_cache
from docwise.generation.llm import LLMError, MockLLM
from docwise.pipeline.engine import Conversation, DocWiseEngine
from docwise.reasoning.claims import amounts, operand_supported
from docwise.retrieval.statements import intent
from docwise.storage.workspace import Workspace
from docwise.types import Answer, Chunk, RetrievedChunk


def evidence(text):
    return [RetrievedChunk(Chunk("c", "d", "sample.pdf", text, 1, 1), 1, 1)]


@pytest.mark.parametrize("a,b", [
    ("$391,035 million", "USD 391.035 billion"),
    ("₹1,00,000", "INR 1 lakh"),
    ("20 lakhs", "0.2 crore"),
    ("1 crore", "10 million"),
    ("£1,200", "GBP 1.2 thousand"),
    ("12.50 percent", "12.5%"),
    ("($1,200)", "-$1200"),
])
def test_equivalent(a, b):
    assert next(amounts(a)).supports(next(amounts(b)))


@pytest.mark.parametrize("answer", [
    "$42 billion", "€42 million", "$41 million", "42%", "$42", "-42 million",
])
def test_wrong_column_scale_sign_or_currency(answer):
    ev = evidence("Units: in millions\nTotal net sales | 2024: $42 | 2023: $41")
    rep = verify_citations(f"Revenue in 2024 was {answer} [S1].", ev)
    assert rep.sentence_support[0]["missing_numbers"]


def test_contextual_support_after_punctuation():
    ev = evidence("Units: in millions\nTotal net sales | 2024: $42 | 2023: $41")
    rep = verify_citations("Revenue in 2024 was **$0.042 billion**. [S1]", ev)
    assert not rep.uncited_sentences and not rep.sentence_support[0]["missing_numbers"]
    assert operand_supported(42, "million", ev[0].chunk.text, "Revenue 2024")
    assert not operand_supported(41, "million", ev[0].chunk.text, "Revenue 2024")


def test_independent_and_followup(isolated_settings, monkeypatch):
    llm = MockLLM()
    engine = DocWiseEngine(Workspace(), llm)
    history = Conversation()
    history.add("user", "Revenue in 2035?")
    history.add("assistant", "insufficient evidence")
    monkeypatch.setattr(engine, "retrieve", lambda *a, **kw: (evidence("The scholarship covers tuition fees."), {}))
    engine.ask("What does the scholarship cover?", conversation=history)
    assert "2035" not in llm.calls[-1]["prompt"]
    assert "scholarship" in engine._rewrite("What about it?", history)


def test_retry_and_failure_types(isolated_settings, monkeypatch):
    engine = DocWiseEngine(Workspace(), MockLLM())
    calls = []

    def retrieve(query, *args, **kw):
        calls.append(query)
        return ([], {})

    monkeypatch.setattr(engine, "retrieve", retrieve)
    a = engine.ask("What is tuition?")
    assert len(calls) == 2 and calls[0] != calls[1]
    assert a.retrieval_debug["decision"] == "retrieval_failure"
    monkeypatch.setattr(engine, "retrieve", lambda *a, **kw: (evidence("Tuition costs 12 dollars."), {}))
    def fail(*args, **kwargs):
        raise LLMError("private error")
    monkeypatch.setattr(engine.llm, "generate", fail)
    a = engine.ask("What is tuition?")
    assert a.retrieval_debug["decision"] == "api_failure" and "private" not in a.answer


def test_image_and_calculation_do_not_waive_checks(isolated_settings, scripted_llm):
    engine = DocWiseEngine(Workspace(), scripted_llm)
    a = Answer("Growth?", "", "answered", retrieval_debug={"page_images_sent": ["d:1"]})
    a.calculation = dict(used=True, verified_operands=True, operands=[{"source_id": "S1"}],
                         result=25, result_unit="%")
    engine._finish(a, "Growth 25% and tax 99% [S1].", evidence("Sales rose from 4 to 5."))
    assert a.retrieval_debug["decision"] == "citation_verification_failure"
    assert a.retrieval_debug["citation_check"]["sentence_support"][0]["missing_numbers"] == ["99%"]


@pytest.mark.parametrize("q", ["Deferred revenue in 2024", "Services revenue in 2024",
                               "Quarterly revenue in 2024", "Projected sales in 2030"])
def test_no_unqualified_total(q):
    assert not intent(q)


def test_statement_geometry_after_refusal(isolated_settings, monkeypatch):
    monkeypatch.setenv("DOCWISE_RETRIEVAL_MODE", "bm25")
    reset_settings_cache()
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for y, row in [(60, ["Example Inc."]), (80, ["Consolidated Statements of Operations"]),
                       (100, ["(in millions)"]), (125, ["", "2021", "2020"]),
                       (150, ["Total net sales", "$30", "$25"]), (175, ["Net income", "$8", "$6"])]:
            for x, word in zip([40, 300, 410], row):
                page.insert_text((x, y), word)
        data = pdf.tobytes()
    ws = Workspace()
    ws.add_pdf(data, "example.pdf")
    engine = DocWiseEngine(ws, MockLLM(), use_reranker=False)
    conv = Conversation()
    no = engine.ask("What was Example's actual revenue in 2035?", conversation=conv)
    assert no.status == "insufficient_evidence"
    assert no.retrieval_debug["decision"] == "insufficient_document_evidence"
    for q, expected in [("What was Example's total revenue in 2021?", "$30 million"),
                        ("Express Example's 2021 revenue in billions of dollars.", "$0.03 billion"),
                        ("What was Example's net income in 2020?", "$6 million"),
                        ("Calculate revenue growth from 2020 to 2021.", "20.00%")]:
        a = engine.ask(q, conversation=conv)
        assert expected in a.answer and a.citations[0].page_start == 1
        assert a.retrieval_debug["generation"] == "deterministic"
        assert not a.warnings and not a.retrieval_debug["citation_check"]["sentence_support"][0]["missing_numbers"]
    assert not engine.llm.calls
