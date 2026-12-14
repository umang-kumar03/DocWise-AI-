"""Integration: upload -> index -> retrieve -> answer, with real MiniLM + cross-encoder and a mocked LLM."""
import pytest

from docwise.pipeline.engine import DocWiseEngine
from docwise.storage.workspace import Workspace

pytestmark = pytest.mark.models


@pytest.fixture()
def ws(isolated_settings, pdfs):
    w = Workspace("integration01")
    for k in ("annual_report", "research_paper", "education"):
        w.add_pdf(pdfs[k].read_bytes(), pdfs[k].name)
    return w


def test_upload_to_index(ws):
    st = ws.stats()
    assert st["documents"] == 3 and st["chunks"] > 5 and st["tables"] == 1 and st["visual_pages"] >= 1
    rec = next(r for r in ws.records.values() if "annual" in r.filename)
    assert rec.status == "indexed" and rec.timings["total_s"] > 0


def test_index_to_retrieval_with_citation_metadata(ws, scripted_llm):
    eng = DocWiseEngine(ws, llm=scripted_llm)
    ev, dbg = eng.retrieve("What was the revenue in 2025?")
    assert ev and ev[0].chunk.filename == "synthetic_annual_report.pdf"
    assert ev[0].rerank_score is not None and dbg["rerank"] is True
    assert any(e.chunk.content_type == "table" for e in ev)


def test_retrieval_to_answer_generation(ws, scripted_llm):
    a = DocWiseEngine(ws, llm=scripted_llm).ask("What is the scholarship eligibility?")
    assert a.status == "answered" and a.citations
    assert a.citations[0].filename == "synthetic_education_notes.pdf"
    assert "85 percent" in a.answer


def test_duplicate_upload_detected(ws, pdfs):
    before = len(ws.records)
    rec = ws.add_pdf(pdfs["annual_report"].read_bytes(), "copy.pdf")
    assert len(ws.records) == before and "duplicate" in rec.message


def test_workspace_persistence_reload(ws):
    again = Workspace("integration01")
    assert again.indexed_doc_ids() == ws.indexed_doc_ids()
    assert len(again.corpus.chunks) == len(ws.corpus.chunks)


def test_graph_analysis_sends_page_image(ws, scripted_llm):
    a = DocWiseEngine(ws, llm=scripted_llm).analyse_graph("What does the revenue trend bar chart show?")
    assert a.status == "answered"
    assert a.retrieval_debug["page_images_sent"], "chart page image should be attached for the multimodal model"
    assert scripted_llm.calls[-1]["n_images"] >= 1


def test_multi_document_comparison(isolated_settings, pdfs, scripted_llm):
    w = Workspace("integration02")
    for k in ("policy_a", "policy_b"):
        w.add_pdf(pdfs[k].read_bytes(), pdfs[k].name)
    a = DocWiseEngine(w, llm=scripted_llm).compare("exclusions of the policy")
    assert a.status == "answered"
    files = {c.filename for c in a.citations}
    assert files == {"synthetic_policy_a.pdf", "synthetic_policy_b.pdf"}, "each document needs its own citation"
