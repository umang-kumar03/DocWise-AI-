"""LIVE Gemini tests – run only when GEMINI_API_KEY is set (marker: live). Never mocked."""
import os

import pytest

pytestmark = [pytest.mark.live, pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"),
                                                   reason="GEMINI_API_KEY not set – live Gemini not tested")]


def test_gemini_text_and_image(pdfs):
    from docwise.generation.llm import GeminiProvider
    from docwise.ingestion.pdf_parser import render_page_png

    llm = GeminiProvider()
    r = llm.generate("Reply with the single word: pong")
    assert "pong" in r.text.lower() and r.input_tokens > 0
    img = render_page_png(pdfs["annual_report"], 3)
    r = llm.generate("What year has the tallest bar? Answer with the year only.", images=[img])
    assert "2025" in r.text


def test_live_end_to_end_growth(tmp_path, pdfs, monkeypatch):
    monkeypatch.setenv("DOCWISE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DOCWISE_LLM_PROVIDER", "gemini")
    from docwise.config import reset_settings_cache
    from docwise.pipeline.service import DocWiseService
    from docwise.storage.workspace import Workspace

    reset_settings_cache()
    from docwise.generation.llm import GeminiProvider
    svc = DocWiseService(Workspace("live0001"), llm=GeminiProvider())
    assert svc.llm.is_live
    svc.upload(pdfs["annual_report"].read_bytes(), "r.pdf")
    out = svc.ask("What is the total revenue growth from 2022 to 2025?")
    assert out["calculation"] and abs(out["calculation"]["result"] - 140) < 1e-6
