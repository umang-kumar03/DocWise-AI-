"""Exercise real PDF handling and HTTP routes without external services."""
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from docwise.config import reset_settings_cache
from docwise.generation.llm import GeminiProvider, LLMError
from docwise.pipeline.engine import DocWiseEngine
from docwise.reasoning.numeric import value_in_evidence
from docwise.storage.workspace import Workspace
from docwise.types import Answer, Chunk, RetrievedChunk


@pytest.mark.parametrize("reply", ["Count 8 [S1].", "Count 7 [S8].", "Count 7."])
def test_unsupported_answers(isolated_settings, scripted_llm, reply):
    engine = DocWiseEngine(Workspace(), scripted_llm)
    ev = [RetrievedChunk(Chunk("a", "b", "numbers.pdf", "Count 7", 1, 1), 1., 1)]
    result = engine._finish(Answer("Count?", "", "answered"), reply, ev)
    assert result.status == "insufficient_evidence" and not result.citations


def test_negative_operand():
    assert not value_in_evidence(-12, "profit 12")
    assert value_in_evidence(-12, "loss -12")


def test_request_budget(monkeypatch):
    obj = GeminiProvider.__new__(GeminiProvider)
    obj.attempts = 0
    monkeypatch.setenv("DOCWISE_SESSION_CALLS", "1")
    monkeypatch.setattr("docwise.generation.llm._daily_usage", {})
    obj._reserve_attempt()
    with pytest.raises(LLMError, match="Session"):
        obj._reserve_attempt()
    monkeypatch.setenv("DOCWISE_DAILY_CALLS", "1")
    obj.attempts = 0
    with pytest.raises(LLMError, match="Daily"):
        obj._reserve_attempt()


def test_retry_and_redaction(monkeypatch, caplog):
    from google.genai import types
    obj = GeminiProvider.__new__(GeminiProvider)
    obj._types = types
    obj.temperature, obj.max_retries, obj.max_output_tokens = .1, 2, 40
    obj.attempts, obj.model = 0, "mock"
    monkeypatch.setattr("docwise.generation.llm._daily_usage", {})
    monkeypatch.setattr("docwise.generation.llm.time.sleep", lambda _: None)

    def busy(**kwargs):
        raise RuntimeError("429 sensitive-content")

    obj.client = SimpleNamespace(models=SimpleNamespace(generate_content=busy))
    with pytest.raises(LLMError) as err:
        obj.generate("test")
    assert obj.attempts == 2
    assert "sensitive-content" not in str(err.value) + caplog.text


def test_offline_api(isolated_settings, monkeypatch, pdfs):
    monkeypatch.setenv("DOCWISE_RETRIEVAL_MODE", "bm25")
    monkeypatch.setenv("DOCWISE_RERANK", "false")
    reset_settings_cache()
    from backend.main import app
    with TestClient(app, base_url="http://testserver/api/v1/") as c:
        c.headers["X-Workspace-Id"] = uuid.uuid4().hex
        assert c.get("health").json()["status"] == "ok"
        files = [("files", (pdfs[k].name, pdfs[k].read_bytes(), "application/pdf"))
                 for k in ("annual_report", "education")]
        res = c.post("documents", files=files)
        assert res.status_code == 202
        ids = [d["doc_id"] for d in res.json()]
        assert c.post("documents", files=files).json()[0]["duplicate"]
        assert len(c.get("documents").json()) == 2
        assert c.get("documents", headers={"X-Workspace-Id": uuid.uuid4().hex}).json() == []
        doc = f"documents/{ids[0]}"
        assert c.get(doc).json()["status"] == "indexed"
        assert c.post(doc+"/process").json()["status"] == "indexed"
        assert c.get(doc+"/pages/1/image").content.startswith(b"\x89PNG")
        assert c.get(doc+"/tables").json()
        result = c.post("ask", json={"question":"How many employees were hired in fiscal year 2025?"}).json()
        assert "120 employees" in result["answer"] and result["citations"][0]["page_start"] == 1
        assert c.post("evidence", json={"query":"revenue"}).json()["results"]
        for endpoint, body in [("summarize", {}), ("compare", {"aspect":"revenue", "doc_ids":ids}),
                               ("graph", {"question":"Describe the graph."})]:
            r = c.post(endpoint, json=body)
            assert r.status_code == 200 and r.json()["status"] in ("answered","insufficient_evidence")
        assert c.get("experiments").is_success
        error = c.post("ask",json={"question":""})
        assert error.status_code == 422 and error.json()["request_id"] == error.headers["x-request-id"]
        for key in ids:
            assert c.delete("documents/"+key).is_success
        assert not c.get("documents").json()
